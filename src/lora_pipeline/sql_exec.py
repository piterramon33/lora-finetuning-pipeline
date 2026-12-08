"""Execution-based scoring for generated SQL.

The dataset ships schemas but no rows, so each example gets a small in-memory
SQLite database filled with synthetic rows. The rows are drawn from the literals
that appear in the reference and predicted queries, so WHERE clauses actually
select something. A prediction scores when it returns the same rows as the
reference. This credits equivalent queries that exact match rejects, but it is an
approximation: two different queries can still agree on small synthetic data. To
make that rarer, every example is scored on several databases and has to match
on all of them.

Whether an example is scored at all is decided on databases seeded from the
reference alone, so the scored set is the same for every model being compared.
"""

from __future__ import annotations

import random
import re
import sqlite3
import zlib

ROWS_PER_TABLE = 30
N_DATABASES = 4  # a prediction must match the reference on every one
MAX_VM_STEPS = 5_000_000  # aborts runaway queries (e.g. large cross joins)

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)(?:```|$)", re.IGNORECASE | re.DOTALL)
_STRING = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_CREATE = re.compile(r"CREATE\s+TABLE\s+(\S+)\s*\((.*)\)\s*$", re.IGNORECASE | re.DOTALL)
_NUMERIC_TYPE = re.compile(r"INT|REAL|NUM|FLOA|DOUB|DEC", re.IGNORECASE)
_READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _READ_ONLY.add(sqlite3.SQLITE_RECURSIVE)


def extract_sql(text: str) -> str:
    """Pull the query out of model output: fenced block, else first paragraph, first statement."""
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    return text.strip().split("\n\n")[0].split(";")[0].strip()


def _literals(queries: list[str]) -> tuple[list[str], list[float]]:
    strings: list[str] = []
    numbers: list[float] = []
    for query in queries:
        for single, double in _STRING.findall(query):
            strings.append(single or double)
        for number in _NUMBER.findall(_STRING.sub(" ", query)):
            value = float(number)
            numbers += [value - 1, value, value + 1]
    return strings, numbers


def _create_tables(conn: sqlite3.Connection, context: str) -> None:
    """Run the CREATE TABLE statements, merging tables the dataset defines more than once."""
    tables: dict[str, list[str]] = {}
    for statement in context.split(";"):
        match = _CREATE.match(statement.strip())
        if not match:
            continue
        columns = tables.setdefault(match.group(1), [])
        seen = {c.split()[0].lower() for c in columns}
        for column in (c.strip() for c in match.group(2).split(",")):
            if column and column.split()[0].lower() not in seen:
                seen.add(column.split()[0].lower())
                columns.append(column)
    if not tables:
        raise sqlite3.Error("no CREATE TABLE statement found")
    for name, columns in tables.items():
        conn.execute(f"CREATE TABLE {name} ({', '.join(columns)})")


def build_database(context: str, queries: list[str], seed: int) -> sqlite3.Connection:
    """Create the schema from `context` and fill it with deterministic synthetic rows."""
    conn = sqlite3.connect(":memory:")
    _create_tables(conn, context)
    rng = random.Random(seed)
    strings, numbers = _literals(queries)
    # Small pools, dominated by the queries' own literals, so filters select real rows.
    string_pool = strings + ["other"] if strings else ["alpha", "beta", "gamma"]
    number_pool = [int(n) if n == int(n) else n for n in numbers] + list(range(1, 60))

    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    for table in tables:
        columns = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        placeholders = ", ".join("?" for _ in columns)
        for _ in range(ROWS_PER_TABLE):
            row = []
            for _cid, _name, col_type, *_rest in columns:
                if _NUMERIC_TYPE.search(col_type or ""):
                    row.append(rng.choice(number_pool))
                else:
                    # The dataset often stores numbers in text columns.
                    pool = string_pool + [str(n) for n in number_pool[: len(numbers)]]
                    row.append(rng.choice(pool))
            conn.execute(f'INSERT INTO "{table}" VALUES ({placeholders})', row)
    conn.commit()
    return conn


def run_query(conn: sqlite3.Connection, sql: str) -> list[tuple] | None:
    """Run one read-only query. Returns None if it is invalid, unsafe or too slow."""
    if not sql:
        return None
    conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in _READ_ONLY else sqlite3.SQLITE_DENY)
    conn.set_progress_handler(lambda: 1, MAX_VM_STEPS)
    try:
        return conn.execute(sql).fetchall()
    except (sqlite3.Error, sqlite3.Warning):
        return None
    finally:
        conn.set_authorizer(None)
        conn.set_progress_handler(None, 0)


def _comparable(rows: list[tuple], ordered: bool) -> list:
    normalized = [tuple(str(v).lower() if isinstance(v, str) else v for v in row) for row in rows]
    return normalized if ordered else sorted(normalized, key=repr)


def _run_both(context: str, queries: list[str], seed: int, reference: str, predicted_sql: str):
    """(reference rows, prediction rows) on one database; each is None if its query failed."""
    conn = build_database(context, queries, seed)
    try:
        return run_query(conn, reference), run_query(conn, predicted_sql)
    finally:
        conn.close()


def score_prediction(prediction: str, reference: str, context: str) -> dict:
    """Returns {"reference_ok", "valid", "match"} for one example.

    `reference_ok` depends only on the reference and the schema, never on the
    prediction, so every model is scored on the same examples.
    """
    predicted_sql = extract_sql(prediction)
    ordered = "order by" in reference.lower()
    base_seed = zlib.crc32(reference.encode())
    excluded = {"reference_ok": False, "valid": False, "match": False}
    result = {"reference_ok": True, "valid": True, "match": True}

    def compare(expected: list[tuple], actual: list[tuple] | None) -> None:
        if actual is None:
            result["valid"] = result["match"] = False
        elif _comparable(expected, ordered) != _comparable(actual, ordered):
            result["match"] = False

    # Databases seeded from the reference alone decide whether the example counts.
    informative = False  # did the reference return any rows on any database?
    for i in range(N_DATABASES):
        try:
            expected, actual = _run_both(context, [reference], base_seed + i, reference, predicted_sql)
        except sqlite3.Error:
            return excluded
        if expected is None:
            return excluded
        informative = informative or bool(expected)
        compare(expected, actual)
    if not informative:
        # A reference that never selects anything cannot tell right from wrong.
        return excluded

    # Databases that also hold the prediction's literals catch wrong filters.
    for i in range(N_DATABASES):
        expected, actual = _run_both(
            context, [reference, predicted_sql], base_seed + i, reference, predicted_sql
        )
        if expected is not None:  # a reference that fails here says nothing; skip the database
            compare(expected, actual)
    return result


def execution_scores(predictions: list[str], rows: list[dict]) -> dict:
    """Aggregate over examples whose reference runs on SQLite and returns rows."""
    scores = [score_prediction(p, r["response"], r["context"]) for p, r in zip(predictions, rows)]
    usable = [s for s in scores if s["reference_ok"]]
    n = len(usable)
    return {
        "execution_match": sum(s["match"] for s in usable) / n if n else 0.0,
        "valid_sql": sum(s["valid"] for s in usable) / n if n else 0.0,
        "execution_scored": n,
    }
