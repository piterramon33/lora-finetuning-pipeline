from lora_pipeline.sql_exec import (
    ROWS_PER_TABLE,
    build_database,
    execution_scores,
    extract_sql,
    run_query,
    score_prediction,
)

SCHEMA = "CREATE TABLE head (name VARCHAR, age INTEGER, state VARCHAR)"
REFERENCE = 'SELECT COUNT(*) FROM head WHERE age > 56 AND state = "texas"'


def test_extract_sql_handles_fences_prose_and_semicolons():
    assert extract_sql("Sure:\n\n```sql\nSELECT a FROM t;\n```\nDone.") == "SELECT a FROM t"
    assert extract_sql("SELECT a FROM t\n\nThis returns a.") == "SELECT a FROM t"
    assert extract_sql("SELECT a FROM t; DROP TABLE t") == "SELECT a FROM t"


def test_database_is_deterministic_and_uses_query_literals():
    rows_a = build_database(SCHEMA, [REFERENCE], seed=1).execute("SELECT * FROM head").fetchall()
    rows_b = build_database(SCHEMA, [REFERENCE], seed=1).execute("SELECT * FROM head").fetchall()
    assert rows_a == rows_b
    assert any(state == "texas" for _name, _age, state in rows_a)


def test_duplicate_table_definitions_are_merged():
    schema = "CREATE TABLE m (name VARCHAR); CREATE TABLE e (m_id VARCHAR); CREATE TABLE m (name VARCHAR, id VARCHAR)"
    conn = build_database(schema, [], seed=0)
    assert run_query(conn, "SELECT m.name FROM m JOIN e ON m.id = e.m_id") is not None


def test_equivalent_query_matches_but_wrong_query_does_not():
    equivalent = "select count(*) from head where state = 'texas' and age > 56"
    assert score_prediction(equivalent, REFERENCE, SCHEMA) == {
        "reference_ok": True, "valid": True, "match": True,
    }
    wrong_operator = "SELECT COUNT(*) FROM head WHERE age < 56"
    assert score_prediction(wrong_operator, REFERENCE, SCHEMA)["match"] is False
    wrong_literal = 'SELECT COUNT(*) FROM head WHERE age > 56 AND state = "ohio"'
    assert score_prediction(wrong_literal, REFERENCE, SCHEMA)["match"] is False


def test_invalid_and_unsafe_predictions_are_not_valid():
    assert score_prediction("this is not sql", REFERENCE, SCHEMA)["valid"] is False
    assert score_prediction("DROP TABLE head", REFERENCE, SCHEMA)["valid"] is False
    conn = build_database(SCHEMA, [], seed=0)
    assert run_query(conn, "DELETE FROM head") is None
    assert run_query(conn, "ATTACH DATABASE 'x.db' AS x") is None
    assert len(run_query(conn, "SELECT * FROM head")) == ROWS_PER_TABLE  # nothing was deleted


def test_runaway_query_is_aborted():
    conn = build_database(SCHEMA, [], seed=0)
    cross_join = "SELECT COUNT(*) FROM head a, head b, head c, head d, head e, head f, head g"
    assert run_query(conn, cross_join) is None


def test_execution_scores_skips_rows_whose_reference_fails():
    rows = [
        {"context": SCHEMA, "response": REFERENCE},
        {"context": SCHEMA, "response": "SELECT missing_column FROM head"},
    ]
    scores = execution_scores([REFERENCE, "SELECT name FROM head"], rows)
    assert scores == {"execution_match": 1.0, "valid_sql": 1.0, "execution_scored": 1}
