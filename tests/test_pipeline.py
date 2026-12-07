from pathlib import Path

import pytest

from lora_pipeline.benchmark import exact_match, normalize_sql
from lora_pipeline.config import DataConfig, load_config
from lora_pipeline.data import clean_rows, split_rows, to_messages

CONFIGS = Path(__file__).parent.parent / "configs"
SCHEMA = "CREATE TABLE head (age INTEGER)"


def row(question="How many heads are older than 56?", context=SCHEMA,
        answer="SELECT COUNT(*) FROM head WHERE age > 56"):
    return {"question": question, "context": context, "answer": answer}


def test_clean_rows_filters_and_dedups():
    rows = [
        row(),
        row(question="  How many heads   are older than 56? "),  # duplicate after normalizing
        row(question="short"),
        row(answer=""),
        row(question="What should we drop today?", answer="DROP TABLE head"),
        row(question="Which schema is missing here?", context="no schema here"),
        row(question="A valid but very long question? " + "x" * 2000),
        row(question="List every age in the table", answer="SELECT age FROM head;"),
    ]
    clean, dropped = clean_rows(rows, DataConfig())
    assert [r["response"] for r in clean] == [
        "SELECT COUNT(*) FROM head WHERE age > 56",
        "SELECT age FROM head",
    ]
    assert dropped == {
        "duplicate": 1, "question_too_short": 1, "empty_field": 1,
        "not_a_query": 1, "no_schema": 1, "too_long": 1,
    }


def test_split_is_deterministic_and_disjoint():
    cfg = DataConfig(max_samples=50, eval_size=5, test_size=5)
    rows = [{"instruction": f"q{i}"} for i in range(100)]
    a, b = split_rows(rows, cfg), split_rows(rows, cfg)
    assert a == b
    assert {k: len(v) for k, v in a.items()} == {"test": 5, "eval": 5, "train": 40}
    ids = [r["instruction"] for split in a.values() for r in split]
    assert len(ids) == len(set(ids))


def test_split_rejects_too_few_rows():
    with pytest.raises(ValueError):
        split_rows([{"instruction": "q"}] * 10, DataConfig(eval_size=5, test_size=5))


def test_to_messages_omits_response_for_prompts():
    r = {"system": "s", "instruction": "q", "context": "c", "response": "a"}
    assert [m["role"] for m in to_messages(r)] == ["system", "user", "assistant"]
    assert [m["role"] for m in to_messages(r, include_response=False)] == ["system", "user"]


def test_normalize_sql_and_exact_match():
    assert normalize_sql('```sql\nSELECT  a FROM t WHERE b = "x";\n```') == (
        "select a from t where b = 'x'"
    )
    assert normalize_sql("Here is the query:\n\n```sql\nSELECT a FROM t") == "select a from t"
    assert normalize_sql("SELECT a FROM t\n\nThis query returns a.") == "select a from t"
    assert exact_match(["select a from t", "select b from t"], ["SELECT a FROM t;", "SELECT c FROM t"]) == 0.5


def test_configs_load_and_smoke_inherits_default():
    default = load_config(CONFIGS / "default.yaml")
    smoke = load_config(CONFIGS / "smoke.yaml")
    assert default.quantization.load_in_4bit is True
    assert (default.lora.r, default.lora.alpha) == (16, 32)
    assert smoke.quantization.load_in_4bit is False
    assert smoke.lora.dropout == default.lora.dropout  # inherited
    assert smoke.data.source == default.data.source


def test_unknown_config_key_fails(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("lora:\n  rank: 8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lora.rank"):
        load_config(bad)
