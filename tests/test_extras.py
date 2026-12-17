import pytest

from lora_pipeline.config import Config
from lora_pipeline.hub import model_card, push
from lora_pipeline.sweep import sweep_configs, to_markdown

SUMMARY = {
    "train_loss": 0.5, "eval_loss": 0.6, "eval_perplexity": 1.82,
    "steps": 700, "trainable_params": 18_000_000, "total_params": 1_500_000_000,
}


def test_sweep_configs_keep_scale_and_separate_outputs():
    cfg = Config()
    runs = sweep_configs(cfg, [8, 32], alpha_ratio=2.0)
    assert [(r.lora.r, r.lora.alpha) for r in runs] == [(8, 16), (32, 64)]
    assert [r.train.output_dir for r in runs] == ["outputs/sweep/r8", "outputs/sweep/r32"]
    assert runs[0].wandb.run_name == "sweep-r8-a16"
    assert [r.benchmark.merged_dir for r in runs] == [
        "outputs/sweep/r8/merged", "outputs/sweep/r32/merged",
    ]
    assert (cfg.lora.r, cfg.train.output_dir) == (16, "outputs/adapter")  # original untouched


def test_sweep_table_marks_best_eval_loss():
    table = to_markdown([
        {"r": 8, "alpha": 16, **SUMMARY, "eval_loss": 0.7},
        {"r": 16, "alpha": 32, **SUMMARY},
    ])
    rows = table.splitlines()[2:]
    assert "(best)" not in rows[0] and "0.6000 (best)" in rows[1]
    assert "Execution match" not in table  # sweep run without --benchmark


def test_sweep_table_with_benchmark_marks_best_execution_match():
    scores = {"exact_match": 0.7, "valid_sql": 0.98, "execution_scored": 188, "num_samples": 200}
    table = to_markdown([
        {"r": 8, "alpha": 16, **SUMMARY, **scores, "execution_match": 0.81},
        {"r": 16, "alpha": 32, **SUMMARY, **scores, "execution_match": 0.79},
    ])
    rows = table.splitlines()
    assert "Execution match" in rows[0]
    assert "81.0% (best)" in rows[2] and "(best)" not in rows[3].split("|")[7]
    assert "188 scored rows of 200 test rows" in table


def test_model_card_has_front_matter_settings_and_benchmark():
    metrics = {
        "base": {"execution_match": 0.1, "exact_match": 0.05, "loss": 1.2, "perplexity": 3.3},
        "merged": {"execution_match": 0.8, "exact_match": 0.7, "loss": 0.3, "perplexity": 1.35},
        "num_samples": 200,
    }
    card = model_card(Config(), SUMMARY, metrics)
    assert card.startswith("---\nbase_model: Qwen/Qwen2.5-1.5B-Instruct\nlibrary_name: peft\n")
    assert "| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |" in card
    assert "4-bit NF4 (bitsandbytes)" in card
    assert "| Execution match | 10.0% | 80.0% |" in card
    assert "Valid SQL" not in card  # metric missing from this metrics file
    assert "rows whose reference query runs" not in card  # no scored-row count either


def test_model_card_states_how_many_rows_execution_match_used():
    metrics = {
        "base": {"execution_match": 0.5, "execution_scored": 188},
        "merged": {"execution_match": 0.8, "execution_scored": 188},
        "num_samples": 200,
    }
    assert "measured on the 188 rows" in model_card(Config(), None, metrics)


def test_model_card_without_results_omits_benchmark():
    card = model_card(Config(), None, None)
    assert "## Benchmark" not in card and "## Usage" in card


def test_push_requires_a_trained_adapter(tmp_path):
    cfg = Config()
    cfg.train.output_dir = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        push(cfg, "someone/some-adapter")
