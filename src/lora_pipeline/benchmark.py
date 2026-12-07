"""Step 05b - benchmark the merged model against the base model.

Both models are loaded at the same precision and scored on the same held-out
test rows with the same greedy decoding settings, so the only difference
between the two columns is the fine-tune.

Metrics: execution match (same rows as the reference query on a synthetic
SQLite database, see sql_exec.py), exact match of the normalized SQL, share of
outputs that are valid SQL, test loss / perplexity, and generation throughput.
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from .config import Config, config_from_cli
from .data import read_split
from .modeling import Collator, compute_dtype, encode_example, load_tokenizer, prompt_text
from .sql_exec import execution_scores, extract_sql

_WS = re.compile(r"\s+")


def normalize_sql(sql: str) -> str:
    """Case-, whitespace- and quote-insensitive form used for exact match."""
    return _WS.sub(" ", extract_sql(sql).replace('"', "'")).strip().lower()


def exact_match(predictions: list[str], references: list[str]) -> float:
    if not references:
        return 0.0
    hits = sum(normalize_sql(p) == normalize_sql(r) for p, r in zip(predictions, references))
    return hits / len(references)


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


@torch.no_grad()
def evaluate_model(model_path: str, rows: list[dict], cfg: Config) -> dict:
    tokenizer = load_tokenizer(cfg.model.base_model)
    kwargs = {"dtype": compute_dtype()}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
    device = model.device
    batch_size = cfg.benchmark.batch_size

    # Loss on the reference answers (prompt tokens masked out).
    collate = Collator(tokenizer.pad_token_id)
    encoded = [encode_example(tokenizer, r, cfg.model.max_seq_len) for r in rows]
    nll, n_tokens = 0.0, 0
    for chunk in _batches(encoded, batch_size):
        batch = {k: v.to(device) for k, v in collate(chunk).items()}
        count = int((batch["labels"] != -100).sum())
        nll += model(**batch).loss.item() * count
        n_tokens += count
    loss = nll / max(n_tokens, 1)

    # Greedy generation.
    tokenizer.padding_side = "left"
    predictions: list[str] = []
    new_tokens, seconds = 0, 0.0
    for chunk in _batches(rows, batch_size):
        inputs = tokenizer(
            [prompt_text(tokenizer, r) for r in chunk],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        start = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=cfg.benchmark.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        seconds += time.perf_counter() - start
        generated = out[:, inputs["input_ids"].shape[1] :]
        new_tokens += int((generated != tokenizer.pad_token_id).sum())
        predictions += tokenizer.batch_decode(generated, skip_special_tokens=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 20)),
        "exact_match": exact_match(predictions, [r["response"] for r in rows]),
        **execution_scores(predictions, rows),
        "tokens_per_second": new_tokens / seconds if seconds else 0.0,
        "predictions": predictions,
    }


def to_markdown(results: dict, n: int) -> str:
    base, tuned = results["base"], results["merged"]
    lines = [
        f"| Metric ({n} held-out test rows) | Base | Fine-tuned (merged) |",
        "|---|---|---|",
        f"| Execution match | {base['execution_match']:.1%} | {tuned['execution_match']:.1%} |",
        f"| Exact match | {base['exact_match']:.1%} | {tuned['exact_match']:.1%} |",
        f"| Valid SQL | {base['valid_sql']:.1%} | {tuned['valid_sql']:.1%} |",
        f"| Test loss | {base['loss']:.4f} | {tuned['loss']:.4f} |",
        f"| Perplexity | {base['perplexity']:.3f} | {tuned['perplexity']:.3f} |",
        f"| Tokens / second | {base['tokens_per_second']:.1f} | {tuned['tokens_per_second']:.1f} |",
    ]
    return "\n".join(lines) + "\n"


def log_to_wandb(cfg: Config, metrics: dict, samples: list[dict]) -> None:
    """Record the benchmark as its own W&B run: summary metrics plus a samples table."""
    import wandb

    run = wandb.init(project=cfg.wandb.project, job_type="benchmark", config=cfg.to_dict())
    for name in ("base", "merged"):
        run.summary.update({f"{name}/{k}": v for k, v in metrics[name].items()})
    wb_table = wandb.Table(columns=["instruction", "reference", "base", "merged"])
    for s in samples[:50]:
        wb_table.add_data(s["instruction"], s["reference"], s["base"], s["merged"])
    run.log({"benchmark/samples": wb_table})
    run.finish()


def benchmark(cfg: Config) -> dict:
    merged_dir = Path(cfg.benchmark.merged_dir)
    if not (merged_dir / "config.json").exists():
        raise FileNotFoundError(f"No merged model in {merged_dir} - run `lora-merge` first.")

    rows = read_split(cfg, "test")[: cfg.benchmark.num_samples]
    results = {
        "base": evaluate_model(cfg.model.base_model, rows, cfg),
        "merged": evaluate_model(str(merged_dir), rows, cfg),
    }

    out_dir = Path(cfg.benchmark.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        {
            "instruction": r["instruction"],
            "context": r["context"],
            "reference": r["response"],
            "base": results["base"]["predictions"][i],
            "merged": results["merged"]["predictions"][i],
        }
        for i, r in enumerate(rows)
    ]
    metrics = {
        name: {k: v for k, v in res.items() if k != "predictions"}
        for name, res in results.items()
    }
    metrics["num_samples"] = len(rows)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "samples.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    table = to_markdown(results, len(rows))
    (out_dir / "results.md").write_text(table, encoding="utf-8")

    print(table)
    if cfg.wandb.enabled:
        log_to_wandb(cfg, metrics, samples)
    return metrics


def main() -> None:
    cfg = config_from_cli(__doc__.splitlines()[0])
    benchmark(cfg)


if __name__ == "__main__":
    main()
