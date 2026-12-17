"""Train one adapter per LoRA rank and compare them.

Alpha follows the rank (alpha = rank * alpha_ratio), so the adapter scale
alpha / r stays the same and the sweep isolates capacity. Each run gets its own
output directory and W&B run name.

With --benchmark, each adapter is also merged and scored on the held-out test
rows (execution match, exact match, valid SQL), which separates the ranks far
better than eval loss does. The base model is not re-scored: it is the same for
every rank and `lora-benchmark` already reports it.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import shutil
from pathlib import Path

from .config import Config, load_config

_BENCH_KEYS = ("execution_match", "exact_match", "valid_sql", "execution_scored", "loss")


def sweep_configs(cfg: Config, ranks: list[int], alpha_ratio: float) -> list[Config]:
    """One config per rank, each writing to <output_dir>/../sweep/r<rank>."""
    sweep_dir = Path(cfg.train.output_dir).parent / "sweep"
    runs = []
    for rank in ranks:
        run = copy.deepcopy(cfg)
        run.lora.r = rank
        run.lora.alpha = round(rank * alpha_ratio)
        run.train.output_dir = (sweep_dir / f"r{rank}").as_posix()
        run.benchmark.merged_dir = (sweep_dir / f"r{rank}" / "merged").as_posix()
        run.wandb.run_name = f"sweep-r{rank}-a{run.lora.alpha}"
        runs.append(run)
    return runs


def to_markdown(results: list[dict]) -> str:
    best = min(r["eval_loss"] for r in results)
    scored = all("execution_match" in r for r in results)
    header = "| r | alpha | Trainable params | Train loss | Eval loss | Eval perplexity |"
    rule = "|---|---|---|---|---|---|"
    if scored:
        best_exec = max(r["execution_match"] for r in results)
        header += " Execution match | Exact match | Valid SQL |"
        rule += "---|---|---|"
    lines = [header, rule]
    for r in results:
        mark = " (best)" if r["eval_loss"] == best else ""
        line = (
            f"| {r['r']} | {r['alpha']} | {r['trainable_params']:,} | {r['train_loss']:.4f} "
            f"| {r['eval_loss']:.4f}{mark} | {r['eval_perplexity']:.3f} |"
        )
        if scored:
            exec_mark = " (best)" if r["execution_match"] == best_exec else ""
            line += (
                f" {r['execution_match']:.1%}{exec_mark} | {r['exact_match']:.1%} "
                f"| {r['valid_sql']:.1%} |"
            )
        lines.append(line)
    if scored:
        n = results[0].get("num_samples")
        lines += [
            "",
            f"Execution match and valid SQL use the {results[0]['execution_scored']} scored rows "
            f"of {n} test rows; exact match uses all {n}.",
        ]
    return "\n".join(lines) + "\n"


def _score_rank(run: Config) -> dict:
    """Merge this rank's adapter, score it on the test rows, then delete the merged copy."""
    from .benchmark import evaluate_model
    from .data import read_split
    from .merge import merge

    rows = read_split(run, "test")[: run.benchmark.num_samples]
    merged_dir = merge(run)
    try:
        result = evaluate_model(str(merged_dir), rows, run)
    finally:
        shutil.rmtree(merged_dir, ignore_errors=True)  # several GB per rank
    # Kept so the rank can be re-scored offline without a GPU.
    (Path(run.train.output_dir) / "predictions.json").write_text(
        json.dumps(result["predictions"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"num_samples": len(rows), **{k: result[k] for k in _BENCH_KEYS}}


def sweep(cfg: Config, ranks: list[int], alpha_ratio: float = 2.0, score: bool = False) -> list[dict]:
    import torch

    from .train import train

    runs = sweep_configs(cfg, ranks, alpha_ratio)
    sweep_dir = Path(runs[0].train.output_dir).parent
    results = []
    for run in runs:
        print(f"=== r={run.lora.r} alpha={run.lora.alpha} ===")
        result = {"r": run.lora.r, "alpha": run.lora.alpha, **train(run)}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if score:
            result.update(_score_rank(run))
        results.append(result)
        # Written after every run so a crash keeps the finished ones.
        (sweep_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (sweep_dir / "summary.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--alpha-ratio", type=float, default=2.0, help="alpha = rank * ratio")
    parser.add_argument(
        "--benchmark", action="store_true", help="also merge and score each rank on the test rows"
    )
    args = parser.parse_args()
    results = sweep(load_config(args.config), args.ranks, args.alpha_ratio, args.benchmark)
    print(to_markdown(results))


if __name__ == "__main__":
    main()
