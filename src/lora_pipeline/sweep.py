"""Train one adapter per LoRA rank and compare them.

Alpha follows the rank (alpha = rank * alpha_ratio), so the adapter scale
alpha / r stays the same and the sweep isolates capacity. Each run gets its own
output directory and W&B run name.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

from .config import Config, load_config


def sweep_configs(cfg: Config, ranks: list[int], alpha_ratio: float) -> list[Config]:
    """One config per rank, each writing to <output_dir>/../sweep/r<rank>."""
    sweep_dir = Path(cfg.train.output_dir).parent / "sweep"
    runs = []
    for rank in ranks:
        run = copy.deepcopy(cfg)
        run.lora.r = rank
        run.lora.alpha = round(rank * alpha_ratio)
        run.train.output_dir = (sweep_dir / f"r{rank}").as_posix()
        run.wandb.run_name = f"sweep-r{rank}-a{run.lora.alpha}"
        runs.append(run)
    return runs


def to_markdown(results: list[dict]) -> str:
    best = min(r["eval_loss"] for r in results)
    lines = [
        "| r | alpha | Trainable params | Train loss | Eval loss | Eval perplexity |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        mark = " (best)" if r["eval_loss"] == best else ""
        lines.append(
            f"| {r['r']} | {r['alpha']} | {r['trainable_params']:,} | {r['train_loss']:.4f} "
            f"| {r['eval_loss']:.4f}{mark} | {r['eval_perplexity']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def sweep(cfg: Config, ranks: list[int], alpha_ratio: float = 2.0) -> list[dict]:
    import torch

    from .train import train

    runs = sweep_configs(cfg, ranks, alpha_ratio)
    sweep_dir = Path(runs[0].train.output_dir).parent
    results = []
    for run in runs:
        print(f"=== r={run.lora.r} alpha={run.lora.alpha} ===")
        summary = train(run)
        results.append({"r": run.lora.r, "alpha": run.lora.alpha, **summary})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Written after every run so a crash keeps the finished ones.
        (sweep_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (sweep_dir / "summary.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--alpha-ratio", type=float, default=2.0, help="alpha = rank * ratio")
    args = parser.parse_args()
    results = sweep(load_config(args.config), args.ranks, args.alpha_ratio)
    print(to_markdown(results))


if __name__ == "__main__":
    main()
