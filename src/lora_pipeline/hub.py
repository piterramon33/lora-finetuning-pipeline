"""Upload the trained LoRA adapter to the Hugging Face Hub with a model card.

Needs a write token in the HF_TOKEN environment variable (or `hf auth login`).
The card is built from the run's own config, train_summary.json and, when the
benchmark has been run, its metrics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config, load_config

_METRIC_ROWS = [
    ("Execution match", "execution_match", "{:.1%}"),
    ("Exact match", "exact_match", "{:.1%}"),
    ("Valid SQL", "valid_sql", "{:.1%}"),
    ("Test loss", "loss", "{:.4f}"),
    ("Perplexity", "perplexity", "{:.3f}"),
]


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def model_card(cfg: Config, summary: dict | None, metrics: dict | None) -> str:
    """Markdown model card with Hub front matter."""
    targets = cfg.lora.target_modules
    targets = targets if isinstance(targets, str) else ", ".join(targets)
    quant = (
        f"4-bit {cfg.quantization.quant_type.upper()} (bitsandbytes)"
        if cfg.quantization.load_in_4bit
        else "none"
    )
    lines = [
        "---",
        f"base_model: {cfg.model.base_model}",
        "library_name: peft",
        "pipeline_tag: text-generation",
        "datasets:",
        f"- {cfg.data.source}",
        "tags:",
        f"- base_model:adapter:{cfg.model.base_model}",
        "- lora",
        "- text-to-sql",
        "---",
        "",
        f"# LoRA adapter for {cfg.model.base_model}",
        "",
        f"A LoRA adapter that teaches `{cfg.model.base_model}` text-to-SQL: given a "
        "`CREATE TABLE` schema and a question, it answers with one SQL query. Trained on "
        f"`{cfg.data.source}` with "
        "[lora-finetuning-pipeline](https://github.com/piterramon33/lora-finetuning-pipeline).",
        "",
        "## Training",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| LoRA rank / alpha / dropout | {cfg.lora.r} / {cfg.lora.alpha} / {cfg.lora.dropout} |",
        f"| Target modules | {targets} |",
        f"| Base model quantization during training | {quant} |",
        f"| Learning rate | {cfg.train.learning_rate} |",
        f"| Batch size x gradient accumulation | {cfg.train.batch_size} x {cfg.train.grad_accum} |",
        f"| Max sequence length | {cfg.model.max_seq_len} |",
    ]
    if summary:
        lines += [
            f"| Optimizer steps | {summary['steps']} |",
            f"| Trainable parameters | {summary['trainable_params']:,} of {summary['total_params']:,} |",
            f"| Final train loss | {summary['train_loss']:.4f} |",
            f"| Final eval loss | {summary['eval_loss']:.4f} |",
        ]
    if metrics:
        lines += [
            "",
            "## Benchmark",
            "",
            f"Base model vs. this adapter merged into it, on {metrics['num_samples']} held-out "
            "test rows, same precision and greedy decoding.",
            "",
            "| Metric | Base | Fine-tuned |",
            "|---|---|---|",
        ]
        for label, key, fmt in _METRIC_ROWS:
            if key in metrics["base"] and key in metrics["merged"]:
                lines.append(
                    f"| {label} | {fmt.format(metrics['base'][key])} "
                    f"| {fmt.format(metrics['merged'][key])} |"
                )
        scored = metrics["merged"].get("execution_scored")
        if scored is not None and scored == metrics["base"].get("execution_scored"):
            lines += [
                "",
                f"Execution match and valid SQL are measured on the {scored} rows whose "
                "reference query runs and returns rows on synthetic SQLite databases; the "
                "other metrics use every row.",
            ]
    lines += [
        "",
        "## Usage",
        "",
        "```python",
        "from peft import AutoPeftModelForCausalLM",
        "from transformers import AutoTokenizer",
        "",
        'repo = "<this-repo-id>"',
        "tokenizer = AutoTokenizer.from_pretrained(repo)",
        "model = AutoPeftModelForCausalLM.from_pretrained(repo)",
        "messages = [",
        f'    {{"role": "system", "content": {json.dumps(cfg.data.system_prompt)}}},',
        '    {"role": "user", "content": "Schema:\\nCREATE TABLE t (a VARCHAR)\\n\\nQuestion: How many rows are there?"},',
        "]",
        "prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)",
        'inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)',
        "out = model.generate(**inputs, max_new_tokens=128, do_sample=False)",
        'print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))',
        "```",
        "",
    ]
    return "\n".join(lines)


def push(cfg: Config, repo_id: str, private: bool = False) -> str:
    from huggingface_hub import HfApi

    adapter_dir = Path(cfg.train.output_dir)
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"No adapter in {adapter_dir} - run `lora-train` first.")

    card = model_card(
        cfg,
        _read_json(adapter_dir / "train_summary.json"),
        _read_json(Path(cfg.benchmark.results_dir) / "metrics.json"),
    ).replace("<this-repo-id>", repo_id)
    (adapter_dir / "README.md").write_text(card, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(adapter_dir),
        ignore_patterns=["checkpoint-*", "checkpoint-*/**"],
        commit_message="Upload LoRA adapter",
    )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--repo-id", required=True, help="e.g. your-username/qwen-text-to-sql-lora")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    print(f"uploaded to {push(load_config(args.config), args.repo_id, args.private)}")


if __name__ == "__main__":
    main()
