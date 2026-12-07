"""Step 04 - train the LoRA adapter, tracking train/eval loss in Weights & Biases."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

from .config import Config, config_from_cli
from .data import read_split
from .modeling import (
    Collator,
    attach_lora,
    compute_dtype,
    encode_example,
    load_base_model,
    load_tokenizer,
)


class PerplexityCallback(TrainerCallback):
    """Logs eval perplexity next to the eval loss the Trainer already reports."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        import wandb

        if wandb.run is not None and metrics and "eval_loss" in metrics:
            wandb.log(
                {
                    "eval/perplexity": math.exp(min(metrics["eval_loss"], 20)),
                    "train/global_step": state.global_step,
                }
            )


def train(cfg: Config) -> dict:
    quantized = cfg.quantization.load_in_4bit
    tokenizer = load_tokenizer(cfg.model.base_model)
    train_set = [
        encode_example(tokenizer, r, cfg.model.max_seq_len) for r in read_split(cfg, "train")
    ]
    eval_set = [
        encode_example(tokenizer, r, cfg.model.max_seq_len) for r in read_split(cfg, "eval")
    ]

    model = load_base_model(cfg, quantized=quantized)
    model = attach_lora(model, cfg, quantized=quantized)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    if cfg.wandb.enabled:
        import wandb

        wandb.init(
            project=cfg.wandb.project,
            name=cfg.wandb.run_name,
            config={**cfg.to_dict(), "trainable_params": trainable, "total_params": total},
        )

    on_gpu = torch.cuda.is_available()
    bf16 = compute_dtype() == torch.bfloat16
    args = TrainingArguments(
        output_dir=cfg.train.output_dir,
        num_train_epochs=cfg.train.epochs,
        max_steps=cfg.train.max_steps,
        learning_rate=cfg.train.learning_rate,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.batch_size,
        gradient_accumulation_steps=cfg.train.grad_accum,
        warmup_steps=cfg.train.warmup_steps,
        weight_decay=cfg.train.weight_decay,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=bf16,
        fp16=on_gpu and not bf16,
        logging_steps=cfg.train.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.train.eval_steps,
        save_strategy="steps",
        save_steps=cfg.train.save_steps,
        save_total_limit=2,
        seed=cfg.train.seed,
        report_to="wandb" if cfg.wandb.enabled else "none",
        run_name=cfg.wandb.run_name,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=eval_set,
        data_collator=Collator(tokenizer.pad_token_id),
        callbacks=[PerplexityCallback()] if cfg.wandb.enabled else [],
    )
    result = trainer.train()
    final_eval = trainer.evaluate()

    out_dir = Path(cfg.train.output_dir)
    model.save_pretrained(out_dir)  # adapter weights only
    tokenizer.save_pretrained(out_dir)
    summary = {
        "train_loss": result.training_loss,
        "eval_loss": final_eval["eval_loss"],
        "eval_perplexity": math.exp(min(final_eval["eval_loss"], 20)),
        "steps": result.global_step,
        "trainable_params": trainable,
        "total_params": total,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if cfg.wandb.enabled:
        import wandb

        wandb.finish()
    return summary


def main() -> None:
    cfg = config_from_cli(__doc__.splitlines()[0])
    print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
