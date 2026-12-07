"""Steps 02 and 03 - 4-bit base model loading and LoRA adapters, plus shared
tokenization helpers used by training and the benchmark."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import Config
from .data import to_messages

IGNORE_INDEX = -100


def compute_dtype() -> torch.dtype:
    """Half precision on GPU (bf16 only when native, e.g. not on a T4), float32 on CPU."""
    if not torch.cuda.is_available():
        return torch.float32
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if native_bf16 else torch.float16


def load_tokenizer(name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(cfg: Config, quantized: bool):
    """Step 02. `quantized=True` loads in 4-bit via bitsandbytes (CUDA only)."""
    kwargs: dict = {"dtype": compute_dtype()}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if quantized:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "quantization.load_in_4bit needs a CUDA GPU. "
                "Use configs/smoke.yaml (no quantization) to test on CPU."
            )
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.quantization.quant_type,
            bnb_4bit_use_double_quant=cfg.quantization.double_quant,
            bnb_4bit_compute_dtype=compute_dtype(),
        )
    return AutoModelForCausalLM.from_pretrained(cfg.model.base_model, **kwargs)


def attach_lora(model, cfg: Config, quantized: bool):
    """Step 03. Wrap the base model with trainable LoRA adapters."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    if quantized:
        model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        use_rslora=cfg.lora.use_rslora,
        bias="none",
    )
    return get_peft_model(model, lora_config)


def prompt_text(tokenizer, row: dict) -> str:
    """The prompt up to and including the assistant header."""
    return tokenizer.apply_chat_template(
        to_messages(row, include_response=False), tokenize=False, add_generation_prompt=True
    )


def encode_example(tokenizer, row: dict, max_seq_len: int) -> dict:
    """Tokenize one row; loss is computed on the response tokens only."""
    prompt_ids = tokenizer(prompt_text(tokenizer, row), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(row["response"] + tokenizer.eos_token, add_special_tokens=False)[
        "input_ids"
    ]
    # Keep the answer intact; trim the prompt from the left if the pair is too long.
    answer_ids = answer_ids[:max_seq_len]
    budget = max_seq_len - len(answer_ids)
    prompt_ids = prompt_ids[-budget:] if budget > 0 else []
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
    }


class Collator:
    """Right-pads a batch; padded label positions are ignored by the loss."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        width = max(len(f["input_ids"]) for f in features)
        input_ids, labels, mask = [], [], []
        for f in features:
            pad = width - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            labels.append(f["labels"] + [IGNORE_INDEX] * pad)
            mask.append([1] * len(f["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(mask),
            "labels": torch.tensor(labels),
        }
