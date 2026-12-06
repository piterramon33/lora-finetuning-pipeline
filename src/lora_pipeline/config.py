"""Typed config loaded from YAML. Unknown keys fail loudly instead of being ignored."""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    source: str = "b-mc2/sql-create-context"
    processed_dir: str = "data/processed"
    max_samples: int | None = 12000
    eval_size: int = 500
    test_size: int = 500
    seed: int = 42
    min_question_chars: int = 10
    max_chars: int = 1500
    system_prompt: str = (
        "You are a text-to-SQL assistant. Given a database schema and a question, "
        "reply with a single SQL query and nothing else."
    )


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_seq_len: int = 512


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    double_quant: bool = True


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] | str = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ]
    )
    use_rslora: bool = False


@dataclass
class TrainConfig:
    output_dir: str = "outputs/adapter"
    epochs: float = 1.0
    max_steps: int = -1
    learning_rate: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 2
    warmup_steps: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    seed: int = 42


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "lora-finetuning-pipeline"
    run_name: str | None = None


@dataclass
class BenchmarkConfig:
    merged_dir: str = "outputs/merged"
    results_dir: str = "outputs/benchmark"
    num_samples: int = 200
    max_new_tokens: int = 128
    batch_size: int = 8


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _read_yaml(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("_base_", None)
    if base is None:
        return raw
    merged = _read_yaml(path.parent / base)
    for section, values in raw.items():
        merged.setdefault(section, {}).update(values or {})
    return merged


def load_config(path: str | Path) -> Config:
    raw = _read_yaml(Path(path))
    cfg = Config()
    sections = {f.name for f in dataclasses.fields(Config)}
    for section, values in raw.items():
        if section not in sections:
            raise ValueError(f"Unknown config section: {section!r}")
        target = getattr(cfg, section)
        known = {f.name for f in dataclasses.fields(target)}
        for key, value in (values or {}).items():
            if key not in known:
                raise ValueError(f"Unknown config key: {section}.{key}")
            setattr(target, key, value)
    return cfg


def config_from_cli(description: str) -> Config:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    return load_config(parser.parse_args().config)
