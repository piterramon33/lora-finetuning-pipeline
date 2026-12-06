"""Step 05a - merge the LoRA adapter into the base model.

The base is reloaded unquantized (half precision on GPU) before merging:
merging into 4-bit weights would bake quantization error into the result.
"""

from __future__ import annotations

from pathlib import Path

from .config import Config, config_from_cli
from .modeling import load_base_model, load_tokenizer


def merge(cfg: Config) -> Path:
    from peft import PeftModel

    adapter_dir = Path(cfg.train.output_dir)
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"No adapter in {adapter_dir} - run `lora-train` first.")

    base = load_base_model(cfg, quantized=False)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()

    out_dir = Path(cfg.benchmark.merged_dir)
    merged.save_pretrained(out_dir)
    load_tokenizer(cfg.model.base_model).save_pretrained(out_dir)
    return out_dir


def main() -> None:
    cfg = config_from_cli(__doc__.splitlines()[0])
    print(f"merged model saved to {merge(cfg)}")


if __name__ == "__main__":
    main()
