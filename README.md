# LoRA Fine-Tuning Pipeline

[![tests](https://github.com/piterramon33/lora-finetuning-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/piterramon33/lora-finetuning-pipeline/actions/workflows/tests.yml)

An end-to-end QLoRA pipeline: build a clean instruction dataset, load a base model in
4-bit, train LoRA adapters while tracking metrics in Weights & Biases, merge the
adapters, and benchmark the result against the base model.

**Stack:** Python, PyTorch, Hugging Face (Transformers, Datasets), PEFT, bitsandbytes, Weights & Biases.

The default run teaches a small chat model **text-to-SQL**: given a `CREATE TABLE`
schema and a question, answer with one SQL query. Domain, base model and every
hyperparameter live in [configs/default.yaml](configs/default.yaml).

| | Default |
|---|---|
| Dataset | [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) |
| Base model | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (ungated) |
| Quantization | 4-bit NF4, double quantization |
| LoRA | `r=16`, `alpha=32`, dropout 0.05, all attention + MLP projections |

## Pipeline

| Step | Command | Code | What it does |
|---|---|---|---|
| 01 | `lora-data` | [data.py](src/lora_pipeline/data.py) | Downloads the dataset, normalizes text, drops empty / too long / non-query / schema-less rows, deduplicates, and writes fixed-seed `train` / `eval` / `test` JSONL splits plus a `report.json` of what was dropped and why. |
| 02 | `lora-train` | [modeling.py](src/lora_pipeline/modeling.py) `load_base_model` | Loads the base model in 4-bit with `BitsAndBytesConfig`. |
| 03 | | [modeling.py](src/lora_pipeline/modeling.py) `attach_lora` | `prepare_model_for_kbit_training`, then a PEFT `LoraConfig` with the configured rank and alpha. |
| 04 | | [train.py](src/lora_pipeline/train.py) | Trains with the HF `Trainer`. Loss is computed on the response tokens only. Train loss, eval loss, eval perplexity, learning rate and the full config go to W&B. |
| 05 | `lora-merge` | [merge.py](src/lora_pipeline/merge.py) | Reloads the base unquantized, applies the adapter and calls `merge_and_unload()`. |
| 05 | `lora-benchmark` | [benchmark.py](src/lora_pipeline/benchmark.py) | Scores base and merged models on the held-out test split: execution match, exact match, valid-SQL rate, loss, perplexity, tokens/second. |

Every command takes `--config path/to.yaml` (default `configs/default.yaml`).

## Run it

4-bit loading with bitsandbytes needs an NVIDIA GPU. The defaults are sized for a
free Colab T4 (16 GB).

```bash
git clone https://github.com/piterramon33/lora-finetuning-pipeline
cd lora-finetuning-pipeline
pip install -e .

export WANDB_API_KEY=...   # or set wandb.enabled: false in the config

lora-data        # 01
lora-train       # 02-04
lora-merge       # 05
lora-benchmark   # 05
```

### Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/piterramon33/lora-finetuning-pipeline/blob/main/notebooks/lora_finetuning_colab.ipynb)

[notebooks/lora_finetuning_colab.ipynb](notebooks/lora_finetuning_colab.ipynb) runs all
five steps on a Colab GPU: it installs the repo, reads your W&B key from Colab secrets
(or runs without tracking), lets you set rank, alpha and run length in one cell, then
shows the benchmark table and downloads the adapter.

Outputs (all git-ignored):

```
data/processed/{train,eval,test}.jsonl, report.json
outputs/adapter/      LoRA adapter + train_summary.json
outputs/merged/       standalone merged model
outputs/benchmark/    metrics.json, results.md, samples.json
```

### No GPU? Smoke test

[configs/smoke.yaml](configs/smoke.yaml) runs the same code on CPU in a few minutes with
a 135M model, quantization off and 6 training steps. It checks that the pipeline
works; its numbers say nothing about model quality.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
lora-data --config configs/smoke.yaml
lora-train --config configs/smoke.yaml
lora-merge --config configs/smoke.yaml
lora-benchmark --config configs/smoke.yaml
```

### Compare ranks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/piterramon33/lora-finetuning-pipeline/blob/main/notebooks/lora_rank_sweep_colab.ipynb)

```bash
lora-sweep --ranks 8 16 32               # alpha = 2 x rank by default (--alpha-ratio)
lora-sweep --ranks 4 8 16 32 --benchmark # also merge and score each rank
```

Trains one adapter per rank into `outputs/sweep/r<rank>/` and writes
`outputs/sweep/summary.md` with trainable parameters, train loss and eval loss for each.
Eval loss is already 0.034 at `r=16` on this task, so it is unlikely to separate the
ranks by much; `--benchmark` merges each adapter, scores it on the held-out test rows (execution match,
exact match, valid SQL), saves its predictions and deletes the merged copy. The base
model is not re-scored, since it is the same for every rank.
With W&B on, the runs are named `sweep-r<rank>-a<alpha>` so the curves can be overlaid.

[notebooks/lora_rank_sweep_colab.ipynb](notebooks/lora_rank_sweep_colab.ipynb) runs
ranks 4, 8, 16 and 32 with `--benchmark` and the main notebook's settings, about 40
minutes per rank on a T4, and downloads the summary and predictions. It has not been
run on a GPU yet.

### Publish the adapter

```bash
export HF_TOKEN=...                   # a token with write access
lora-push --repo-id your-username/qwen-text-to-sql-lora   # add --private to hide it
```

Uploads the adapter (not the checkpoints or the merged model) to the Hugging Face Hub
with a model card generated from the run: base model, LoRA settings, final losses and,
if the benchmark has been run, the base-vs-fine-tuned table.

## Design notes

- **Rank and alpha.** The adapter update is scaled by `alpha / r`, so the default
  `32 / 16` gives a scale of 2. Raise `r` for more capacity; keep the ratio if you want
  the same effective step size. `use_rslora: true` switches the scale to `alpha / sqrt(r)`.
- **Loss masking.** Prompts are rendered with the model's own chat template and masked
  with `-100`, so the model is only trained to produce the answer.
- **Held-out test set.** Rows are deduplicated on (question, schema) before splitting,
  and the test split is never used during training.
- **Fair benchmark.** Base and merged models are loaded at the same precision with the
  same greedy decoding, so the comparison isolates the fine-tune from quantization.
- **Merging.** The adapter is merged into unquantized weights, not the 4-bit ones.
- **Execution match is the headline metric.** The dataset has schemas but no rows, so
  [sql_exec.py](src/lora_pipeline/sql_exec.py) builds eight small SQLite databases per
  example: four seeded with the literals from the reference query and four that also
  hold the prediction's literals. A prediction is correct when it returns the same rows
  as the reference on all of them. Examples whose reference fails on SQLite or never
  returns a row on the reference-only databases are left out, so every model is scored
  on the same examples (`execution_scored` in `metrics.json` is how many were counted). Model output runs read-only and with a step
  limit. It is an approximation: a wrong query can occasionally agree with the
  reference on synthetic data.
- **Exact match is strict.** It compares normalized SQL strings, so an equivalent query
  written differently counts as a miss. Treat it as a lower bound.

## Results

One run of the [Colab notebook](notebooks/lora_finetuning_colab.ipynb) on a Tesla T4
(16 GB): `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit, `r=16`, `alpha=32`, 12,000 cleaned
rows, 1 epoch (688 optimizer steps, batch 8 x gradient accumulation 2), about 32
minutes of training. That batch size produced two recovered out-of-memory warnings on
the T4, so the default is now batch 4 x accumulation 4 (same effective batch); the
numbers below are from the 8 x 2 run.

| Metric (200 held-out test rows) | Base | Fine-tuned (merged) |
|---|---|---|
| Execution match (188 scored rows) | 53.2% | 79.3% |
| Exact match | 48.0% | 72.0% |
| Valid SQL (188 scored rows) | 97.3% | 98.4% |
| Test loss | 0.3100 | 0.0452 |
| Perplexity | 1.363 | 1.046 |
| Tokens / second | 107.1 | 125.2 |

Training ended at train loss 0.0477 and eval loss 0.0336 (eval perplexity 1.034), with
18.5M trainable parameters out of 1.56B (1.18%).

How far to trust these numbers:

- It is a single run with one seed on 200 test rows, so differences of a few points
  are within noise.
- Execution match and valid SQL are computed on the 188 rows whose reference query
  runs on SQLite and returns rows; both models are scored on the same 188. Exact match
  and test loss use all 200 rows.
- The execution and valid-SQL figures were re-scored offline from the run's saved
  predictions, not from a new run. The scorer used during the run let the prediction
  influence which rows counted (191 for the base model, 188 for the merged one, giving
  52.4% and 79.3%); that is fixed in [sql_exec.py](src/lora_pipeline/sql_exec.py).
- Tokens / second is a rough single-pass measurement, not a controlled speed test.
- Library versions on Colab: torch 2.14.1, transformers 5.24.1, peft 0.22.0,
  bitsandbytes 0.50.2.

Not done yet: this run had W&B tracking off, so no loss curves are published (W&B
logging has only been exercised in offline mode).

The adapter from this run is published with `lora-push` at
[`pedromramon3333/qwen2.5-1.5b-text-to-sql-lora`](https://huggingface.co/pedromramon3333/qwen2.5-1.5b-text-to-sql-lora).
Loading it back from the Hub has not been tested.

## Swapping the domain

Change `data.source` and `data.system_prompt` in the config. A dataset with different
column names or task also needs `clean_rows` and `to_messages` in
[data.py](src/lora_pipeline/data.py) adapted, and a task-appropriate metric in
[benchmark.py](src/lora_pipeline/benchmark.py).

## License

MIT. The dataset and base model have their own licenses; check them before commercial use.
