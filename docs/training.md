# Training Guide

## Primary contributor entrypoint: `notebooks/train.ipynb`

Use the single universal Kaggle notebook [`notebooks/train.ipynb`](../notebooks/train.ipynb) for any Centauri Bloom Text model (`0.4`, `0.3`, or custom) and any session (auto-resuming the latest Hugging Face checkpoint, resuming a specific session/step, or starting Session 1 from scratch).

### Cell 1 — All setup & authorization before anything runs

Everything is configured in **Cell 1** before any checkpoint download, repository clone, or shard verification runs:

- **Model & session target:** `MODEL_PRESET` (`"0.4"`, `"0.3"`, or `"custom"`), `START_MODE` (`"resume_hf_latest"`, `"resume_hf_specific"`, or `"from_scratch"`), optional `HF_REPO`, `CONFIG_PATH`, `PARENT_SESSION`, `PARENT_STEP`.
- **Training budget:** `TRAIN_HOURS` (default `10.2`), `HARD_STOP_HOURS` (default `10.6`, safely inside Kaggle's 12h cap), and `TARGET_STEP` (e.g. `30_518` for 2.0B token exposures on 0.4, or `0` for time-budget only).
- **Shard dataset & resume policy (`SHARD_DATASET` and `DATA_SWITCH_MODE`):**
  - **Exact cursor-resume:** when the attached shard dataset's `manifest.json` SHA-256 matches the parent checkpoint, training resumes from the exact saved data cursors without passing `--allow-data-switch`.
  - **Data switch (`--allow-data-switch`):** when switching to a different shard manifest (for example, moving from `s5` to `s6` shards), `--allow-data-switch` resets data cursors to `0` while preserving model weights, optimizer state, step counter, and RNG.
  - Set `DATA_SWITCH_MODE` to `"auto"` (default), `"require-exact"` (fail fast if manifest differs), or `"allow-switch"`.
- **Tokens & secrets:** `HF_TOKEN` (write token for the target Hugging Face repo) and optional `BLOOM_TELEMETRY_GITHUB_TOKEN` (GitHub PAT with `Contents: write` for live telemetry). Supports interactive masked `ipywidgets.Password` inputs when running interactively, plus **Kaggle Secrets** (`UserSecretsClient`) and environment variables so headless Kaggle **Save Version -> Save & Run All (Commit)** never hangs. Secrets are never printed or written to disk.
- **Explicit authorization:** tick **AUTHORIZE RUN** in the interactive form (or set `AUTHORIZE_RUN = True` / `BLOOM_AUTHORIZE_RUN=1` for headless Commit mode). Cell 2 refuses to start unless authorized.

Cells 2-4 then verify shards and pull/hash-verify the checkpoint, run bounded DDP fp16 training with live telemetry pings (see [`docs/telemetry.md`](telemetry.md)), verify the saved checkpoint, and open a Hugging Face pull request (`create_pr=True`) in a standalone rerunnable upload cell.

Regenerate `notebooks/train.ipynb` after editing its generator:

```sh
python notebooks/build_train_notebook.py
```

## Local CLI training & shard building

Install the unified package with training and test extras:

```sh
python -m pip install -e ".[train,test]"
```

Run DDP pretraining locally or on Kaggle:

```sh
torchrun --nproc_per_node 2 -m bloom.pretrain.train \
  --config configs/bloom-0.4-200m.json \
  --tokenizer DATA/tokenizer.json --data DATA --out runs/s6 \
  --total-tokens 4000000000 --micro-batch 2 --grad-accum 16 \
  --resume PARENT/checkpoints
```

### Local `bloom.pretrain.build_data --mix s5` caveat (downloads & RAM)

When running `python -m bloom.pretrain.build_data --mix s5 ...` locally, **any source not overridden with `--local name=path` downloads from Hugging Face**. Large upstream sources such as `youtube-commons` can pull large parquet files and spike RAM above 10 GB. For offline or low-RAM local smoke tests, override every non-generated `s5` source with `--local` (`arithmetic` is generated locally):

```sh
python -m bloom.pretrain.build_data --mix s5 --out /tmp/s5-smoke \
  --total-train-tokens 50000 --val-tokens 5000 --min-frequency 1 \
  --local fineweb-edu=local/fineweb.jsonl --local wikipedia=local/wiki.jsonl \
  --local cosmopedia-v2=local/cosmo.jsonl --local finemath=local/math.jsonl \
  --local youtube-commons=local/yt.jsonl --local stackexchange=local/se.jsonl \
  --local tinystories=local/ts.jsonl
```

## CPU smoke & verification commands

```sh
python -m pytest -q
python -m bloom.smoke
python -m bloom.dataset build tests/fixtures/text/sources.json runs/text-fixture
python -m bloom.text_smoke runs/text-fixture
```
