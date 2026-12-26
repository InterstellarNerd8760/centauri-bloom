# Centauri Bloom — agent context

Independent open-source project training small language models from scratch (not BigScience BLOOM). GitHub is the canonical home for code and docs; Hugging Face holds model checkpoints and large datasets. Bloom Hub: https://chat.westonrosch.com/.

## Directory map

- `bloom/` — unified Python package: core trainer/eval/GGUF/SFT/RL/smoke + `bloom/pretrain/` (0.3/0.4 pretraining, shard builder, WSD schedule, DDP trainer, live telemetry, browser exporter).
- `configs/` — canonical model configs (`bloom-0.1.json`, `bloom-0.2-50m.json`, `bloom-0.3-98m.json`, `bloom-0.3-100m.json`, `bloom-0.4-200m.json`).
- `notebooks/` — universal Kaggle training notebook [`notebooks/train.ipynb`](notebooks/train.ipynb) and its generator `notebooks/build_train_notebook.py`.
- `docs/` — four core docs: [`architecture.md`](docs/architecture.md), [`training.md`](docs/training.md), [`datasets.md`](docs/datasets.md), [`telemetry.md`](docs/telemetry.md).
- `datasets/` — small eval/public-domain fixtures (`public-domain-v1`, `rft-eval-v1`). Large datasets (`jaron-instruct`, pretraining samples) live on Hugging Face Datasets; historical files are preserved under git tag `archive/pre-cleanup`.
- `web/` — Bloom Hub browser app and JS/WASM inference engine.
- `tests/` — unified pytest suite (`tests/` + `tests/pretrain/`), run via `python -m pytest -q`.

## Single source of truth

Current project status and the model lineage table live ONLY in [`README.md`](README.md). Do not duplicate status numbers across other docs.

## Standing rules

- Hugging Face uploads go strictly through pull requests (`create_pr=True`); never overwrite `model.safetensors` on `main`.
- All 100M chat fine-tunes are Bloom Chat 0.3 versions, never Chat 0.4 or Chat 0.5.
- Do not hand-edit the `training-telemetry` branch.
- Never commit secrets, tokens, or multi-megabyte datasets to Git.
- Edit `notebooks/build_train_notebook.py` and run it to regenerate `notebooks/train.ipynb`; do not hand-edit `notebooks/train.ipynb` alone.

## Quick commands

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
python -m bloom.smoke
```
