# Centauri Bloom — agent context

This is an independent project training small language models from scratch (not BigScience BLOOM). GitHub is the canonical home for code, docs and decisions; Hugging Face holds reviewed model/dataset artifacts. Bloom Hub: https://chat.westonrosch.com/.

## Directory map

- `bloom/` — root package: unified trainer for 14M (Bloom 0.1) and 50M (Bloom 0.2) training.
- `bloom-100m/` — self-contained `bloom100m` package: Bloom Text 0.3 (98.4M) trainer; also used by Text 0.4 runs.
- `training/` — canonical notebook workspace (index at `training/README.md`): universal Kaggle session notebook (`notebooks/train.ipynb`), shard builder, pretraining, 0.3 post-training (SFT/RL), maintenance, contributor smoke test, and legacy 0.1/0.2 notebooks.
- `hf/` — model card drafts for Hugging Face (Bloom Chat 0.3 session 5 and Bloom Text 0.3 cards, plus the Chat 0.3 session 5 upload script).
- `data/jaron-instruct/` — Jaron's cleaned v2 instruction dataset (99,971 rows); see its README.
- `datasets/` — public-domain-v1 corpus and locked RFT eval set.
- `docs/` — guides: roadmap, training, post-training, architecture, checkpoints, open-source AI.
- `experiments/` — dated experiment records (baseline 001, Chat 0.3 CPU evals).
- `web/` — Bloom Hub browser app.
- `configs/` — model configs for 0.1, 0.2, 0.3, 0.4.
- `tests/` — pytest suite; `python -m pytest`.

## Single source of truth

Current project status and the model lineage table live ONLY in `README.md`. No other doc duplicates status numbers, parameter counts, or "current priority" claims; every doc links back to `README.md` instead.

## Standing rules

- Hugging Face uploads only as a new HF pull request, and only when the candidate beats its parent; never replace `model.safetensors` on `main`.
- All 100M chat fine-tunes are Bloom Chat 0.3 versions, never Chat 0.4 or Chat 0.5. Older fine-tunes first labeled "Chat 0.4" (`Centauri-Bloom/Bloom-Text-0.3` `refs/pr/5`) and "Chat 0.5" (`refs/pr/7`) are earlier Chat 0.3 versions.
- Do not hand-edit the training-telemetry branch.
- Jaron's instruct data is open-sourced (credited to Jaron, she/her); see `data/jaron-instruct/README.md`. No SPDX license is recorded for it yet — do not claim one.
- Never commit secrets or tokens. All changes through reviewed pull requests.

## How training works by generation

- **0.1 (14M) and 0.2 (50M):** unified legacy trainer notebook `training/legacy/bloom-trainer.ipynb` via the root `bloom/` package; runs on Colab/Kaggle/local.
- **0.3 (98.4M) and Text 0.4 (197.7M):** universal Kaggle session notebook `notebooks/train.ipynb` (primary contributor entrypoint for any model/session) and shard builder `training/pretraining/kaggle/bloom-100m-shard-builder.ipynb`, then `training/post-training/sft/bloom-post-sft.ipynb` / `training/post-training/rl/bloom-post-rl.ipynb` for 0.3 SFT and RL.

## Quick commands

```sh
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
python -m bloom.smoke
```

## Where to look

- `README.md` — status, model lineage, quick start, contributor tasks.
- `training/README.md` — which notebook to use by generation and status.
- `data/jaron-instruct/README.md` — Jaron's cleaned v2 dataset: rows, hash, license note.
- `docs/roadmap.md` — milestones and where the project is now.
- `docs/training.md` — original CPU baseline workflow.
- `docs/post-training.md` — SFT then response-level RL for Bloom Text 0.3.
- `docs/architecture.md` — model and collaborative training protocol.
- `CONTRIBUTING.md` — how to contribute.
- `docs/open-source-ai.md` — OSAID release checklist and review requirements.

When in doubt, check `README.md` first and link to it rather than copying status into another doc.

## Repository conventions

- Edits to docs must not duplicate status numbers found in `README.md`.
- All HF uploads go through a new pull request; never replace `model.safetensors` on `main`.
