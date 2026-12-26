# ![Centauri Bloom](docs/assets/bloom-readme-banner.svg)

**One model. Many contributors. Built from scratch.**

An independent, open-source experiment in training small language models from random initialization on volunteer compute. Original project code and documentation are licensed under [Apache License 2.0](LICENSE). Not affiliated with BigScience BLOOM.

[Try Bloom Hub](https://chat.westonrosch.com/) · [Live Training Monitor](https://westonrosch.com/projects/centauri-bloom/training/) · [Project Page](https://westonrosch.com/projects/centauri-bloom/) · [Contribute](CONTRIBUTING.md) · [Discord](https://discord.gg/mThAEaEgWf)

## Current status & models

Bloom Text 0.4 (**197,655,552 parameters**, 4B-token schedule / 61,036 steps) is actively pretraining. Its latest public checkpoint is **Session 5 (step 22,888, 1.50B token exposures, val `0.9346` bpb)** on [`Centauri-Bloom/Bloom-Text-0.4`](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4). Follow the [live training monitor](https://westonrosch.com/projects/centauri-bloom/training/) for real-time progress.

| Generation | Base model | Instruction-tuned variant |
|---|---|---|
| 0.1 | [Text 0.1](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.1) (~14.0M) | Historical experiments |
| 0.2 | [Text 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.2) (~50M) | [Chat 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.2) |
| 0.3 | [Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) (98.4M) | [Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) |
| 0.4 | [Text 0.4, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4) (197.7M, step 22,888 / 1.50B exposures) | Planned after base pretraining |

## Train Bloom (primary contributor entrypoint)

Open the universal Kaggle training notebook [`notebooks/train.ipynb`](notebooks/train.ipynb) (GPU T4 x2, Internet On). Everything is configured in **Cell 1** before anything runs:
- Model preset (`0.4`, `0.3`, or custom) and session mode (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch)
- Duration (`TRAIN_HOURS`, `HARD_STOP_HOURS`, `TARGET_STEP`)
- Shard dataset & exact cursor-resume vs `--allow-data-switch` policy
- Tokens (`HF_TOKEN`, optional `BLOOM_TELEMETRY_GITHUB_TOKEN`) with masked interactive inputs + Kaggle Secrets fallback (never hangs in Save & Run All Commit mode)
- Explicit run authorization gate, live telemetry pings to [westonrosch.com/projects/centauri-bloom/training/](https://westonrosch.com/projects/centauri-bloom/training/), and PR-only Hugging Face upload (`create_pr=True`).

Coordinate with the maintainer and check the [live training monitor](https://westonrosch.com/projects/centauri-bloom/training/) before starting or resuming an active 0.4 session.

## Quick start (local)

Python 3.11 recommended.

```sh
git clone https://github.com/InterstellarNerd8760/centauri-bloom.git
cd centauri-bloom
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train,test]"
python -m pytest -q
python -m bloom.smoke
```

## Documentation & repository layout

- [`docs/architecture.md`](docs/architecture.md) — model configs (`configs/`), unified `bloom/` + `bloom/pretrain/` layout, and browser parity.
- [`docs/training.md`](docs/training.md) — universal `notebooks/train.ipynb` workflow, cursor-resume vs `--allow-data-switch`, and local CLI training / `build_data --mix s5` caveats.
- [`docs/datasets.md`](docs/datasets.md) — `s4`/`s5`/`s6` corpus mixtures and datasets hosted on Hugging Face.
- [`docs/telemetry.md`](docs/telemetry.md) — live training monitor and `training-telemetry` branch contract.
- [`web/`](web/) — Bloom Hub browser chat app and JS/WASM inference engine.
- [`AGENTS.md`](AGENTS.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`DESIGN.md`](DESIGN.md)
