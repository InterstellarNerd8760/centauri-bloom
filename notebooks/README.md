# Centauri Bloom notebooks

- **Primary universal Kaggle training notebook:** [`train.ipynb`](train.ipynb) — one universal notebook for any Bloom Text model (`0.4`, `0.3`, or custom) and any session (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch), with all setup, tokens, shard/data-switch policy, live telemetry, HF PR upload, and explicit authorization in Cell 1.

Other workflow-specific and historical notebooks live under [`training/`](../training/README.md):

- Pretraining (shard builder, speed test, historical notebooks): `training/pretraining/kaggle/`
- Chat SFT: `training/post-training/sft/`
- Chat RL: `training/post-training/rl/`
- Historical 0.1/0.2 notebooks: `training/legacy/`
- Contributor and maintenance notebooks: `training/contributors/` and `training/maintenance/`

The Python training packages remain in `bloom/` and `bloom-100m/`.
