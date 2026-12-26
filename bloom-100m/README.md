# Bloom 100M (planned Bloom-Text-0.3)

From-scratch ~98M-parameter Bloom pretraining. Plan and numbers: `BLOOM-100M-PLAN.md`.
This folder is self-contained: it is not part of the `bloom` package and CI does not run its tests.

- `configs/bloom-0.3-100m.json`: 98,425,344 params, 768/12/12, ctx 1024, vocab 16384
- `bloom100m/`: tokenizer, sources and filters, arithmetic generator, shard builder, mixture loader, WSD schedule, trainer (resume + optional DDP), exporter, end-of-session evals, speed test
- `tests/`: `python -m pytest -q tests` from this folder (33 tests, CPU, ~15 s; needs `node` for the browser parity tests, which load `../web/bloom`)
- `samples/`: small public samples for the tests (licenses in `samples/LICENSES.md`)
- `kaggle/`: compatibility pointer; runnable notebooks and generator moved to `../training/pretraining/kaggle/` (run `python training/pretraining/kaggle/build_notebooks.py <commit-sha>` from the repository root)
  - `training/pretraining/kaggle/bloom-100m-shard-builder.ipynb`: CPU, internet on, no secrets. Trains the 16k tokenizer, streams the mix from HF, writes ~4 GB of shards + manifest. Save the output as the private dataset `bloom-100m-shards`.
  - `training/pretraining/kaggle/bloom-100m-speed-test.ipynb`: GPU T4 x2, internet on, no secrets. 1-GPU vs 2-GPU DDP tokens/s, memory, loss sanity, resume check. Uploads nothing.
  - `training/pretraining/kaggle/bloom-100m-pretrain.ipynb`: one pretraining session. GPU T4 x2, internet on, no secrets, input `westonrosch/bloom-100m-shards`. Trains about 11 h, saves a full resumable checkpoint, runs evals (`bloom100m.evaluate`), and leaves export-ready files in `/kaggle/working/export`. Uploads nothing. **Session 2+:** also attach this notebook's previous version output as an input and set `SESSION = 2` (3, ...). The notebook refuses to start if `SESSION` and the attached inputs disagree.

No private data and no secrets live in this folder. Jaron's cleaned v2 instruction dataset is SFT-only and is public at [`data/jaron-instruct/bloom_instruction_expanded_v2.json`](../data/jaron-instruct/bloom_instruction_expanded_v2.json) and on Hugging Face at [`Centauri-Bloom/Bloom-Text-Instructions`](https://huggingface.co/datasets/Centauri-Bloom/Bloom-Text-Instructions).

Training sessions (after the shards and speed test):

    torchrun --nproc_per_node 2 -m bloom100m.train --config configs/bloom-0.3-100m.json \
      --tokenizer DATA/tokenizer.json --data DATA --out /kaggle/working/run \
      [--resume /kaggle/input/<previous-session-output>/run/checkpoints]
    python -m bloom100m.export --checkpoint RUN/checkpoints/step-XXXXXXX --config ... --tokenizer ... --out export

### Explicit Text 0.4 inference export

For the trained 197,655,552-parameter Text 0.4 architecture, use the same exporter
with the explicit identity flag (never publish it under the legacy 0.3 label):

    python -m bloom100m.export --checkpoint RUN/checkpoints/step-XXXXXXX --config CONFIG.json --tokenizer TOKENIZER.json --out export --model-id Bloom-Text-0.4

The exporter checks the recorded model/config/tokenizer hashes, the 0.4 architecture
and parameter count; its output is inference-only (F32 and F16, not optimizer or
RNG state). Existing 0.3 callers may omit `--model-id`. The metadata's planned
source shares describe recipe targets, not observed cumulative exposures. Archive
the exact training state, manifest and checkpoint separately for reproducibility.
A full exported checkpoint must pass strict native load and real browser/device
smoke tests before claiming runtime compatibility or publishing a release.
