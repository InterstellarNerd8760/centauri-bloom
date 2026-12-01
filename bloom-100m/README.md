# Bloom 100M (planned Bloom-Text-0.3): box workspace

Plan: `BLOOM-100M-PLAN.md`. Box-only. Nothing here has been committed, uploaded or launched.

- `configs/bloom-0.3-100m.json`: 98,425,344 params, 768/12/12, ctx 1024, vocab 16384
- `bloom100m/`: tokenizer, sources and filters, arithmetic generator, shard builder, mixture loader, WSD schedule, trainer (resume + optional DDP), exporter
- `tests/`: `venv/bin/python -m pytest -q tests` (28 tests, CPU, ~15 s; needs `node` for the browser parity tests)
- `web-snapshot/`: copy of centauri-bloom `web/bloom` at e93c2ae, used only by the parity tests
- `data/locked-eval.json`: copy of centauri-bloom `datasets/rft-eval-v1/locked-eval.json` (excluded from generated arithmetic)
- `samples/`: small public samples (300 rows per web source, GoodWiki and Stack Exchange slices) for tests
- `samples-raw/*.json`: measured stats (Stack Exchange per-site counts, finite-source token counts)
- `venv/`, `work/`: rebuildable

Kaggle (after approval):
    python -m bloom100m.build_data --out /kaggle/working/data          # CPU session
    torchrun --nproc_per_node 2 -m bloom100m.train --config configs/bloom-0.3-100m.json \
      --tokenizer DATA/tokenizer.json --data DATA --out /kaggle/working/run \
      [--resume /kaggle/input/<previous-session-output>/run/checkpoints]
    python -m bloom100m.export --checkpoint RUN/checkpoints/step-XXXXXXX --config ... --tokenizer ... --out export
