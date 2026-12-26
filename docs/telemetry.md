# Live Training Telemetry

Centauri Bloom publishes live training progress to [westonrosch.com/projects/centauri-bloom/training/](https://westonrosch.com/projects/centauri-bloom/training/) via the `training-telemetry` branch of `InterstellarNerd8760/centauri-bloom`.

## How it works

1. During training, `bloom.pretrain.train` (or Cell 3 of [`notebooks/train.ipynb`](../notebooks/train.ipynb)) enables the telemetry emitter (`bloom/pretrain/telemetry.py`) when `--telemetry` is passed.
2. When `--telemetry-github-repo InterstellarNerd8760/centauri-bloom` is set and `BLOOM_TELEMETRY_GITHUB_TOKEN` (a GitHub PAT with `Contents: write`) is present in the environment, the trainer pushes updated `status.json` heartbeats and checkpoint events to the `training-telemetry` branch roughly every 30 seconds.
3. The live monitor page at [westonrosch.com/projects/centauri-bloom/training/](https://westonrosch.com/projects/centauri-bloom/training/) polls `status.json` every 2 minutes and updates its freshness badge every 30 seconds.

## CLI flags

```sh
--telemetry \
--telemetry-model bloom-text-0.4 \
--telemetry-lineage bloom04-text-from-scratch \
--telemetry-session bloom-0.4-s6 \
--telemetry-dataset-stage "session-5 manifest (Kaggle)" \
--telemetry-hardware "2x NVIDIA Tesla T4" \
--telemetry-git-revision "$COMMIT_SHA" \
--telemetry-github-repo InterstellarNerd8760/centauri-bloom \
--telemetry-push-interval-s 30
```

## Operational & safety rules

- **Never hand-edit the `training-telemetry` branch.**
- **Never put tokens, paths, or credentials in telemetry labels.** `BLOOM_TELEMETRY_GITHUB_TOKEN` is read strictly from environment / Kaggle Secrets / in-memory masked input and never logged or written to `recipe.json`.
- **Fail-safe:** telemetry I/O or network errors never stop or crash training; if the token is omitted, telemetry stays local.
- **Snapshot contract:** records `schema_version=1`, model/lineage/session IDs, UTC `reported_at`, monotonic `sequence`, `step`, cumulative `tokens_seen`, `skipped_steps`, `target_step`, wall-clock timing, and validation metrics.
