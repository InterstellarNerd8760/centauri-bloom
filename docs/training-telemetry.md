# Training progress telemetry (draft v1)

This is opt-in instrumentation for **future** `bloom100m.train` sessions (#82). The running Kaggle jobs are unaffected. The trainer is still local-only; it does not contact a monitor, read credentials, publish files, or start/recover jobs. Rank zero writes one append-only `telemetry-SESSION.jsonl` in the training output directory. Each line is a full allowlisted public-metric snapshot. Existing session JSON and checkpoint files remain the authoritative private training artifacts.

## Use in a future session

Add the following to the existing training command, only after selecting intentionally public labels and a unique session ID:

```sh
--telemetry --telemetry-model bloom-text-0.4 \
--telemetry-lineage text-04-a --telemetry-session session-003 \
--telemetry-dataset-stage 'public text mix' --telemetry-hardware 'T4 x2' \
--telemetry-git-revision "$PUBLIC_SOURCE_SHA"
```

`--telemetry-git-revision` is an optional exact 40-character lowercase hex source commit; omit if unknown. On a resume, keep lineage only if deliberately continuing its verified parent checkpoint, choose a **new session ID**, and optionally add `--telemetry-prior-seconds` with the sum of independently verified earlier session wall seconds. It is unknown on a nonzero-step resume unless supplied. Do not put paths, tokens, account names or credentials in labels. Invalid labels, collisions, nonfinite values and I/O errors cannot stop training: invalid configuration or a failed write disables telemetry with a generic warning, and numeric nonfinite metrics become JSON null with a diagnostic flag.

## Snapshot contract

- **Identity:** `schema_version=1`, model/lineage/session IDs, public source commit, architecture, parameters, corpus token count from the manifest (tokens in prepared train shards, not deduplication proof), optional public dataset/hardware labels. New IDs on abandoned/restarted trajectories.
- **Progress:** `sequence` increases once per emitted record in a session; `reported_at` is UTC; `step`, `tokens_seen`, `skipped_steps`, `tokens_per_step`, `target_step`, `target_tokens` (schedule-rounded), `session_start_step`, `session_start_tokens`, `session_target_step` and `session_time_budget_sec`. Tokens seen are cumulative exposures, including when a mixed-precision optimizer update is skipped; do not infer successful updates from exposures alone.
- **Timing:** `session_elapsed_sec` starts at the trainer loop, including evaluations/checkpointing, not provisioning or output upload. `tokens_per_sec` is session exposure delta divided by this elapsed wall time; `rolling_tokens_per_sec` is exposure delta divided by elapsed time since previous heartbeat; both null when unavailable. `cumulative_elapsed_sec` includes prior session trainer seconds only when independently supplied, or from fresh initialization; `cumulative_time_source` distinguishes unknown and reported prior time. No invented provider runtime estimates.
- **Log values:** `loss`, `loss_step`, `lr`, `grad_norm`, `non_finite_loss`. Training loss is **rank zero's** mean cross entropy for the measured step, not all ranks. Scope fields describe the measurements. Heartbeats emit at existing step-log cadence; `last_heartbeat_step` and `last_heartbeat_at` remain separate from other events.
- **Validation:** last measured `validation_step`, `validation_reported_at`, `validation_tokens_seen`, held-out `validation_tokens`, `validation_loss`, `validation_bpb`, known public sources plus `_all` in `validation_by_source`, fixed validation windows per source and seed. A save with no new validation must not overwrite prior measurements.
- **Checkpoint:** `checkpoint_step` is latest **local** checkpoint in this session, `checkpoint_reported_at` timestamp and `checkpoint_status=none|local`; state, optimizer, RNG and weight hashes are still in private checkpoint artifacts. `durable_checkpoint_step` and `durable_checkpoint_reported_at` are null from the trainer. Only a separately authorized trusted collector that verifies provider completion and persisted checkpoint hashes may annotate durable output; never infer durability merely from a local checkpoint or job endpoint.
- **Lifecycle:** `run_started`, `heartbeat`, `validation`, `checkpoint_local`, `run_completed`, `run_failed`; `status=running|completed|failed`, `finished` means global schedule target reached, `stop_reason` gives the bounded-session stop reason. `completed` means trainer session completed, not artifact uploaded or model released. `failure` is a controlled generic label, never exception text. Hard process termination and provider disconnect may emit no failure; a stale heartbeat is not proof of failure. A trusted collector may separately issue `checkpoint_durable` after verifying persistent output.

## Safe transport (not implemented until endpoint exists)

The monitor can consume the JSONL snapshots from a local/static export. A future optional uploader must run outside the training process with a dedicated HTTPS write endpoint and a scoped secret read from provider secret storage (not CLI, public JS, repo, telemetry, or logs). Authenticate server-side; only allow schema fields and expected public source labels. Reject oversized, invalid, unknown-session, regressing or conflicting records. Deduplicate by `(lineage_id, session_id, sequence)`; an identical replay or delayed older event must not refresh freshness or alter validation/durability. Return deterministic success for exact duplicate requests; reject conflicting content at the same sequence. Validate monotonic counters within a session and explicitly reconcile lineage on resume, especially if the new session starts from an earlier verified durable checkpoint than an abandoned trajectory. Publish read-only redacted snapshots, never raw notebook logs. Any network failure should be bounded and best-effort, never block training or trigger restart, upload, cancellation or job mutation. No receiver URL or credential exists in this PR.

A monitor should compute stale state from the latest accepted heartbeat time (e.g. configurable expected interval grace) without advancing training counters or altering durable status; validation and persistence timestamps are independent. Beware of long validation/save operations and sparse logging: label last observation, not provider failure. Verify no sensitive fields before any future public transfer.

## Tests and recovery

The isolated tests simulate progress, validation, local checkpoint and resumed/failed sessions, nonfinite loss/invalid labels and failed I/O, plus a tiny CPU fixture training run and resume. Run from `bloom-100m/`: `python -m pytest -q tests/test_telemetry.py tests/test_resume.py` (the latter tests existing checkpoint invariants; no production model or GPU). To recover an interrupted provider run, inspect its saved output read-only, verify model/optimizer/RNG/state hashes; resume from the last known durable checkpoint only, using a new session ID. Preserve the old stream for audit; record lineage decision explicitly. Do not automatically resume, regenerate, publish or cancel jobs from stale telemetry.
