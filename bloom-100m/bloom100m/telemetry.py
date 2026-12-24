"""Opt-in, rank-zero public-metric snapshots; strictly local, never uploads.

All telemetry failures are isolated from training. Only allowlisted scalar metrics
and deliberately public labels enter JSONL. No raw config, files, or exceptions.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
EVENT_TYPES = {"run_started", "heartbeat", "validation", "checkpoint_local",
               "run_completed", "run_failed"}
PUBLIC_SOURCES = {"fineweb-edu", "cosmopedia-v2", "finemath", "arithmetic",
                  "goodwiki", "stackexchange", "tinystories", "_all"}
STOP_REASONS = {"finished", "time budget", "deadline", "max steps"}


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value):
        raise ValueError("invalid public identifier")
    return value


def _label(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. +()-]{0,79}", value):
        raise ValueError("invalid public label")
    return value


def _number(value):
    if value is None:
        return None
    n = float(value)
    return n if math.isfinite(n) else None


def _warn():
    # Don't log exception text (may expose private paths or credential-like data).
    print("warning: public telemetry unavailable; training continues", file=sys.stderr, flush=True)


def add_arguments(p):
    p.add_argument("--telemetry", action="store_true", help="emit local public-metric JSONL; no network")
    p.add_argument("--telemetry-model", default=None, help="public model label/ID; required when enabled")
    p.add_argument("--telemetry-lineage", default=None, help="public lineage ID; required when enabled")
    p.add_argument("--telemetry-session", default=None, help="unique public session ID; required when enabled")
    p.add_argument("--telemetry-dataset-stage", default=None, help="public short dataset stage label")
    p.add_argument("--telemetry-hardware", default=None, help="public short hardware label")
    p.add_argument("--telemetry-git-revision", default=None, help="public exact 40-hex source commit, if known")
    p.add_argument("--telemetry-prior-seconds", type=float, default=None,
                   help="verified prior trainer session wall seconds; omitted on resumed runs is unknown")


class Telemetry:
    @classmethod
    def create(cls, args, **metadata):
        if not args.telemetry:
            return None
        try:
            return cls(args, **metadata)
        except Exception:
            _warn()
            return None

    def __init__(self, args, *, out, start_step, start_tokens, target_step, tokens_per_step,
                 corpus_tokens, parameters, architecture, t0):
        self.path = Path(out) / f"telemetry-{_id(args.telemetry_session)}.jsonl"
        rev = args.telemetry_git_revision
        if rev is not None and not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise ValueError("git revision must be pinned hexadecimal SHA or omitted")
        prior = _number(args.telemetry_prior_seconds)
        if args.telemetry_prior_seconds is not None and (prior is None or prior < 0):
            raise ValueError("prior seconds must be finite and nonnegative")
        if not start_step and prior not in (None, 0):
            raise ValueError("prior seconds cannot be attached to fresh initialization")
        if start_step == 0:
            prior = 0.0
        self.prior = prior
        self.t0 = t0
        self.previous_heartbeat_elapsed = None
        self.previous_heartbeat_tokens = None
        self.disabled = False
        self.state = {
            "schema_version": SCHEMA_VERSION, "model_id": _id(args.telemetry_model),
            "lineage_id": _id(args.telemetry_lineage), "session_id": _id(args.telemetry_session),
            "git_revision": rev, "dataset_stage": _label(args.telemetry_dataset_stage),
            "hardware": _label(args.telemetry_hardware), "parameters": int(parameters),
            "architecture": {k: int(architecture[k]) for k in ("vocab_size", "context", "width", "heads", "layers")},
            "corpus_tokens": int(corpus_tokens), "target_step": int(target_step),
            "target_tokens": int(target_step * tokens_per_step),
            "session_target_step": int(min(target_step, start_step + args.max_steps_this_session)
                                       if args.max_steps_this_session is not None else target_step),
            "session_time_budget_sec": _number(args.time_budget_s), "tokens_per_step": int(tokens_per_step),
            "session_start_step": int(start_step), "session_start_tokens": int(start_tokens),
            "metrics_source": "trainer_rank0", "loss_scope": "rank0_last_step_mean_cross_entropy",
            "throughput_scope": "session_tokens_per_wall_second_includes_eval_checkpoint",
            "cumulative_time_source": ("from_fresh_initialization" if start_step == 0 else
                                       "operator_reported_prior_sessions" if prior is not None else "unknown"),
            "validation_windows_per_source": int(args.eval_windows), "seed": int(args.seed),
            "sequence": 0, "event_type": None, "status": "running", "reported_at": None,
            "step": int(start_step), "tokens_seen": int(start_tokens), "skipped_steps": 0,
            "session_elapsed_sec": 0.0, "cumulative_elapsed_sec": prior,
            "tokens_per_sec": None, "rolling_tokens_per_sec": None, "last_heartbeat_at": None,
            "last_heartbeat_step": None, "loss": None, "loss_step": None, "lr": None,
            "grad_norm": None, "non_finite_loss": False, "validation_step": None,
            "validation_reported_at": None, "validation_tokens_seen": None, "validation_tokens": None,
            "validation_loss": None, "validation_bpb": None, "validation_by_source": {},
            "checkpoint_step": None, "checkpoint_reported_at": None, "checkpoint_status": "none",
            "durable_checkpoint_step": None, "durable_checkpoint_reported_at": None,
            "finished": False, "stop_reason": None, "failure": None,
        }
        # Don't append to an unrelated or previously interrupted session; require
        # a new public ID. File creation is exclusive and all writes are local.
        with self.path.open("x", encoding="utf-8"):
            pass

    def emit(self, event_type, *, step, tokens_seen, skipped_steps, loss=None, lr=None,
             grad_norm=None, val=None, stop_reason=None, finished=False, failure=None):
        if self.disabled:
            return
        try:
            self._emit(event_type, step=step, tokens_seen=tokens_seen, skipped_steps=skipped_steps,
                       loss=loss, lr=lr, grad_norm=grad_norm, val=val, stop_reason=stop_reason,
                       finished=finished, failure=failure)
        except Exception:
            self.disabled = True
            _warn()

    def _emit(self, event_type, *, step, tokens_seen, skipped_steps, loss, lr, grad_norm,
              val, stop_reason, finished, failure):
        if event_type not in EVENT_TYPES or self.state["status"] != "running":
            raise ValueError("invalid event transition")
        s = self.state
        if step < s["step"] or tokens_seen < s["tokens_seen"] or skipped_steps < s["skipped_steps"]:
            raise ValueError("counter regression")
        elapsed = max(0.0, time.monotonic() - self.t0)
        timestamp = _timestamp()
        s.update(sequence=s["sequence"] + 1, event_type=event_type, reported_at=timestamp,
                 step=int(step), tokens_seen=int(tokens_seen), skipped_steps=int(skipped_steps),
                 session_elapsed_sec=elapsed, cumulative_elapsed_sec=None if self.prior is None else self.prior + elapsed,
                 tokens_per_sec=(tokens_seen - s["session_start_tokens"]) / elapsed if elapsed > 0 else None)
        if event_type in {"run_started", "heartbeat"}:
            dt = None if self.previous_heartbeat_elapsed is None else elapsed - self.previous_heartbeat_elapsed
            s["rolling_tokens_per_sec"] = ((tokens_seen - self.previous_heartbeat_tokens) / dt if dt and dt > 0 else None)
            self.previous_heartbeat_elapsed, self.previous_heartbeat_tokens = elapsed, tokens_seen
            s.update(last_heartbeat_at=timestamp, last_heartbeat_step=int(step))
        if loss is not None:
            s.update(loss=_number(loss), loss_step=int(step), non_finite_loss=_number(loss) is None,
                     lr=_number(lr), grad_norm=_number(grad_norm))
        if event_type == "validation":
            # Source identifiers only from the seven canonical public labels.
            rows = {k: {"loss": _number(v["loss"]), "bits_per_byte": _number(v["bits_per_byte"]), "tokens": int(v["tokens"])}
                    for k, v in val.items() if k in PUBLIC_SOURCES}
            overall = rows["_all"]
            s.update(validation_by_source=rows, validation_step=int(step), validation_reported_at=timestamp,
                     validation_tokens_seen=int(tokens_seen), validation_tokens=overall["tokens"],
                     validation_loss=overall["loss"], validation_bpb=overall["bits_per_byte"])
        if event_type == "checkpoint_local":
            s.update(checkpoint_step=int(step), checkpoint_status="local", checkpoint_reported_at=timestamp)
        if event_type == "run_completed":
            if stop_reason not in STOP_REASONS:
                raise ValueError("invalid controlled stop reason")
            s.update(status="completed", finished=bool(finished), stop_reason=stop_reason)
        if event_type == "run_failed":
            # Only constant reasons, never raw exception messages.
            reason = failure if failure in {"non_finite_loss", "trainer_exception", "interrupted"} else "trainer_exception"
            s.update(status="failed", failure=reason, non_finite_loss=s["non_finite_loss"] or reason == "non_finite_loss")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(s, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")
