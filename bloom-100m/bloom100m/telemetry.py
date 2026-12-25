"""Opt-in, rank-zero public-metric snapshots; local JSONL plus optional live GitHub push.

All telemetry failures are isolated from training. Only allowlisted scalar metrics
and deliberately public labels enter JSONL (and optional status.json). No raw config,
files, tokens, or exceptions are ever emitted or logged.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
EVENT_TYPES = {"run_started", "heartbeat", "validation", "checkpoint_local",
               "run_completed", "run_failed"}
PUBLIC_SOURCES = {"fineweb-edu", "cosmopedia-v2", "finemath", "arithmetic",
                  "goodwiki", "wikipedia", "youtube-commons", "stackexchange",
                  "tinystories", "_all"}
STOP_REASONS = {"finished", "time budget", "deadline", "max steps"}
URGENT_EVENTS = {"run_started", "validation", "checkpoint_local", "run_completed", "run_failed"}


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


def _warn(msg="warning: public telemetry unavailable; training continues"):
    # Don't log exception text (may expose private paths or credential-like data).
    print(msg, file=sys.stderr, flush=True)


def _validate_github_target(repo, branch, path):
    if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("invalid GitHub repo")
    if not isinstance(branch, str) or not re.fullmatch(r"[A-Za-z0-9_./-]{1,128}", branch) or ".." in branch:
        raise ValueError("invalid GitHub branch")
    if (not isinstance(path, str) or not re.fullmatch(r"[A-Za-z0-9_./-]{1,128}", path)
            or path.startswith("/") or ".." in path):
        raise ValueError("invalid GitHub path")
    return repo, branch, path


def add_arguments(p):
    p.add_argument("--telemetry", action="store_true", help="emit local public-metric JSONL; no network by default")
    p.add_argument("--telemetry-model", default=None, help="public model label/ID; required when enabled")
    p.add_argument("--telemetry-lineage", default=None, help="public lineage ID; required when enabled")
    p.add_argument("--telemetry-session", default=None, help="unique public session ID; required when enabled")
    p.add_argument("--telemetry-dataset-stage", default=None, help="public short dataset stage label")
    p.add_argument("--telemetry-hardware", default=None, help="public short hardware label")
    p.add_argument("--telemetry-git-revision", default=None, help="public exact 40-hex source commit, if known")
    p.add_argument("--telemetry-prior-seconds", type=float, default=None,
                   help="verified prior trainer session wall seconds; omitted on resumed runs is unknown")
    p.add_argument("--telemetry-github-repo", default=None,
                   help="optional owner/repo for live status.json pushes via GitHub Contents API (default: off)")
    p.add_argument("--telemetry-github-branch", default="training-telemetry",
                   help="GitHub branch for live status.json pushes (default: training-telemetry)")
    p.add_argument("--telemetry-github-path", default="status.json",
                   help="file path in branch for live status.json pushes (default: status.json)")
    p.add_argument("--telemetry-github-token-env", default="BLOOM_TELEMETRY_GITHUB_TOKEN",
                   help="env var name holding GitHub PAT with Contents:write on the telemetry repo")
    p.add_argument("--telemetry-push-interval-s", type=float, default=30.0,
                   help="minimum seconds between live heartbeat pushes (default: 30)")
    p.add_argument("--telemetry-heartbeat-s", type=float, default=None,
                   help="emit telemetry heartbeat at least every N seconds (defaults to push interval when live push is on)")


class _GitHubStatusPusher:
    """Non-blocking background pusher updating schema_version=1 status.json via GitHub Contents API."""

    def __init__(self, *, repo, branch, path, token, interval_s=30.0, timeout_s=10.0,
                 api_base="https://api.github.com", opener=None):
        self.repo, self.branch, self.path = _validate_github_target(repo, branch, path)
        self._token = token
        self.interval_s = max(0.0, float(interval_s))
        self.timeout_s = float(timeout_s)
        self.api_base = api_base.rstrip("/")
        self._opener = opener or urllib.request.urlopen
        self._cv = threading.Condition()
        self._pending = []
        self._urgent = False
        self._closed = False
        self._last_push = 0.0
        self._warned = False
        self._thread = threading.Thread(target=self._run, name="bloom-telemetry-push", daemon=True)
        self._thread.start()

    def enqueue(self, snapshot, urgent=False):
        with self._cv:
            if self._closed:
                return
            if snapshot.get("event_type") == "heartbeat" and self._pending and self._pending[-1].get("event_type") == "heartbeat":
                self._pending[-1] = snapshot
            else:
                self._pending.append(snapshot)
            if urgent:
                self._urgent = True
            self._cv.notify()

    def close(self, timeout=15.0):
        with self._cv:
            self._closed = True
            self._cv.notify()
        self._thread.join(timeout=timeout)

    def _run(self):
        while True:
            with self._cv:
                while not self._pending and not self._closed:
                    self._cv.wait()
                if not self._pending and self._closed:
                    return
                if not self._urgent and not self._closed and self._last_push > 0.0:
                    wait = self.interval_s - (time.monotonic() - self._last_push)
                    if wait > 0:
                        self._cv.wait(timeout=wait)
                        continue
                batch = list(self._pending)
                self._pending.clear()
                self._urgent = False
            try:
                self._push_batch(batch)
                self._last_push = time.monotonic()
            except Exception:
                self._last_push = time.monotonic()
                if not self._warned:
                    self._warned = True
                    _warn("warning: live telemetry push unavailable; local telemetry and training continue")

    def _headers(self):
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "bloom100m-telemetry",
            "Content-Type": "application/json",
        }

    def _url(self):
        quoted_path = "/".join(urllib.parse.quote(seg, safe="") for seg in self.path.split("/"))
        return f"{self.api_base}/repos/{self.repo}/contents/{quoted_path}"

    def _get_current(self):
        url = f"{self._url()}?ref={urllib.parse.quote(self.branch, safe='')}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with self._opener(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"schema_version": SCHEMA_VERSION, "mode": "observed_snapshot", "events": []}, None
            raise
        raw = base64.b64decode(body.get("content", "")).decode("utf-8") if body.get("content") else "{}"
        doc = json.loads(raw) if raw.strip() else {}
        if not isinstance(doc, dict):
            doc = {}
        doc["schema_version"] = SCHEMA_VERSION
        doc.setdefault("mode", "observed_snapshot")
        if not isinstance(doc.get("events"), list):
            doc["events"] = []
        return doc, body.get("sha")

    def _push_batch(self, batch):
        for attempt in range(2):
            doc, sha = self._get_current()
            events = doc["events"]
            seen = {(e.get("session_id"), e.get("sequence")) for e in events if isinstance(e, dict)}
            added = 0
            for item in batch:
                key = (item.get("session_id"), item.get("sequence"))
                if key not in seen:
                    events.append(item)
                    seen.add(key)
                    added += 1
            if not added:
                return
            encoded = base64.b64encode(
                (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
            ).decode("ascii")
            payload = {
                "message": "[skip ci] Update live Bloom training telemetry",
                "content": encoded,
                "branch": self.branch,
            }
            if sha:
                payload["sha"] = sha
            req = urllib.request.Request(
                self._url(),
                data=json.dumps(payload).encode("utf-8"),
                headers=self._headers(),
                method="PUT",
            )
            try:
                with self._opener(req, timeout=self.timeout_s) as resp:
                    resp.read()
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 409 and attempt == 0:
                    continue
                raise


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
        self.pusher = None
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
        gh_repo = getattr(args, "telemetry_github_repo", None)
        if gh_repo:
            token_env = getattr(args, "telemetry_github_token_env", None) or "BLOOM_TELEMETRY_GITHUB_TOKEN"
            token = os.environ.get(token_env, "").strip()
            if token:
                try:
                    self.pusher = _GitHubStatusPusher(
                        repo=gh_repo,
                        branch=getattr(args, "telemetry_github_branch", "training-telemetry"),
                        path=getattr(args, "telemetry_github_path", "status.json"),
                        token=token,
                        interval_s=getattr(args, "telemetry_push_interval_s", 30.0),
                    )
                except Exception:
                    _warn("warning: live telemetry push misconfigured; local telemetry continues")
            else:
                _warn("warning: live telemetry token env unset; local telemetry continues")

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
            # Source identifiers only from the canonical public labels.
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
        line = json.dumps(s, allow_nan=False, sort_keys=True, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.pusher is not None:
            self.pusher.enqueue(json.loads(line), urgent=(event_type in URGENT_EVENTS))

    def close(self, timeout=15.0):
        if self.pusher is not None:
            try:
                self.pusher.close(timeout=timeout)
            except Exception:
                pass
