import json
from types import SimpleNamespace

from bloom.pretrain.telemetry import Telemetry


def args(**overrides):
    defaults = dict(telemetry=True, telemetry_model="bloom-text-0.4", telemetry_lineage="text-04-a",
                    telemetry_session="resume-2", telemetry_git_revision="a" * 40,
                    telemetry_dataset_stage="public text mix", telemetry_hardware="T4 x2",
                    telemetry_prior_seconds=None, eval_windows=8, seed=1003,
                    max_steps_this_session=500, time_budget_s=9000)
    return SimpleNamespace(**(defaults | overrides))


def create(path, flags=None, start=30):
    return Telemetry.create(flags or args(), out=path, start_step=start, start_tokens=start * 65536,
                            target_step=61036, tokens_per_step=65536, corpus_tokens=2200008607,
                            parameters=197655552, architecture=dict(vocab_size=16384, context=1024,
                                width=768, heads=12, layers=26, private_key="NEVER_EXPORT"), t0=10.0)


def emit(t, event, step, **details):
    t.emit(event, step=step, tokens_seen=step * 65536, skipped_steps=1 if step >= 400 else 0, **details)


def read(t):
    return [json.loads(row) for row in t.path.read_text().splitlines()]


def test_snapshot_separate_heartbeat_validation_and_local_checkpoint(tmp_path, monkeypatch):
    import bloom.pretrain.telemetry as module
    clock = iter([10, 20, 21, 22, 23, 24])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(clock))
    t = create(tmp_path, args(telemetry_prior_seconds=150))
    emit(t, "run_started", 30)
    emit(t, "heartbeat", 400, loss=3.0, lr=.001, grad_norm=1.2)
    val = {"_all": {"loss": 3.1, "bits_per_byte": 1.4, "tokens": 64},
           "goodwiki": {"loss": 3.1, "bits_per_byte": 1.4, "tokens": 64},
           "private/source": {"loss": 1, "bits_per_byte": 1, "tokens": 1}}
    emit(t, "validation", 400, val=val)
    emit(t, "heartbeat", 401, loss=2.8)
    emit(t, "checkpoint_local", 401)
    emit(t, "run_completed", 401, stop_reason="max steps", finished=False)
    rows = read(t); latest = rows[-1]
    assert [r["sequence"] for r in rows] == list(range(1, 7))
    assert latest["tokens_seen"] == 401 * 65536 and latest["skipped_steps"] == 1
    assert latest["loss"] == 2.8 and latest["loss_step"] == 401
    assert latest["validation_step"] == 400 and latest["validation_loss"] == 3.1
    assert latest["validation_tokens"] == 64 and "private/source" not in latest["validation_by_source"]
    assert latest["last_heartbeat_step"] == 401 and rows[3]["last_heartbeat_at"] == latest["last_heartbeat_at"]
    assert latest["checkpoint_step"] == 401 and latest["checkpoint_status"] == "local"
    assert latest["durable_checkpoint_step"] is None and latest["status"] == "completed" and not latest["finished"]
    assert latest["session_elapsed_sec"] == 14 and latest["cumulative_elapsed_sec"] == 164
    assert latest["rolling_tokens_per_sec"] == 65536 / 2
    assert latest["session_target_step"] == 530 and latest["target_step"] == 61036
    assert "NEVER_EXPORT" not in t.path.read_text()


def test_unknown_cumulative_time_and_failure_redacted(tmp_path):
    t = create(tmp_path)
    emit(t, "run_started", 30)
    emit(t, "heartbeat", 31, loss=float("nan"))
    emit(t, "run_failed", 31, failure="/private/path/token=secret")
    final = read(t)[-1]
    assert final["cumulative_elapsed_sec"] is None and final["cumulative_time_source"] == "unknown"
    assert final["non_finite_loss"] and final["loss"] is None and final["status"] == "failed"
    assert final["failure"] == "trainer_exception" and "secret" not in t.path.read_text()


def test_opt_in_invalid_labels_duplicate_session_and_io_failure_are_safe(tmp_path):
    assert create(tmp_path, args(telemetry=False)) is None
    assert list(tmp_path.iterdir()) == []
    assert create(tmp_path, args(telemetry_session="../escape")) is None
    assert create(tmp_path, args(telemetry_dataset_stage="https://example.com/private")) is None
    t = create(tmp_path)
    assert create(tmp_path) is None
    emit(t, "run_started", 30)
    t.path.unlink()
    t.path.mkdir()  # simulated write failure; don't propagate to trainer
    emit(t, "heartbeat", 31)
    assert t.disabled


def test_training_emitter_resume_with_synthetic_fixture(sample_data, tmp_path):
    from tests.pretrain.conftest import tiny_config
    from bloom.pretrain import train
    cfg = tiny_config(tmp_path / "config.json")
    common = ["--config", str(cfg), "--tokenizer", str(sample_data / "tokenizer.json"),
              "--data", str(sample_data), "--out", str(tmp_path / "run"), "--total-tokens", "512",
              "--micro-batch", "2", "--grad-accum", "2", "--warmup-steps", "1", "--device", "cpu",
              "--deterministic", "--log-every", "1", "--eval-every-steps", "2", "--eval-windows", "2",
              "--ckpt-every-steps", "1", "--telemetry", "--telemetry-model", "synthetic-only",
              "--telemetry-lineage", "tiny"]
    train.main(common + ["--telemetry-session", "first", "--max-steps-this-session", "2"])
    rows = [json.loads(r) for r in (tmp_path / "run/telemetry-first.jsonl").read_text().splitlines()]
    assert rows[-1]["status"] == "completed" and rows[-1]["step"] == 2 and not rows[-1]["finished"]
    assert rows[-1]["validation_step"] == 2 and rows[-1]["checkpoint_step"] == 2
    train.main(common + ["--telemetry-session", "second"])
    rows2 = [json.loads(r) for r in (tmp_path / "run/telemetry-second.jsonl").read_text().splitlines()]
    assert rows2[0]["session_start_step"] == 2 and rows2[0]["session_start_tokens"] == 256
    assert rows2[-1]["status"] == "completed" and rows2[-1]["step"] == 4 and rows2[-1]["finished"]
    assert rows2[-1]["cumulative_elapsed_sec"] is None and rows2[-1]["durable_checkpoint_step"] is None
    state = json.loads((tmp_path / "run/checkpoints/step-0000004/state.json").read_text())
    assert state["step"] == rows2[-1]["checkpoint_step"] and state["weights_sha256"] and state["optimizer_sha256"] and state["rng_sha256"]


def test_live_github_status_pusher_mocked_http(tmp_path, monkeypatch):
    import base64
    import io
    from bloom.pretrain.telemetry import _GitHubStatusPusher, Telemetry

    store = {
        "sha": "sha-initial",
        "doc": {
            "schema_version": 1,
            "mode": "observed_snapshot",
            "events": [{"session_id": "prev-session", "sequence": 1, "event_type": "checkpoint_durable"}],
        },
    }
    calls = []

    class _Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=10.0):
        method = req.get_method()
        calls.append((method, req.full_url))
        assert req.get_header("Authorization") == "Bearer test-token"
        if method == "GET":
            encoded = base64.b64encode(json.dumps(store["doc"]).encode("utf-8")).decode("ascii")
            return _Resp(json.dumps({"sha": store["sha"], "content": encoded}).encode("utf-8"))
        if method == "PUT":
            body = json.loads(req.data.decode("utf-8"))
            assert body["branch"] == "training-telemetry"
            assert body["sha"] == store["sha"]
            store["doc"] = json.loads(base64.b64decode(body["content"]).decode("utf-8"))
            store["sha"] = f"sha-{len(calls)}"
            return _Resp(json.dumps({"content": {"sha": store["sha"]}}).encode("utf-8"))
        raise AssertionError(f"unexpected method {method}")

    pusher = _GitHubStatusPusher(
        repo="InterstellarNerd8760/centauri-bloom",
        branch="training-telemetry",
        path="status.json",
        token="test-token",
        interval_s=0.05,
        opener=fake_urlopen,
    )
    monkeypatch.setenv("BLOOM_TELEMETRY_GITHUB_TOKEN", "test-token")
    t = create(tmp_path, args(telemetry_session="s5-live-test"))
    t.pusher = pusher
    emit(t, "run_started", 30)
    val = {
        "_all": {"loss": 2.9, "bits_per_byte": 0.91, "tokens": 64},
        "wikipedia": {"loss": 2.7, "bits_per_byte": 0.85, "tokens": 32},
        "youtube-commons": {"loss": 3.1, "bits_per_byte": 0.97, "tokens": 32},
    }
    emit(t, "validation", 35, val=val)
    emit(t, "heartbeat", 36, loss=2.8, lr=6e-4, grad_norm=0.4)
    emit(t, "run_completed", 36, stop_reason="max steps", finished=False)
    t.close(timeout=5.0)

    assert store["doc"]["schema_version"] == 1
    assert store["doc"]["mode"] == "observed_snapshot"
    s5_events = [e for e in store["doc"]["events"] if e["session_id"] == "s5-live-test"]
    assert [e["event_type"] for e in s5_events] == ["run_started", "validation", "heartbeat", "run_completed"]
    assert set(s5_events[1]["validation_by_source"]) == {"_all", "wikipedia", "youtube-commons"}
    assert store["doc"]["events"][0]["session_id"] == "prev-session"
    assert any(m == "PUT" for m, _ in calls)


def test_live_github_status_pusher_failure_is_isolated(tmp_path):
    import urllib.error
    from bloom.pretrain.telemetry import _GitHubStatusPusher

    def failing_urlopen(req, timeout=10.0):
        raise urllib.error.URLError("network down")

    t = create(tmp_path, args(telemetry_session="s5-fail-isolated"))
    t.pusher = _GitHubStatusPusher(
        repo="InterstellarNerd8760/centauri-bloom",
        branch="training-telemetry",
        path="status.json",
        token="secret-should-not-leak",
        interval_s=0.01,
        opener=failing_urlopen,
    )
    emit(t, "run_started", 30)
    emit(t, "run_completed", 31, stop_reason="max steps", finished=False)
    t.close(timeout=5.0)
    assert not t.disabled
    rows = read(t)
    assert len(rows) == 2 and rows[-1]["status"] == "completed"
