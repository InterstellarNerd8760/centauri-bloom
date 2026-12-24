
from bloom import progress_eval as pe


def test_math_exact_and_signed():
    assert pe.matches(" -15\n", "-15", integer=True)
    assert not pe.matches("15", "-15", integer=True)
    assert not pe.matches("A wrong calculation gives 11, maybe -15", "-15", integer=True)
    assert not pe.matches("-15\nUser: hi", "-15", integer=True)
    assert not pe.matches("The answer is -15", "-15", integer=True)
    assert pe.completion_text(" OK\nUser: fake") == "OK"


def test_history_uses_real_answers_and_context_exclusion():
    seen = []
    def generate(history, prompt, max_new):
        seen.append((list(history), prompt, max_new))
        raw = "miss"
        if prompt.startswith("My fictional rover"):
            raw = "wrong acknowledgement\nUser: fake"
        if prompt.startswith("What is my rover"):
            raw = "Neral"
        dropped = 1 if prompt.startswith("What are its name") else 0
        return {"raw": raw, "dropped_turns": dropped}
    report = pe.evaluate(generate)
    assert len(report["math"]) == 12 and len(report["chat"]) == 10 and len(report["stories"]) == 3
    assert seen[13][0][0][1] == "wrong acknowledgement"
    assert report["chat"][0]["diagnostics"]["role_leak"]
    assert report["chat"][3]["exact"]
    assert report["chat"][-1]["exact"] is None
    assert report["summary"]["chat"]["excluded_context"] == 1
    assert all(s["human_review"] is None for s in report["stories"])
    assert report["fixture_sha256"] == pe.digest(pe.fixture())


def test_fit_reserves_generation_budget_and_whole_turns():
    encode = list
    history = [("first", "a" * 100), ("second", "OK")]
    text, ids, dropped = pe.fit_prompt(history, "now", 10, 90, encode)
    assert dropped == 1 and "first" not in text and "second" in text
    assert len(ids) + 10 <= 90
    try:
        pe.fit_prompt([], "x" * 100, 10, 90, encode)
    except ValueError as e:
        assert "exceed" in str(e)
    else:
        raise AssertionError("oversized current prompt silently accepted")


def test_fixture_distinct_from_existing_locked_prompts():
    import json
    from pathlib import Path
    locked = json.loads((Path(__file__).parents[1] / "datasets/rft-eval-v1/locked-eval.json").read_text())
    prior = {r["prompt"].casefold().strip() for r in locked["items"]}
    fixture = pe.fixture()
    ids = [r["id"] for key in ("math", "chat", "stories") for r in fixture[key]]
    assert len(ids) == len(set(ids))
    assert not any(r["prompt"].casefold().strip() in prior for key in ("math", "chat", "stories") for r in fixture[key])


def test_real_tiny_model_report(tmp_path):
    """Exercise real local checkpoint loading, cached generation and report metadata."""
    import json
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from bloom.model import Bloom, Config
    cfg = dict(vocab_size=4, context=512, width=8, heads=2, layers=1)
    model = Bloom(Config(**cfg))
    weights = tmp_path / "model.safetensors"
    save_file({k: v.detach().clone() for k, v in model.state_dict().items()}, str(weights))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    tokenizer = tmp_path / "tokenizer.json"
    tok = Tokenizer(models.WordLevel({"<|endoftext|>": 0, "[UNK]": 1, "User": 2, "Assistant": 3}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tokenizer))
    result = pe.run(weights, config, tokenizer, "synthetic-smoke-untrained", threads=1)
    assert result["provenance"]["revision"] == "synthetic-smoke-untrained"
    assert result["provenance"]["artifact_sha256"]["weights"] == pe.sha_file(weights)
    assert result["fixture_sha256"] == pe.FIXTURE_SHA256
    assert len(result["stories"]) == 3 and all("token_ids" in row for row in result["stories"])
    assert not any(s["human_review"] for s in result["stories"])
