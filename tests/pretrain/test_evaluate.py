"""End-of-session evals and export on a tiny trained checkpoint."""
import json
from tests.pretrain.conftest import tiny_config
from bloom.pretrain import train, evaluate, export


def test_parsers():
    assert evaluate.parse_plain("60\nWhat is") == "60"
    assert evaluate.parse_plain("ones: 2 + 3 = 5, write 5\nSo the answer is 1,234.") == "1234"
    assert evaluate.parse_plain("I think so") is None
    assert evaluate.parse_chat(" It is 60.\nUser: hi 7") == "60"


def test_evaluate_and_export(sample_data, tmp_path):
    cfg = tiny_config(tmp_path / "cfg.json")
    out = tmp_path / "run"
    train.main(["--config", str(cfg), "--tokenizer", str(sample_data / "tokenizer.json"), "--data", str(sample_data),
                "--out", str(out), "--total-tokens", str(4 * 4 * 32), "--micro-batch", "2", "--grad-accum", "2",
                "--warmup-steps", "1", "--device", "cpu", "--eval-windows", "2"])
    rep = evaluate.run(out / "checkpoints", cfg, sample_data / "tokenizer.json", sample_data, tmp_path / "eval.json",
                       windows=2, device="cpu", max_items=6, sample_tokens=8)
    assert rep["step"] == 4 and rep["arithmetic"]["n"] == 5          # 5 numeric probes among the first 6
    assert "_all" in rep["val"] and len(rep["samples"]) == 4
    ls = evaluate.lines(rep)
    assert ls[0].startswith("EVAL step 4/4") and any(l.startswith("EVAL locked arithmetic") for l in ls)
    m = export.export(train.find_latest(out / "checkpoints"), cfg, sample_data / "tokenizer.json", tmp_path / "exp",
                      tmp_path / "eval.json")
    assert m["eval"]["locked_arithmetic_n"] == 5
    assert {p.name for p in (tmp_path / "exp").iterdir()} >= {"model.safetensors", "model.f16.safetensors",
                                                              "config.json", "tokenizer.json", "metrics.json", "eval.json"}


def test_export_into_folder_holding_eval(sample_data, tmp_path):
    """The notebook writes eval.json straight into export/, then exports there."""
    cfg = tiny_config(tmp_path / "cfg.json")
    out = tmp_path / "run"
    train.main(["--config", str(cfg), "--tokenizer", str(sample_data / "tokenizer.json"), "--data", str(sample_data),
                "--out", str(out), "--total-tokens", str(2 * 4 * 32), "--micro-batch", "2", "--grad-accum", "2",
                "--warmup-steps", "1", "--device", "cpu", "--eval-windows", "2"])
    exp = tmp_path / "export"
    evaluate.run(out / "checkpoints", cfg, sample_data / "tokenizer.json", sample_data, exp / "eval.json",
                 windows=2, device="cpu", max_items=2, sample_tokens=4)
    m = export.export(train.find_latest(out / "checkpoints"), cfg, sample_data / "tokenizer.json", exp, exp / "eval.json")
    assert "eval" in m and (exp / "metrics.json").is_file()
