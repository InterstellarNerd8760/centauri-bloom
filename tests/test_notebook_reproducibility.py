"""Every committed notebook is valid JSON and every code cell compiles."""
import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("notebooks/*.ipynb")) + sorted(ROOT.glob("training/**/*.ipynb"))
MAGIC = re.compile(r"^\s*[%!]")


def code_cells(path):
    nb = json.loads(path.read_text())
    assert nb["nbformat"] == 4
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = cell["source"]
            yield i, "".join(src) if isinstance(src, list) else src


def test_notebooks_are_listed_in_the_index():
    index = (ROOT / "training" / "README.md").read_text()
    for path in NOTEBOOKS:
        assert path.name in index, f"{path.name} is missing from training/README.md"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_compile(path):
    for i, src in code_cells(path):
        cleaned = "\n".join("pass" if MAGIC.match(line) else line for line in src.splitlines())
        ast.parse(cleaned, filename=f"{path.name}:cell{i}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_referenced_configs_exist(path):
    text = path.read_text()
    for ref in set(re.findall(r"(?:bloom-100m/)?configs/[A-Za-z0-9_.-]+\.json", text)):
        assert (ROOT / ref).is_file() or (ROOT / "bloom-100m" / ref).is_file(), f"{path.name} references missing {ref}"


def test_kaggle_notebooks_match_their_generator(tmp_path):
    """Generated Kaggle notebooks under training/pretraining/kaggle/ must stay in sync with build_notebooks.py."""
    import shutil
    import subprocess
    import sys
    src = ROOT / "training" / "pretraining" / "kaggle"
    for f in src.iterdir():
        if f.suffix in (".py", ".ipynb"):
            shutil.copy(f, tmp_path / f.name)
    subprocess.run([sys.executable, str(tmp_path / "build_notebooks.py")], check=True, cwd=tmp_path)
    for nb in sorted(src.glob("*.ipynb")):
        assert (tmp_path / nb.name).read_text() == nb.read_text(), f"{nb.name} differs from build_notebooks.py output"
    assert (tmp_path / "train.ipynb").read_text() == (ROOT / "notebooks" / "train.ipynb").read_text(), "notebooks/train.ipynb differs from build_notebooks.py output"


def test_kaggle_notebooks_pin_a_main_commit_and_support_current_options():
    pre = "\n".join(s for _, s in code_cells(ROOT / "training/pretraining/kaggle/bloom-100m-pretrain.ipynb"))
    shards = "\n".join(s for _, s in code_cells(ROOT / "training/pretraining/kaggle/bloom-100m-shard-builder.ipynb"))
    session = "\n".join(s for _, s in code_cells(ROOT / "notebooks/train.ipynb"))
    assert "--allow-data-switch" in pre and "--telemetry" in pre
    assert "bloom-0.4-200m.json" in pre and "bloom-0.3-100m.json" in pre
    assert '"--mix", MIX' in shards
    for text in (pre, shards, session):
        assert 'REPO_REF = "main"' in text
    for text in (pre, shards):
        assert "westonrosch/" not in text


def test_universal_session_notebook_setup_and_safety():
    """The universal Kaggle session notebook puts setup/auth in Cell 1, never prints secrets, and opens HF PRs only."""
    nb_path = ROOT / "notebooks/train.ipynb"
    cells = [s for _, s in code_cells(nb_path)]
    assert len(cells) == 4
    cell1, cell2, cell3, cell4 = cells
    joined = "\n".join(cells)

    # Cell 1 owns all setup, tokens, shard/data-switch policy, presets, and explicit authorization before anything runs.
    for token in (
        "MODEL_PRESET", "START_MODE", "DATA_SWITCH_MODE", "SHARD_DATASET",
        "TRAIN_HOURS", "HARD_STOP_HOURS", "TARGET_STEP", "AUTHORIZE_RUN",
        "HF_TOKEN", "BLOOM_TELEMETRY_GITHUB_TOKEN", "UserSecretsClient",
        "ipywidgets", "widgets.Password", "KAGGLE_KERNEL_RUN_TYPE",
        "westonrosch.com/projects/centauri-bloom/training/",
        "exact cursor-resume", "--allow-data-switch",
    ):
        assert token in cell1, f"Missing {token!r} in notebooks/train.ipynb Cell 1"

    # Cell 1 executes cleanly in headless mode without hanging or printing secrets.
    ns = {}
    exec(cell1, ns)
    cfg = ns["get_session_config"]()
    assert cfg["MODEL_PRESET"] == "0.4"
    assert cfg["HF_REPO"] == "Centauri-Bloom/Bloom-Text-0.4"
    assert cfg["START_MODE"] == "resume_hf_latest"
    assert cfg["DATA_SWITCH_MODE"] == "auto"
    assert cfg["AUTHORIZE_RUN"] is False
    assert set(ns["MODEL_PRESETS"].keys()) >= {"0.4", "0.3", "custom"}

    # Cell 2 gates on AUTHORIZE_RUN and auto-discovers latest HF checkpoint.
    assert 'if not CFG["AUTHORIZE_RUN"]:' in cell2
    assert r"training/session-(\d+)/checkpoints/step-(\d+)/state\.json" in cell2
    assert "DATA_SWITCH_MODE" in cell2

    # Cell 3 supports live telemetry and never leaves token in env dict.
    assert "--telemetry-github-repo" in cell3
    assert 'train_env.pop("BLOOM_TELEMETRY_GITHUB_TOKEN", None)' in cell3

    # Cell 4 uploads only via PR (create_pr=True) and never hardcodes or prints tokens.
    assert "create_pr=True" in cell4
    for pattern in (r"\bhf_[A-Za-z0-9]{20,}\b", r"\bghp_[A-Za-z0-9]{20,}\b", r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"):
        assert not re.search(pattern, joined), f"Hardcoded token pattern {pattern!r} found in notebooks/train.ipynb"
    for forbidden in ("print(hf_token", "print(tel_token", "print(_RUNTIME_SECRETS"):
        assert forbidden not in joined, f"Forbidden secret print {forbidden!r} found in notebooks/train.ipynb"
