"""Open a Hugging Face PR on Centauri-Bloom/Bloom-Text-0.3 with the Chat 0.5 SFT export (SFT on session 4). Never commits to main.

Historical alias: "Chat 0.5" is the earlier name of the Bloom Chat 0.3 fine-tune from session 4, now on
Centauri-Bloom/Bloom-Text-0.3 refs/pr/7 (98.4M parameters, 12 layers). It is not part of the 197.7M Bloom 0.4 generation.
"""
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

EXP = Path("/workspace/bloom-100m/sft/chat05-export")
CARD = Path("/workspace/bloom-100m/hf/Bloom-Chat-0.5-README.md")
REPO = "Centauri-Bloom/Bloom-Text-0.3"
WANT_SHA = "d62bd0833efbb4899c2f194dba7b83b0fca45f50e7baefbaf143372cb8d1303b"
FILES = ["model.safetensors", "model.f16.safetensors", "config.json", "tokenizer.json", "metrics.json", "eval.json"]

missing = [f for f in FILES if not (EXP / f).is_file()]
if missing:
    sys.exit(f"missing: {missing}")
cfg = json.loads((EXP / "config.json").read_text())
want = dict(vocab_size=16384, context=1024, width=768, heads=12, layers=12)
bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
if bad:
    sys.exit(f"config mismatch: {bad}")
m = json.loads((EXP / "metrics.json").read_text())
print("track", m.get("training_track"), "steps", m.get("steps"), "examples", m.get("train_examples"), "params", m.get("parameters"))
if m.get("training_track") != "instruction-tuning":
    sys.exit(f"unexpected training_track {m.get('training_track')}")
if m.get("steps") != 1571:
    sys.exit(f"unexpected steps {m.get('steps')}")
if not (m["val_loss_assistant_tokens"]["sft"] < 0.8199 and m["locked_arithmetic_chat_exact"] >= 0.678 and m["stopped_by_eot"] >= 0.99):
    sys.exit("does not beat Chat 0.4")
h = hashlib.sha256()
with (EXP / "model.safetensors").open("rb") as fh:
    for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
        h.update(chunk)
digest = h.hexdigest()
print("weights sha256", digest)
if digest != WANT_SHA:
    sys.exit("model.safetensors sha256 does not match the expected digest")
ws = m.get("weights_sha256")
if ws and ws != digest:
    sys.exit("model.safetensors sha256 does not match metrics.json")
print("weights sha256 OK")
token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("HF_TOKEN is not set")
api = HfApi(token=token)
ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(EXP / f)) for f in FILES]
ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(CARD)))
info = api.create_commit(
    REPO,
    ops,
    repo_type="model",
    create_pr=True,
    commit_message="Bloom Chat 0.5 (SFT on session 4, step 38,758)",
    commit_description=(
        "Instruction-tuned Bloom 100M (Chat 0.5) from Text 0.3 session 4 (refs/pr/6, step 38,758, base sha256 7a03cd03afeaa92e). "
        "1,571 steps, 5 epochs, peak LR 8e-5, 108,105 examples. Validation loss on assistant tokens 0.8006 (Chat 0.4: 0.8199). "
        "Locked arithmetic chat exact 70.2% on 205 items (Chat 0.4: 67.8%), stopped with end-of-text on every locked item. "
        "Files are opened as a PR only; this does not change main or replace base-model checkpoints."
    ),
)
print("PR_URL", info.pr_url)
if getattr(info, "pr_revision", None):
    print("PR_REVISION", info.pr_revision)
if getattr(info, "oid", None):
    print("COMMIT", info.oid)
