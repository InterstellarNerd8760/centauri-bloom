"""Open a Hugging Face PR on Centauri-Bloom/Bloom-Text-0.3 with the Chat 0.4 SFT export (SFT on session 3). Never commits to main.

Historical alias: "Chat 0.4" is the earlier name of the Bloom Chat 0.3 fine-tune from session 3, now on
Centauri-Bloom/Bloom-Text-0.3 refs/pr/5 (98.4M parameters, 12 layers). It is not part of the 197.7M Bloom 0.4 generation.
"""
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

EXP = Path("/workspace/bloom-100m/sft/chat04-export/unzipped")
CARD = Path("/workspace/bloom-100m/hf/Bloom-Chat-0.4-README.md")
REPO = "Centauri-Bloom/Bloom-Text-0.3"
WANT_SHA = "cef33a07c04ad7443ab247796cec2f8a60d1b1b87283c574be8d09e2d174770b"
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
if not (m["val_loss_assistant_tokens"]["sft"] < 0.8662 and m["locked_arithmetic_chat_exact"] >= 0.673 and m["stopped_by_eot"] >= 0.99):
    sys.exit("does not beat Chat 0.3")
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
    commit_message="Bloom Chat 0.4 (SFT on session 3, step 30,518)",
    commit_description=(
        "Instruction-tuned Bloom 100M (Chat 0.4) from Text 0.3 session 3 (refs/pr/4, step 30,518). "
        "1,571 steps, 5 epochs, peak LR 8e-5, 108,105 examples. Validation loss on assistant tokens 0.8199 (Chat 0.3: 0.8662). "
        "Locked arithmetic chat exact 67.8% on 205 items (Chat 0.3: 67.3%), stopped with end-of-text on every locked item. "
        "Files are opened as a PR only; this does not change main or replace base-model checkpoints."
    ),
)
print("PR_URL", info.pr_url)
if getattr(info, "pr_revision", None):
    print("PR_REVISION", info.pr_revision)
if getattr(info, "oid", None):
    print("COMMIT", info.oid)
