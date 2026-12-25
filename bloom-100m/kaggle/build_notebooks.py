"""Writes the three Kaggle notebooks in this folder. Usage: python build_notebooks.py [REPO_SHA]

REPO_SHA must be a full 40-hex commit on main (default: the commit the committed notebooks pin).
Re-run after editing this file so the .ipynb files stay in sync with it."""
import json
import sys
from pathlib import Path

SHA = sys.argv[1] if len(sys.argv) > 1 else "62680fbf5618471d40734825e3f2182754f119de"
REF = "main"
HERE = Path(__file__).resolve().parent


_ids = iter(range(10**6))


def md(s):
    return {"cell_type": "markdown", "id": f"cell-{next(_ids)}", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "id": f"cell-{next(_ids)}", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


GET_CODE = f'''
#@title Get the Bloom code (pinned commit on {REF}, cloned to /tmp so it is not part of the output)
import os, subprocess, sys
REPO = "https://github.com/InterstellarNerd8760/centauri-bloom.git"
REPO_REF = "{REF}"
REPO_SHA = "{SHA}"
LOCAL = os.environ.get("BLOOM100M_LOCAL_CODE")       # box testing only
if LOCAL:
    CODE = LOCAL
else:
    dst = "/tmp/centauri-bloom"
    if not os.path.isdir(dst):
        # Full clone (all branches) so any pinned commit on main can be checked out.
        subprocess.run(["git", "clone", "--quiet", REPO, dst], check=True)
    have = subprocess.run(["git", "-C", dst, "cat-file", "-e", REPO_SHA + "^{{commit}}"], capture_output=True).returncode == 0
    if not have:
        subprocess.run(["git", "-C", dst, "fetch", "--quiet", "origin"], check=True)
    subprocess.run(["git", "-C", dst, "checkout", "--quiet", REPO_SHA], check=True)
    head = subprocess.run(["git", "-C", dst, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    assert head == REPO_SHA, f"checked out {{head}}, expected {{REPO_SHA}}"
    CODE = dst + "/bloom-100m"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers>=0.19,<1", "safetensors", "huggingface_hub", "pyarrow", "datasets"], check=True)
sys.path.insert(0, CODE)
print("code:", CODE, "| commit", REPO_SHA)
'''

RUN_HELPER = '''
import subprocess, sys, os
def run(cmd, env=None, cwd=None):
    """Run a command, stream its output, return (returncode, full_output)."""
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})}, cwd=cwd or CODE)
    out = []
    for line in p.stdout:
        print(line, end="", flush=True); out.append(line)
    return p.wait(), "".join(out)

import os
def model_config(model_size):
    """0.3 lives in bloom-100m/configs; 0.4 lives in the repo-root configs folder."""
    if model_size == "0.3":
        return os.path.join(CODE, "configs", "bloom-0.3-100m.json")
    if model_size == "0.4":
        return os.path.join(os.path.dirname(CODE), "configs", "bloom-0.4-200m.json")
    raise ValueError("MODEL_SIZE must be 0.3 or 0.4")
'''

shards = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle_suggested_title": "bloom-100m-shard-builder",
        "kaggle": {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False, "dataSources": []},
    },
    "nbformat": 4, "nbformat_minor": 5,
    "cells": [
        md('''
# Bloom 100M: shard builder (CPU only)
Trains the 16,384-token digit-split tokenizer, then reads the pretraining mix straight from public HF parquet files and writes about 2B tokens of uint16 shards, a manifest with sha256 hashes, and a dataset README to `/kaggle/working/bloom-100m-shards/`.

**Kaggle settings:** Accelerator **None (CPU)** · Internet **On** · Secrets **none** (every source is public) · Persistence: off.
**Mix:** set `MIX = "s4"` (the original Bloom-Text-0.3 mix) or `MIX = "s5"` (the Bloom 0.4 mix: adds filtered Wikipedia and YouTube-Commons) in the settings cell. To reuse an existing tokenizer instead of training a new one, set `TOKENIZER` to the path of a `tokenizer.json` (for example one in an attached shard dataset).
**After it finishes:** Save Version (Save & Run All). Then, from the notebook's Output tab, choose **New Dataset**, give it a name (for example `bloom-100m-shards`) and attach that dataset to the pretraining notebook. Outside Kaggle, run the cells locally; output goes to `./bloom-100m-shards`.
**Expected:** about 4.1 GB of output. The box measured 150M tokens in 113 s on 8 cores, so on Kaggle's 4 cores this is an estimate of about 45 min–2 h, well inside the 12 h CPU limit. Read the last lines starting `SHARDS OK` / `NEXT`.
Jaron's instruction data is **not** used here; it only goes into SFT later.
'''),
        code('''
#@title Settings
import os
BOX_TEST = os.environ.get("BLOOM100M_BOX_TEST") == "1"   # tiny run on the box; False on Kaggle
MIX = "s4"                  # "s4" = original Bloom-Text-0.3 mix; "s5" = Bloom 0.4 mix (filtered Wikipedia + YouTube-Commons)
TOKENIZER = ""              # optional path to an existing tokenizer.json to reuse; blank = train a new tokenizer
TOTAL_TRAIN_TOKENS = 2.0e9
TOKENIZER_CHARS = 400e6
VAL_TOKENS = 1.0e6          # per source
SEED = 1003
OUT = "/kaggle/working/bloom-100m-shards" if os.path.isdir("/kaggle/working") else os.path.abspath("bloom-100m-shards")
TMP = "/tmp/bloom100m-dl"
assert MIX in ("s4", "s5"), "MIX must be s4 or s5"
if BOX_TEST:
    TOTAL_TRAIN_TOKENS, TOKENIZER_CHARS, VAL_TOKENS = 2.0e7, 4.0e7, 2.0e5
    OUT = os.environ["BLOOM100M_BOX_OUT"]
print(dict(MIX=MIX, TOKENIZER=TOKENIZER or "(train new)", TOTAL_TRAIN_TOKENS=TOTAL_TRAIN_TOKENS, TOKENIZER_CHARS=TOKENIZER_CHARS, OUT=OUT, BOX_TEST=BOX_TEST))
'''),
        code('''
#@title Machine check (CPU, RAM, disk)
import shutil, os
print("CPUs:", os.cpu_count())
try:
    print("RAM GB:", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1))
except Exception as e:
    print("RAM unknown", e)
os.makedirs(OUT, exist_ok=True)
for p in (OUT, "/tmp"):
    du = shutil.disk_usage(p); print(p, "free GB:", round(du.free / 2**30, 1))
need_gb = TOTAL_TRAIN_TOKENS * 2 / 2**30 * 1.05 + 5
assert shutil.disk_usage("/tmp").free / 2**30 > need_gb, f"need about {need_gb:.0f} GB free disk"
'''),
        code(GET_CODE),
        code(RUN_HELPER),
        code('''
#@title Build tokenizer + shards (the long step)
import time
t0 = time.time()
cmd = [sys.executable, "-u", "-m", "bloom100m.build_data", "--out", OUT, "--mix", MIX,
       "--tokenizer-chars", str(TOKENIZER_CHARS), "--total-train-tokens", str(TOTAL_TRAIN_TOKENS),
       "--val-tokens", str(VAL_TOKENS), "--seed", str(SEED)]
if TOKENIZER:
    cmd += ["--tokenizer", TOKENIZER]
rc, log = run(cmd, env={"TMPDIR": "/tmp"})
assert rc == 0, "build failed: read the error above"
print(f"build took {(time.time() - t0) / 60:.1f} min")
'''),
        code('''
#@title Verify hashes, write the dataset README, final lines
import json, pathlib, hashlib
from bloom100m.shards import verify_files
from bloom100m.sources import get_sources
out = pathlib.Path(OUT)
m = json.loads((out / "manifest.json").read_text())
verify_files(out, m)
tok_sha = hashlib.sha256((out / "tokenizer.json").read_bytes()).hexdigest()
assert tok_sha == m["tokenizer_sha256"]
files = [p for p in out.rglob("*") if p.is_file()]
size = sum(p.stat().st_size for p in files)
rows = []
for s in get_sources(m.get("plan", {}).get("mix", MIX)):
    e = m["sources"][s.name]
    rows.append(f"| {s.name} | {s.repo or 'generated'} | {s.license} | {e['train']['tokens']:,} | {e['share_actual']:.3f} | {e['train_bytes_per_token']:.2f} |")
    print(f"{s.name:14s} train {e['train']['tokens']:>13,} tok  share {e['share_actual']:.3f}  val {e['val']['tokens']:>9,}  {e['train_bytes_per_token']:.2f} B/tok  revision {str(e.get('revision'))[:12]}")
(out / "README.md").write_text("\\n".join([
    "# bloom-100m-shards",
    f"Pretraining shards for Centauri Bloom (mix {m.get('plan', {}).get('mix', MIX)}). uint16 token ids, documents end with <|endoftext|> (id 0).",
    f"Tokenizer sha256 {tok_sha}. Manifest has per-file sha256, source revisions and licenses.",
    "", "| source | HF dataset | license | train tokens | share | bytes/token |", "|---|---|---|---|---|---|", *rows, "",
    "Wikipedia (GoodWiki or filtered Wikipedia) and Stack Exchange text is CC BY-SA 4.0, credited to their contributors.",
]))
print(f"SHARDS OK: mix {m.get('plan', {}).get('mix', MIX)} | {m['train_tokens_total']:,} train tokens | {len(files)} files | {size / 2**30:.2f} GB | tokenizer sha256 {tok_sha}")
print(f"MANIFEST sha256 {hashlib.sha256((out / 'manifest.json').read_bytes()).hexdigest()}")
print("NEXT: Save Version, then Output tab > New Dataset > choose a name (e.g. bloom-100m-shards); attach that dataset to bloom-100m-pretrain")
'''),
    ],
}

speed = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle_suggested_title": "bloom-100m-speed-test",
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True, "dataSources": []},
    },
    "nbformat": 4, "nbformat_minor": 5,
    "cells": [
        md('''
# Bloom 100M: 30-minute T4×2 speed test (uploads nothing)
Runs the real 98.4M model (fp16 AMP, AdamW, 1024 context, 65,536 tokens per optimizer step) for a few minutes on **1 T4**, then on **2 T4s with DDP** (`torchrun`). It prints tokens/s, peak memory and loss sanity checks, then checks fp16 checkpoint save and resume on the GPU.
If a shard dataset (for example `bloom-100m-shards`) is attached it uses that; otherwise it builds a small shard sample from HF first (about 3–5 min).

**Kaggle settings:** Accelerator **GPU T4 x2** · Internet **On** · Secrets **none** · optional input: any shard dataset built by the shard builder. Set `MODEL_SIZE` to `0.3` (98.4M) or `0.4` (197.7M).
**Expected run time:** about 20–30 min (estimate).
**Read the final lines:** `SPEEDTEST 1xT4`, `SPEEDTEST 2xT4 DDP`, `LOSS SANITY ...`, `SCALING`, `ESTIMATE ...`, `RESUME CHECK`, `SPEEDTEST DONE`.
'''),
        code('''
#@title Settings
import os, glob
BOX_TEST = os.environ.get("BLOOM100M_BOX_TEST") == "1"     # CPU + tiny model on the box; False on Kaggle
STEPS = 60                  # per run; timing starts after 5 warmup steps
MAX_SECONDS = 300           # cap per run (timed part)
MICRO_BATCH = 8             # per GPU; falls back to 4 on out-of-memory
GLOBAL_SEQS = 64            # 64 x 1024 = 65,536 tokens per optimizer step, same for 1 and 2 GPUs
INPUT_ROOT = "/kaggle/input"
attached = [p for p in glob.glob(os.path.join(INPUT_ROOT, "**", "manifest.json"), recursive=True)
            if os.path.isfile(os.path.join(os.path.dirname(p), "tokenizer.json"))]
SHARDS = os.path.dirname(sorted(attached)[0]) if attached else "/tmp/bloom100m-speed-shards"
MODEL_SIZE = "0.3"          # "0.3" = 98.4M (bloom-100m/configs/bloom-0.3-100m.json); "0.4" = 197.7M (configs/bloom-0.4-200m.json at the repo root)
CONFIG = None               # set after the code is downloaded; None = the MODEL_SIZE config
if BOX_TEST:
    STEPS, MAX_SECONDS, MICRO_BATCH, GLOBAL_SEQS = 12, 60, 2, 8
    SHARDS = os.environ["BLOOM100M_BOX_OUT"]
    CONFIG = os.environ["BLOOM100M_BOX_CONFIG"]
print("shards:", SHARDS, "(attached dataset)" if attached else "(will build a sample)")
'''),
        code('''
#@title GPU check
import subprocess, torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "GB")
if not BOX_TEST:
    assert torch.cuda.device_count() >= 2, "Set Accelerator to GPU T4 x2"
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
'''),
        code(GET_CODE),
        code(RUN_HELPER),
        code('''
#@title Shard sample (only if the dataset is not attached)
import os, sys
if not os.path.isfile(os.path.join(SHARDS, "manifest.json")):
    rc, _ = run([sys.executable, "-u", "-m", "bloom100m.build_data", "--out", SHARDS, "--mix", "s4",
                 "--tokenizer-chars", "3e7", "--total-train-tokens", "8e7", "--val-tokens", "2e5",
                 "--only", "fineweb-edu", "--only", "finemath", "--only", "arithmetic", "--only", "tinystories",
                 "--shard-tokens", "20000000"])
    assert rc == 0
print(open(os.path.join(SHARDS, "manifest.json")).read()[:400])
'''),
        code('''
#@title Speed: 1 GPU, then 2 GPUs (DDP)
import os, sys
REPORT = "/tmp/bloom100m-speedtest.jsonl"
if os.path.exists(REPORT): os.remove(REPORT)
TOK = os.path.join(SHARDS, "tokenizer.json")
if CONFIG is None:
    CONFIG = model_config(MODEL_SIZE)
print("config:", CONFIG)
def flags(mb, label):
    f = ["--data", SHARDS, "--tokenizer", TOK, "--micro-batch", str(mb), "--global-seqs", str(GLOBAL_SEQS),
         "--steps", str(STEPS), "--max-seconds", str(MAX_SECONDS), "--report", REPORT, "--label", label]
    return f + (["--config", CONFIG] if CONFIG else [])
def speed(nproc, label):
    for mb in (MICRO_BATCH, MICRO_BATCH // 2):
        if nproc == 1:
            cmd = [sys.executable, "-u", "-m", "bloom100m.speedtest"] + flags(mb, label)
            env = {"CUDA_VISIBLE_DEVICES": "0"} if not BOX_TEST else {}
        else:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(nproc),
                   "--master_port", "29541", "-m", "bloom100m.speedtest"] + flags(mb, label)
            env = {"OMP_NUM_THREADS": "2"}
        rc, out = run(cmd, env=env)
        if rc == 0:
            return mb
        if "out of memory" not in out.lower():
            raise RuntimeError(f"{label} failed (not OOM); see log above")
        print(f"OOM at micro-batch {mb}; retrying smaller", flush=True)
    raise RuntimeError(label + " ran out of memory even at the smaller micro-batch")
mb1 = speed(1, "1xT4" if not BOX_TEST else "1xCPU")
mb2 = speed(2, "2xT4 DDP" if not BOX_TEST else "2xCPU DDP")
'''),
        code('''
#@title fp16 checkpoint save + resume on the GPU (real trainer, 2 + 2 steps, in /tmp)
import json, os, shutil, sys
RUN = "/tmp/bloom100m-resume-check"
shutil.rmtree(RUN, ignore_errors=True)
mb = mb1
base = [sys.executable, "-u", "-m", "bloom100m.train", "--config", CONFIG,
        "--tokenizer", TOK, "--data", SHARDS, "--out", RUN, "--total-tokens", str(4 * mb * 1024 if not BOX_TEST else 4 * mb * 32),
        "--micro-batch", str(mb), "--grad-accum", "1", "--warmup-steps", "2", "--eval-every-steps", "1000",
        "--eval-windows", "4", "--log-every", "1", "--ckpt-every-steps", "1000"]
env = {"CUDA_VISIBLE_DEVICES": "0"} if not BOX_TEST else {}
rc1, _ = run(base + ["--max-steps-this-session", "2"], env=env)
rc2, out2 = run(base, env=env)
ck = os.path.join(RUN, "checkpoints")
st = json.load(open(os.path.join(ck, json.load(open(os.path.join(ck, "latest.json")))["checkpoint"], "state.json")))
ok = rc1 == 0 and rc2 == 0 and "resumed from" in out2 and st["step"] == 4
RESUME_LINE = f"RESUME CHECK: {'OK' if ok else 'FAILED'} (resumed at step 2, finished step {st['step']}, skipped fp16 steps {st['skipped_steps']})"
shutil.rmtree(RUN, ignore_errors=True)
print(RESUME_LINE)
'''),
        code('''
#@title Final lines
import json
from bloom100m.speedtest import summarize
for r in (json.loads(l) for l in open(REPORT)):
    print(f"SPEEDTEST {r['label']}: {r['tokens_per_second']:,.0f} tok/s | {r['seconds_per_step']:.2f} s/step | "
          f"micro {r['micro_batch']} x accum {r['grad_accum']} x {r['world']} | peak mem {r['peak_mem_gb_per_gpu']:.2f} GB/GPU | "
          f"fp16 skipped {r['skipped_steps']} | {r['gpu']}")
for line in summarize(REPORT):
    print(line)
print(RESUME_LINE)
print("SPEEDTEST DONE: nothing was uploaded or saved outside /tmp")
'''),
    ],
}

pretrain = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle_suggested_title": "bloom-100m-pretrain",
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                   "dataSources": []},
    },
    "nbformat": 4, "nbformat_minor": 5,
    "cells": [
        md('''
# Bloom pretraining session (Bloom-Text-0.3 98.4M, or Bloom 0.4 197.7M)
Trains the 98.4M Bloom from scratch on both T4s (DDP, fp16), 65,536 tokens per step, one warmup-stable-decay schedule over 2.0B tokens (30,518 steps). It stops on its own after about **11 h of training** (and always by 11.5 h after the notebook starts). It checkpoints every 30 min and at the end: weights, AdamW, grad scaler, global step (the LR comes from it), data cursors and every rank's RNG. Then it runs evals (val bits-per-byte per source, the locked arithmetic eval, sample text) and leaves export-ready files in `/kaggle/working/export`. **Nothing is uploaded and no secrets are needed.** Jaron's data is never read.

**Kaggle settings:** Accelerator **GPU T4 x2** · Internet **On** (only to clone the pinned code) · Secrets **none** · Persistence off. Run it with **Save Version → Save & Run All (Commit)** so it runs in the background for up to 12 h.
**Inputs:** session 1: a shard dataset built by `bloom-100m-shard-builder.ipynb` (Add Input → Datasets; any owner, it is found automatically). Session 2 and later: the same dataset **plus this notebook's previous version output** (Add Input → Your Work → Notebooks → this notebook, pick the latest version), and set `SESSION = 2` below.
**Options in the settings cell:** `MODEL_SIZE` = `0.3` (98.4M, `bloom-100m/configs/bloom-0.3-100m.json`) or `0.4` (197.7M, `configs/bloom-0.4-200m.json` at the repo root). `ALLOW_DATA_SWITCH = True` lets a resumed run continue on shards with a different manifest (for example a checkpoint trained on the `s4` mix continuing on `s5` shards). `TELEMETRY = True` writes local public-metric JSONL; `TELEMETRY_LIVE_GITHUB = True` also pushes `status.json` about every 30 s, but only if a GitHub token is available as the `BLOOM_TELEMETRY_GITHUB_TOKEN` environment variable or a Kaggle secret labelled `BLOOM_TELEMETRY_GITHUB_TOKEN` or `bloom-trading-metrics`. Without a token, training continues and telemetry stays local.
**Expected run time:** about 11 h 15 min (11 h training + setup + about 5–10 min of evals and export).
**Read the final lines:** `TRAIN ...`, `CHECKPOINT ...`, `EVAL ...`, `SAMPLE ...`, `EXPORT ...`, `NEXT ...`, `PRETRAIN SESSION <n> DONE ...`.
'''),
        code('''
#@title Settings  (SESSION changes between sessions; the options below are optional)
import os, time
T0 = time.time()                 # notebook start; the hard stop is measured from here
SESSION = 1                      # 1 = start from scratch; 2, 3, ... = resume from the attached previous output
TRAIN_HOURS = 11.0               # training time this session
HARD_STOP_HOURS = 11.5           # training must have stopped by this long after the notebook started
TOTAL_TOKENS = 2.0e9             # whole run, all sessions (can only be raised before the decay starts)
MICRO_BATCH, GRAD_ACCUM, NPROC = 8, 4, 2      # 8 x 4 x 2 GPUs x 1024 = 65,536 tokens per step
PEAK_LR, WARMUP_STEPS, SEED = 6e-4, 1000, 1003
CKPT_EVERY_S, EVAL_EVERY_STEPS = 1800, 1000
EXPECT = {"tokenizer": ("5f378a4a", "5f29"), "manifest": ("341176b1", "671f")}   # sha256 prefix/suffix of the original v1 shards
REQUIRE_EXPECTED_HASHES = False  # True = stop unless the attached shards are exactly the original v1 shards; shard files are always checked against the manifest
MODEL_SIZE = "0.3"               # "0.3" = 98.4M (bloom-100m/configs/bloom-0.3-100m.json); "0.4" = 197.7M (configs/bloom-0.4-200m.json at the repo root)
CONFIG_PATH = ""                 # optional explicit config path; blank = the MODEL_SIZE config
SHARD_DATASET = ""               # optional folder name of your shard dataset under the input root; blank = auto-discover
ALLOW_DATA_SWITCH = False        # True = resume onto shards with a different manifest (e.g. s4 checkpoint -> s5 shards)
TELEMETRY = False                # True = write local public-metric telemetry JSONL (no network)
TELEMETRY_LIVE_GITHUB = False    # True = also push status.json about every 30 s (needs a GitHub token; skipped if none)
TELEMETRY_GITHUB_REPO = "InterstellarNerd8760/centauri-bloom"   # repo that receives status.json on the training-telemetry branch
TELEMETRY_MODEL = ""             # blank = Bloom-Text-0.3 or Bloom-Text-0.4 from MODEL_SIZE
TELEMETRY_LINEAGE = "bloom-pretrain"
INPUT_ROOT, WORK, CONFIG, DEVICE_FLAGS, MAX_STEPS = "/kaggle/input", "/kaggle/working", None, [], None
if not os.path.isdir("/kaggle/working") and not os.environ.get("BLOOM100M_BOX_TEST"):
    INPUT_ROOT = os.environ.get("BLOOM100M_INPUT", os.path.abspath("input"))     # local run: put shard/checkpoint folders here
    WORK = os.environ.get("BLOOM100M_WORK", os.path.abspath("bloom-work"))
BOX_TEST = os.environ.get("BLOOM100M_BOX_TEST") == "1"     # tiny CPU run on the box; False on Kaggle
if BOX_TEST:
    INPUT_ROOT, WORK = os.environ["BLOOM100M_BOX_INPUT"], os.environ["BLOOM100M_BOX_WORK"]
    CONFIG = os.environ["BLOOM100M_BOX_CONFIG"]
    SESSION = int(os.environ.get("BLOOM100M_BOX_SESSION", "1"))
    MAX_STEPS = int(os.environ.get("BLOOM100M_BOX_MAX_STEPS", "6"))
    TOTAL_TOKENS, MICRO_BATCH, GRAD_ACCUM, WARMUP_STEPS, EVAL_EVERY_STEPS = 10 * 8 * 32, 2, 2, 2, 4
    EXPECT = None
assert MODEL_SIZE in ("0.3", "0.4"), "MODEL_SIZE must be 0.3 or 0.4"
if CONFIG_PATH:
    CONFIG = CONFIG_PATH
RUN, EXPORT = os.path.join(WORK, "run"), os.path.join(WORK, "export")
print(dict(SESSION=SESSION, MODEL_SIZE=MODEL_SIZE, ALLOW_DATA_SWITCH=ALLOW_DATA_SWITCH, TELEMETRY=TELEMETRY,
           TRAIN_HOURS=TRAIN_HOURS, HARD_STOP_HOURS=HARD_STOP_HOURS, TOTAL_TOKENS=TOTAL_TOKENS,
           tokens_per_step=MICRO_BATCH * GRAD_ACCUM * NPROC * 1024, BOX_TEST=BOX_TEST))
'''),
        code('''
#@title GPU check
import subprocess, torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "GB")
if not BOX_TEST:
    assert torch.cuda.device_count() >= 2, "Set Accelerator to GPU T4 x2"
'''),
        code(GET_CODE),
        code(RUN_HELPER),
        code('''
#@title Find the shards and (for session 2+) the previous checkpoint
import glob, hashlib, json, os, shutil
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def find(pattern):
    return sorted(set(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True)))
mans = [m for m in find("manifest.json") if os.path.isfile(os.path.join(os.path.dirname(m), "tokenizer.json"))
        and "sources" in json.load(open(m))]
if SHARD_DATASET:
    mans = [m for m in mans if SHARD_DATASET in os.path.relpath(m, INPUT_ROOT).split(os.sep)]
assert mans, ("No shard dataset found under " + INPUT_ROOT + (f" named {SHARD_DATASET}" if SHARD_DATASET else "")
              + ". Attach the shard dataset built by bloom-100m-shard-builder (Add Input), or set SHARD_DATASET to its folder name.")
if len(mans) > 1:
    print("several shard datasets found; using the first. Set SHARD_DATASET to pick one:", [os.path.dirname(m) for m in mans])
SHARDS = os.path.dirname(mans[0]); TOK = os.path.join(SHARDS, "tokenizer.json")
CONFIG = CONFIG or model_config(MODEL_SIZE)
assert os.path.isfile(CONFIG), f"config not found: {CONFIG}"
print("config:", CONFIG)
tok_sha, man_sha = sha(TOK), sha(os.path.join(SHARDS, "manifest.json"))
print("shards:", SHARDS, "| tokenizer", tok_sha[:12], "| manifest", man_sha[:12])
if EXPECT:
    same = all(h.startswith(EXPECT[name][0]) and h.endswith(EXPECT[name][1])
               for name, h in (("tokenizer", tok_sha), ("manifest", man_sha)))
    if not same:
        msg = "attached shards differ from the original v1 shards (fine for rebuilt or s5 shards)"
        assert not REQUIRE_EXPECTED_HASHES, msg
        print("note:", msg)
from bloom100m.shards import verify_files
t = time.time(); verify_files(SHARDS); print(f"all shard hashes OK ({time.time() - t:.0f}s)")

prev = []
for p in find("latest.json"):
    if os.path.basename(os.path.dirname(p)) == "checkpoints":
        prev.append((json.load(open(p))["step"], os.path.dirname(p)))
prev.sort()
RESUME = prev[-1][1] if prev else None
prev_sessions = sorted(glob.glob(os.path.join(os.path.dirname(RESUME), "session-*.json"))) if RESUME else []
prev_sessions += sorted(glob.glob(os.path.join(os.path.dirname(RESUME), "history", "session-*.json"))) if RESUME else []
PREV_BEST = None
if SESSION == 1:
    assert RESUME is None, f"SESSION = 1 but a checkpoint is attached ({RESUME}); set SESSION or remove that input"
    print("session 1: starting from random init")
else:
    assert RESUME, f"SESSION = {SESSION} needs the previous version's output attached as an input (see top)"
    done = len({os.path.basename(p) for p in prev_sessions})
    assert done == SESSION - 1, f"attached output has {done} finished session(s); expected {SESSION - 1}"
    st = json.load(open(os.path.join(RESUME, json.load(open(os.path.join(RESUME, "latest.json")))["checkpoint"], "state.json")))
    prev_eval = os.path.join(os.path.dirname(os.path.dirname(RESUME)), "export", "eval.json")
    if os.path.isfile(prev_eval):          # same evaluator and windows as this session's final eval
        pe = json.load(open(prev_eval))
        PREV_BEST = {"bits_per_byte": pe["val"]["_all"]["bits_per_byte"], "step": pe["step"]}
    print(f"session {SESSION}: resuming from {RESUME} at step {st['step']:,} ({st['tokens_seen']:,} tokens)")
    os.makedirs(os.path.join(RUN, "history"), exist_ok=True)
    for p in prev_sessions + glob.glob(os.path.join(os.path.dirname(RESUME), "*.log")) \
            + glob.glob(os.path.join(os.path.dirname(RESUME), "history", "*.log")):   # keep the run history
        shutil.copy(p, os.path.join(RUN, "history", os.path.basename(p)))
'''),
        code('''
#@title Train (torchrun on both GPUs); stops itself before the time limit
import os, sys, time
os.makedirs(RUN, exist_ok=True)
LOG = os.path.join(RUN, f"train-session-{SESSION}.log")
def live_telemetry_token():
    """Make a GitHub token available as BLOOM_TELEMETRY_GITHUB_TOKEN, if there is one. Never prints it."""
    if os.environ.get("BLOOM_TELEMETRY_GITHUB_TOKEN", "").strip():
        return True
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        client = None
    for label in ("BLOOM_TELEMETRY_GITHUB_TOKEN", "bloom-trading-metrics"):
        try:
            value = client.get_secret(label) if client else None
        except Exception:
            value = None
        if value and value.strip():
            os.environ["BLOOM_TELEMETRY_GITHUB_TOKEN"] = value.strip()
            return True
    print("live telemetry: no GitHub token found; telemetry stays local")
    return False
def train_cmd(mb, accum, resume):
    c = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(NPROC), "--master_port", "29561",
         "-m", "bloom100m.train", "--config", CONFIG, "--tokenizer", TOK, "--data", SHARDS, "--out", RUN,
         "--total-tokens", str(TOTAL_TOKENS), "--micro-batch", str(mb), "--grad-accum", str(accum),
         "--peak-lr", str(PEAK_LR), "--warmup-steps", str(WARMUP_STEPS), "--seed", str(SEED),
         "--time-budget-s", str(TRAIN_HOURS * 3600), "--deadline-unix", str(T0 + HARD_STOP_HOURS * 3600),
         "--ckpt-every-s", str(CKPT_EVERY_S), "--ckpt-every-steps", "1000000", "--eval-every-steps", str(EVAL_EVERY_STEPS),
         "--eval-windows", "64", "--log-every", "50", "--keep-checkpoints", "2"]
    if resume:
        c += ["--resume", resume]
        if ALLOW_DATA_SWITCH:
            c += ["--allow-data-switch"]
    if TELEMETRY:
        c += ["--telemetry", "--telemetry-model", TELEMETRY_MODEL or ("Bloom-Text-0.4" if MODEL_SIZE == "0.4" else "Bloom-Text-0.3"),
              "--telemetry-lineage", TELEMETRY_LINEAGE, "--telemetry-session", f"kaggle-session-{SESSION}",
              "--telemetry-dataset-stage", "pretrain", "--telemetry-git-revision", REPO_SHA]
        if TELEMETRY_LIVE_GITHUB and live_telemetry_token():
            c += ["--telemetry-github-repo", TELEMETRY_GITHUB_REPO, "--telemetry-push-interval-s", "30"]
    if MAX_STEPS:
        c += ["--max-steps-this-session", str(MAX_STEPS), "--log-every", "1"]
    return c
own = os.path.join(RUN, "checkpoints", "latest.json")
TRAIN_RC = None
for mb, accum in ((MICRO_BATCH, GRAD_ACCUM), (MICRO_BATCH // 2, GRAD_ACCUM * 2)):   # same global batch either way
    resume = None if os.path.isfile(own) else RESUME      # after a crash, continue from this session's own checkpoint
    TRAIN_RC, out = run(train_cmd(mb, accum, resume), env={"OMP_NUM_THREADS": "2"})
    with open(LOG, "a") as f: f.write(out)
    if TRAIN_RC == 0 or "out of memory" not in out.lower():
        break
    print(f"OOM at micro-batch {mb}; retrying at {mb // 2} x accum {accum * 2} (same global batch)", flush=True)
print("train exit code", TRAIN_RC, f"| {(time.time() - T0) / 3600:.2f} h since notebook start")
'''),
        code('''
#@title Evals on the final checkpoint (1 GPU): val bits-per-byte per source, locked arithmetic, samples
import json, os, sys
os.makedirs(EXPORT, exist_ok=True)
EVAL_JSON = os.path.join(EXPORT, "eval.json")
ev_cmd = [sys.executable, "-u", "-m", "bloom100m.evaluate", "--checkpoint", os.path.join(RUN, "checkpoints"),
          "--config", CONFIG, "--tokenizer", TOK, "--data", SHARDS, "--out", EVAL_JSON, "--windows", "256"]
if BOX_TEST:
    ev_cmd += ["--windows", "4", "--max-items", "12", "--sample-tokens", "12"]
EVAL_RC, _ = run(ev_cmd, env={"CUDA_VISIBLE_DEVICES": "0"} if not BOX_TEST else {})
'''),
        code('''
#@title Export-ready files (not uploaded)
import json, os, sys
from bloom100m.train import find_latest, sha256_file
CKPT = find_latest(os.path.join(RUN, "checkpoints"))
EXPORT_RC, _ = run([sys.executable, "-u", "-m", "bloom100m.export", "--checkpoint", str(CKPT), "--config", CONFIG,
                    "--tokenizer", TOK, "--out", EXPORT] + (["--eval-json", EVAL_JSON] if EVAL_RC == 0 else []))
'''),
        code('''
#@title Final lines
import glob, json, os
from bloom100m.evaluate import lines as eval_lines
st = json.load(open(os.path.join(CKPT, "state.json")))
sess = json.load(open(sorted(glob.glob(os.path.join(RUN, "session-*.json")), key=os.path.getmtime)[-1]))
steps = sess["ended_step"] - sess["started_step"]
print(f"TRAIN session {SESSION}: steps {sess['started_step']:,} -> {sess['ended_step']:,} of {st['settings']['total_steps']:,} "
      f"| tokens seen {st['tokens_seen']:,} | {sess['tokens_per_second_this_session']:,.0f} tok/s "
      f"| {sess['seconds'] / 3600:.2f} h | stopped by {sess['stop_reason']} | fp16 skipped {sess['skipped_steps']} "
      f"| lr now {sess['lr_at_stop']:.2e} | exit code {TRAIN_RC}")
print(f"CHECKPOINT {CKPT} | weights sha256 {st['weights_sha256'][:16]} | resumable: model, AdamW, scaler, step, data cursors, RNG x{st['rng_ranks']}")
if EVAL_RC == 0:
    rep = json.load(open(EVAL_JSON))
    for l in eval_lines(rep):
        print(l)
    now = rep["val"]["_all"]["bits_per_byte"]
    if PREV_BEST:
        print(f"EVAL vs previous session ({PREV_BEST['bits_per_byte']:.4f} at step {PREV_BEST['step']:,}): "
              f"{'BETTER' if now < PREV_BEST['bits_per_byte'] else 'NOT BETTER'} ({now:.4f})")
else:
    print("EVAL FAILED (see the log above); the checkpoint is still saved")
print(f"EXPORT {'OK' if EXPORT_RC == 0 else 'FAILED'}: {EXPORT} -> " + ", ".join(sorted(os.listdir(EXPORT))))
if sess["ended_step"] >= st["settings"]["total_steps"]:
    print("NEXT: pretraining finished. Review the evals; upload export/ only as a new HF PR if it beats its parent.")
else:
    print(f"NEXT: session {SESSION + 1}: Add Input -> this notebook's output (this version) + bloom-100m-shards, "
          f"set SESSION = {SESSION + 1}, Save & Run All. About {(st['settings']['total_steps'] - st['step']) * st['settings']['global_seqs'] * st['settings']['context'] / max(1, sess['tokens_per_second_this_session']) / 3600:.1f} h of training left.")
print(f"PRETRAIN SESSION {SESSION} DONE: nothing was uploaded; outputs are in {WORK}/run and {WORK}/export")
'''),
    ],
}
(HERE / "bloom-100m-pretrain.ipynb").write_text(json.dumps(pretrain, indent=1))
(HERE / "bloom-100m-shard-builder.ipynb").write_text(json.dumps(shards, indent=1))
(HERE / "bloom-100m-speed-test.ipynb").write_text(json.dumps(speed, indent=1))
print("wrote notebooks pinned to", SHA)
