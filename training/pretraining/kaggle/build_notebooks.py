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

# ---- Universal Contributor Session Notebook (bloom-session.ipynb) ----
SESSION_MD_0 = """# Centauri Bloom — Universal Open-Source Training Session (Kaggle GPU T4 x2)

One universal Kaggle notebook for training **any Centauri Bloom Text model** (`0.4` 200M, `0.3` 100M, or a custom config/HF repo) and **any session** (auto-resuming the latest published Hugging Face checkpoint, resuming a specific session/step, or starting Session 1 from scratch).

**How it works (4 cells):**
1. **Cell 1 — Setup & Authorization (run first):** Configure your model, session mode, duration, shard dataset (including **exact cursor-resume** vs **`--allow-data-switch`**), tokens (`HF_TOKEN` and optional `BLOOM_TELEMETRY_GITHUB_TOKEN`), live telemetry, and explicit run authorization — before anything is downloaded or executed. Works both **interactively** (widget form with masked token inputs) and in **background Commit mode** (`Save Version -> Save & Run All`, using Kaggle Secrets + Cell 1 defaults without ever hanging).
2. **Cell 2 — Prepare & Verify:** Checks authorization and GPU, verifies the attached shard dataset, clones the pinned training code to `/tmp`, and either pulls + SHA-256 verifies the target Hugging Face checkpoint or initializes Session 1 from scratch.
3. **Cell 3 — Train & Verify:** Runs bounded DDP fp16 training, sends live telemetry pings to [westonrosch.com/projects/centauri-bloom/training/](https://westonrosch.com/projects/centauri-bloom/training/) when enabled, and verifies the saved resumable checkpoint.
4. **Cell 4 — Publish as Hugging Face PR:** Opens a pull request (`create_pr=True`) on Hugging Face with the verified checkpoint, manifest, recipe, and log. Never writes directly to `main`. If upload fails, rerun **Cell 4 only** (training is never rerun).

**Kaggle settings:** Accelerator **GPU T4 x2** · Internet **On** · Persistence **Off** · Input: attach a Bloom shard dataset (e.g. `westonrosch/bloom-100m-shards-s5` or your own shard dataset built by `bloom-100m-shard-builder.ipynb`) · Secrets: `HF_TOKEN` (write token for the target HF repo) and optionally `BLOOM_TELEMETRY_GITHUB_TOKEN` (GitHub PAT with `Contents: write` on `InterstellarNerd8760/centauri-bloom` for live monitor pings).
"""

SESSION_CELL_1 = f'''# Cell 1 — Setup, Tokens, Dataset/Resume Policy & Explicit Authorization.
# ALL configuration happens here BEFORE any checkpoint download, repo clone, or shard verification.
import os

# ---- 1. Model & Session Target ----
MODEL_PRESET = "0.4"           # "0.4" (197.7M Text 0.4), "0.3" (98.4M Text 0.3), or "custom"
START_MODE = "resume_hf_latest"  # "resume_hf_latest" | "resume_hf_specific" | "from_scratch"

HF_REPO = ""                   # blank = preset default ("Centauri-Bloom/Bloom-Text-0.4" for 0.4, "Centauri-Bloom/Bloom-Text-0.3" for 0.3)
CONFIG_PATH = ""               # blank = preset default ("configs/bloom-0.4-200m.json" for 0.4, "bloom-100m/configs/bloom-0.3-100m.json" for 0.3)
PARENT_SESSION = None          # None = auto-discover newest training/session-*/checkpoints/step-* on HF main (or set e.g. 5)
PARENT_STEP = None             # None = newest step in that session (or set e.g. 22888)
REPO_REF = "{REF}"
REPO_SHA = "{SHA}"

# ---- 2. Training Budget & Hyperparameters (blank/0 = preset or checkpoint defaults) ----
TARGET_STEP = 30_518           # stop at this global step (e.g. 30,518 = 2.0B exposures on 0.4); 0 = time-budget only
TRAIN_HOURS = 10.2             # training budget from loop start (hours)
HARD_STOP_HOURS = 10.6         # hard wall-clock stop before Kaggle's 12h cap (leaves time for verify + HF PR)
TOTAL_TOKENS = 0               # 0 = preset default (4B for 0.4, 3B for 0.3)
MICRO_BATCH = 0                # 0 = preset default (2 for 0.4, 4 for 0.3)
GRAD_ACCUM = 0                 # 0 = preset default (16 for 0.4, 8 for 0.3)
NPROC = 2                      # 2 for Kaggle T4 x2
PEAK_LR = 0.0006
WARMUP_STEPS = 300
SEED = 1003
CKPT_EVERY_STEPS, CKPT_EVERY_S = 400, 1800
EVAL_EVERY_STEPS, EVAL_WINDOWS, LOG_EVERY = 400, 8, 1

# ---- 3. Shard Dataset & Cursor-Resume vs --allow-data-switch Policy ----
# Exact cursor-resume: when the attached shard dataset's manifest.json SHA-256 matches the parent checkpoint,
#   training resumes from the exact saved data cursors without passing --allow-data-switch.
# Data switch (--allow-data-switch): when using a DIFFERENT shard manifest (e.g. switching from s5 to s6 shards),
#   --allow-data-switch resets data cursors to 0 while preserving model weights, optimizer state, step counter, and RNG.
SHARD_DATASET = ""             # optional folder name under /kaggle/input; blank = auto-detect the one attached Bloom shard dataset
DATA_SWITCH_MODE = "auto"      # "auto" (exact cursor-resume if manifest matches, --allow-data-switch if different)
                               # "require-exact" (fail fast if manifest differs from parent checkpoint)
                               # "allow-switch" (explicitly permit --allow-data-switch on a new manifest)
WORK_NAME = ""                 # blank = bloom-<preset>-s<session>

# ---- 4. Live Telemetry & Hugging Face PR Upload ----
TELEMETRY = True
TELEMETRY_SITE_URL = "https://westonrosch.com/projects/centauri-bloom/training/"
TELEMETRY_MODEL = ""           # blank = preset default ("bloom-text-0.4" or "bloom-text-0.3")
TELEMETRY_LINEAGE = ""         # blank = preset default
TELEMETRY_GITHUB_REPO = "InterstellarNerd8760/centauri-bloom"

PUBLISH_AS_HF_PR = True        # open a Hugging Face PR (create_pr=True) when finished; never writes directly to main
ALLOW_PUBLISH_ON_MOVED_MAIN = False  # refuse to open a PR if HF main moved while training

# ---- 5. Explicit Run Authorization ----
# In interactive mode, tick the "Authorize training run" checkbox in the form below.
# In non-interactive Kaggle "Save Version -> Save & Run All (Commit)" mode, set AUTHORIZE_RUN = True here
# (or set environment variable BLOOM_AUTHORIZE_RUN=1) before committing so the run never hangs.
AUTHORIZE_RUN = os.environ.get("BLOOM_AUTHORIZE_RUN", "").strip().lower() in ("1", "true", "yes")

MODEL_PRESETS = {{
    "0.4": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.4",
        "config_path": "configs/bloom-0.4-200m.json",
        "expected_parameters": 197_655_552,
        "total_tokens": 4_000_000_000,
        "micro_batch": 2,
        "grad_accum": 16,
        "telemetry_model": "bloom-text-0.4",
        "telemetry_lineage": "bloom04-text-from-scratch",
    }},
    "0.3": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.3",
        "config_path": "bloom-100m/configs/bloom-0.3-100m.json",
        "expected_parameters": 98_425_344,
        "total_tokens": 3_000_000_000,
        "micro_batch": 4,
        "grad_accum": 8,
        "telemetry_model": "bloom-text-0.3",
        "telemetry_lineage": "bloom03-text-from-scratch",
    }},
    "custom": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.4",
        "config_path": "configs/bloom-0.4-200m.json",
        "expected_parameters": None,
        "total_tokens": 4_000_000_000,
        "micro_batch": 2,
        "grad_accum": 16,
        "telemetry_model": "bloom-custom",
        "telemetry_lineage": "bloom-custom-from-scratch",
    }},
}}

# Secrets entered via interactive masked Password fields live ONLY in memory here (never printed or written to disk).
_RUNTIME_SECRETS = {{}}
_SESSION_WIDGETS = None


def get_secret(name, fallback_labels=()):
    """Resolve a secret from interactive masked input -> environment -> Kaggle Secrets, without ever printing it."""
    val = str(_RUNTIME_SECRETS.get(name) or "").strip()
    if val:
        return val
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        return ""
    for label in (name, *fallback_labels):
        try:
            got = client.get_secret(label)
        except Exception:
            got = None
        if got and str(got).strip():
            return str(got).strip()
    return ""


def _parse_optional_int(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "none":
        return None
    return int(s)


def get_session_config():
    """Return the resolved configuration from interactive widgets (if rendered) or Cell 1 defaults."""
    w = _SESSION_WIDGETS
    preset_key = (w["model_preset"].value if w else MODEL_PRESET).strip().lower()
    if preset_key not in MODEL_PRESETS:
        raise ValueError(f"Unknown MODEL_PRESET={{preset_key!r}}; expected one of {{sorted(MODEL_PRESETS)}}")
    preset = MODEL_PRESETS[preset_key]

    start_mode = (w["start_mode"].value if w else START_MODE).strip()
    hf_repo = ((w["hf_repo"].value if w else HF_REPO) or "").strip() or preset["hf_repo"]
    config_path = ((w["config_path"].value if w else CONFIG_PATH) or "").strip() or preset["config_path"]
    parent_session = _parse_optional_int(w["parent_session"].value) if w else PARENT_SESSION
    parent_step = _parse_optional_int(w["parent_step"].value) if w else PARENT_STEP
    target_step = int(w["target_step"].value) if w else int(TARGET_STEP)
    train_hours = float(w["train_hours"].value) if w else float(TRAIN_HOURS)
    hard_stop_hours = float(w["hard_stop_hours"].value) if w else float(HARD_STOP_HOURS)
    shard_dataset = ((w["shard_dataset"].value if w else SHARD_DATASET) or "").strip()
    data_switch_mode = (w["data_switch_mode"].value if w else DATA_SWITCH_MODE).strip()
    telemetry = bool(w["telemetry"].value) if w else bool(TELEMETRY)
    publish_pr = bool(w["publish_pr"].value) if w else bool(PUBLISH_AS_HF_PR)
    allow_moved = bool(w["allow_moved"].value) if w else bool(ALLOW_PUBLISH_ON_MOVED_MAIN)
    authorize = bool(w["authorize"].value) if w else bool(AUTHORIZE_RUN)

    if w:
        if w["hf_token"].value.strip():
            _RUNTIME_SECRETS["HF_TOKEN"] = w["hf_token"].value.strip()
        if w["telemetry_token"].value.strip():
            _RUNTIME_SECRETS["BLOOM_TELEMETRY_GITHUB_TOKEN"] = w["telemetry_token"].value.strip()

    return {{
        "MODEL_PRESET": preset_key,
        "START_MODE": start_mode,
        "HF_REPO": hf_repo,
        "CONFIG_PATH": config_path,
        "EXPECTED_PARAMETERS": preset["expected_parameters"],
        "PARENT_SESSION": parent_session,
        "PARENT_STEP": parent_step,
        "REPO_REF": REPO_REF,
        "REPO_SHA": REPO_SHA,
        "TARGET_STEP": target_step,
        "TRAIN_HOURS": train_hours,
        "HARD_STOP_HOURS": hard_stop_hours,
        "TOTAL_TOKENS": int(TOTAL_TOKENS) or preset["total_tokens"],
        "MICRO_BATCH": int(MICRO_BATCH) or preset["micro_batch"],
        "GRAD_ACCUM": int(GRAD_ACCUM) or preset["grad_accum"],
        "NPROC": int(NPROC),
        "PEAK_LR": float(PEAK_LR),
        "WARMUP_STEPS": int(WARMUP_STEPS),
        "SEED": int(SEED),
        "CKPT_EVERY_STEPS": int(CKPT_EVERY_STEPS),
        "CKPT_EVERY_S": int(CKPT_EVERY_S),
        "EVAL_EVERY_STEPS": int(EVAL_EVERY_STEPS),
        "EVAL_WINDOWS": int(EVAL_WINDOWS),
        "LOG_EVERY": int(LOG_EVERY),
        "SHARD_DATASET": shard_dataset,
        "DATA_SWITCH_MODE": data_switch_mode,
        "WORK_NAME": WORK_NAME.strip(),
        "TELEMETRY": telemetry,
        "TELEMETRY_SITE_URL": TELEMETRY_SITE_URL,
        "TELEMETRY_MODEL": TELEMETRY_MODEL.strip() or preset["telemetry_model"],
        "TELEMETRY_LINEAGE": TELEMETRY_LINEAGE.strip() or preset["telemetry_lineage"],
        "TELEMETRY_GITHUB_REPO": TELEMETRY_GITHUB_REPO.strip(),
        "PUBLISH_AS_HF_PR": publish_pr,
        "ALLOW_PUBLISH_ON_MOVED_MAIN": allow_moved,
        "AUTHORIZE_RUN": authorize,
    }}


def print_authorization_summary(cfg=None):
    cfg = cfg or get_session_config()
    hf_ok = bool(get_secret("HF_TOKEN"))
    tel_ok = bool(get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-trading-metrics",)))
    ckpt_desc = (
        "from scratch (Session 1 random init)"
        if cfg["START_MODE"] == "from_scratch"
        else f"auto-latest on {{cfg['HF_REPO']}} main"
        if cfg["START_MODE"] == "resume_hf_latest" and cfg["PARENT_SESSION"] is None and cfg["PARENT_STEP"] is None
        else f"{{cfg['HF_REPO']}} session={{cfg['PARENT_SESSION']}} step={{cfg['PARENT_STEP']}}"
    )
    print("=== BLOOM SESSION CONFIGURATION & AUTHORIZATION SUMMARY ===", flush=True)
    print(f"  Model preset      : {{cfg['MODEL_PRESET']}} ({{cfg['CONFIG_PATH']}})", flush=True)
    print(f"  Start mode        : {{cfg['START_MODE']}} -> {{ckpt_desc}}", flush=True)
    print(f"  Duration / target : {{cfg['TRAIN_HOURS']}}h train / {{cfg['HARD_STOP_HOURS']}}h hard stop | target_step={{cfg['TARGET_STEP'] or 'time-budget'}}", flush=True)
    print(f"  Shard dataset     : {{cfg['SHARD_DATASET'] or 'auto-detect single dataset under /kaggle/input'}}", flush=True)
    print(f"  Data-switch mode  : {{cfg['DATA_SWITCH_MODE']}} (matching manifest = exact cursor-resume; new manifest = --allow-data-switch resets data cursors)", flush=True)
    print(f"  Live telemetry    : {{'ON' if cfg['TELEMETRY'] else 'OFF'}} -> {{cfg['TELEMETRY_SITE_URL']}} (GitHub token: {{'configured' if tel_ok else 'not set (local only)'}})", flush=True)
    print(f"  HF PR upload      : {{'ON' if cfg['PUBLISH_AS_HF_PR'] else 'OFF'}} -> {{cfg['HF_REPO']}} (HF_TOKEN: {{'configured' if hf_ok else 'not set'}})", flush=True)
    print(f"  Authorization     : {{'AUTHORIZED' if cfg['AUTHORIZE_RUN'] else 'NOT AUTHORIZED — tick Authorize in the form or set AUTHORIZE_RUN = True'}}", flush=True)
    print("===========================================================", flush=True)


# Render interactive configuration widgets when running interactively (skipped in headless Kaggle Commit mode so it never hangs).
_is_batch_commit = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip().lower() == "batch"
if not _is_batch_commit:
    try:
        import ipywidgets as widgets
        from IPython.display import display
        _layout = widgets.Layout(width="520px")
        _style = {{"description_width": "185px"}}
        _hf_present = bool(get_secret("HF_TOKEN"))
        _tel_present = bool(get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-trading-metrics",)))
        _SESSION_WIDGETS = {{
            "model_preset": widgets.Dropdown(options=[("Bloom Text 0.4 (200M)", "0.4"), ("Bloom Text 0.3 (100M)", "0.3"), ("Custom", "custom")], value=MODEL_PRESET, description="Model preset:", style=_style, layout=_layout),
            "start_mode": widgets.Dropdown(options=[("Auto-resume latest HF checkpoint", "resume_hf_latest"), ("Resume specific HF session/step", "resume_hf_specific"), ("Start Session 1 from scratch", "from_scratch")], value=START_MODE, description="Session mode:", style=_style, layout=_layout),
            "hf_repo": widgets.Text(value=HF_REPO, placeholder="Leave blank for preset HF repo", description="HF repo:", style=_style, layout=_layout),
            "config_path": widgets.Text(value=CONFIG_PATH, placeholder="Leave blank for preset config", description="Config path:", style=_style, layout=_layout),
            "parent_session": widgets.Text(value="" if PARENT_SESSION is None else str(PARENT_SESSION), placeholder="Blank = auto-latest", description="Parent session:", style=_style, layout=_layout),
            "parent_step": widgets.Text(value="" if PARENT_STEP is None else str(PARENT_STEP), placeholder="Blank = newest step", description="Parent step:", style=_style, layout=_layout),
            "target_step": widgets.IntText(value=int(TARGET_STEP), description="Target step (0=time):", style=_style, layout=_layout),
            "train_hours": widgets.FloatText(value=float(TRAIN_HOURS), description="Train budget (hours):", style=_style, layout=_layout),
            "hard_stop_hours": widgets.FloatText(value=float(HARD_STOP_HOURS), description="Hard stop (hours):", style=_style, layout=_layout),
            "shard_dataset": widgets.Text(value=SHARD_DATASET, placeholder="Blank = auto-detect attached shard dataset", description="Shard dataset:", style=_style, layout=_layout),
            "data_switch_mode": widgets.Dropdown(options=[("auto (exact resume if same manifest, --allow-data-switch if new)", "auto"), ("require-exact (fail if manifest differs)", "require-exact"), ("allow-switch (permit --allow-data-switch)", "allow-switch")], value=DATA_SWITCH_MODE, description="Data-switch policy:", style=_style, layout=_layout),
            "hf_token": widgets.Password(value="", placeholder="Loaded from Kaggle Secrets / env (enter to override)" if _hf_present else "Optional if set in Kaggle Secrets HF_TOKEN", description="HF_TOKEN:", style=_style, layout=_layout),
            "telemetry_token": widgets.Password(value="", placeholder="Loaded from Kaggle Secrets / env (enter to override)" if _tel_present else "Optional: GitHub PAT for live site telemetry", description="Telemetry GitHub PAT:", style=_style, layout=_layout),
            "telemetry": widgets.Checkbox(value=bool(TELEMETRY), description="Enable live telemetry pings (westonrosch.com/projects/centauri-bloom/training/)", indent=False),
            "publish_pr": widgets.Checkbox(value=bool(PUBLISH_AS_HF_PR), description="Open Hugging Face PR when finished (never writes directly to main)", indent=False),
            "allow_moved": widgets.Checkbox(value=bool(ALLOW_PUBLISH_ON_MOVED_MAIN), description="Allow opening HF PR even if main moved mid-run", indent=False),
            "authorize": widgets.Checkbox(value=bool(AUTHORIZE_RUN), description="AUTHORIZE RUN: I have reviewed model, duration, shard policy, and upload settings", indent=False),
        }}
        _status_out = widgets.Output()
        _apply_btn = widgets.Button(description="Apply & Preview Authorization Summary", button_style="primary")
        def _on_apply(_):
            with _status_out:
                _status_out.clear_output()
                print_authorization_summary()
        _apply_btn.on_click(_on_apply)
        display(widgets.VBox([
            widgets.HTML("<h3>Centauri Bloom — Pre-Run Configuration &amp; Authorization</h3>"
                         "<p>Configure model, session, duration, shards (<b>exact cursor-resume</b> vs <b><code>--allow-data-switch</code></b>), "
                         "and tokens below, then tick <b>AUTHORIZE RUN</b> before running Cell 2.</p>"),
            *_SESSION_WIDGETS.values(),
            _apply_btn,
            _status_out,
        ]))
    except Exception:
        _SESSION_WIDGETS = None

print_authorization_summary()
'''

SESSION_CELL_2 = '''# Cell 2 — Verify Authorization, Pull Latest HF Checkpoint (or Init Session 1), and Verify Shards.
import hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import torch

T0 = time.time()
CFG = get_session_config()
print_authorization_summary(CFG)

if not CFG["AUTHORIZE_RUN"]:
    raise RuntimeError(
        "Run is NOT authorized. In Cell 1, tick the 'AUTHORIZE RUN' checkbox (interactive mode) "
        "or set AUTHORIZE_RUN = True / BLOOM_AUTHORIZE_RUN=1 (Kaggle Save & Run All Commit mode), "
        "then rerun from Cell 2."
    )

HF_REPO = CFG["HF_REPO"]
START_MODE = CFG["START_MODE"]
REPO_SHA = CFG["REPO_SHA"]
TARGET_STEP = CFG["TARGET_STEP"]
TOTAL_TOKENS = CFG["TOTAL_TOKENS"]
MICRO_BATCH = CFG["MICRO_BATCH"]
GRAD_ACCUM = CFG["GRAD_ACCUM"]
NPROC = CFG["NPROC"]
PEAK_LR = CFG["PEAK_LR"]
WARMUP_STEPS = CFG["WARMUP_STEPS"]
SEED = CFG["SEED"]
SHARD_DATASET = CFG["SHARD_DATASET"]
DATA_SWITCH_MODE = CFG["DATA_SWITCH_MODE"]
INPUT = Path("/kaggle/input")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def http_download(url, dst, expected_sha=None):
    dst = Path(dst)
    if dst.is_file() and (expected_sha is None or sha256_file(dst) == expected_sha):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "bloom-session-kaggle/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        next_report = time.time() + 30
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
            if time.time() >= next_report:
                pct = f" ({100 * got / total:.0f}%)" if total else ""
                print(f"  {dst.name}: {got / 2**20:.0f} MiB{pct}", flush=True)
                next_report = time.time() + 30
    actual = sha256_file(tmp)
    if expected_sha is not None and actual != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {dst.name}: expected {expected_sha}, got {actual}")
    os.replace(tmp, dst)
    print(f"Downloaded {dst.name} ({dst.stat().st_size:,} bytes, sha256 {actual[:12]}...)", flush=True)
    return dst


assert torch.cuda.is_available() and torch.cuda.device_count() >= NPROC, (
    f"Expected at least {NPROC} CUDA GPU(s) (set Kaggle Accelerator to GPU T4 x2); found {torch.cuda.device_count()}"
)
print("GPU:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)

# ---- Discover and validate the attached Bloom shard dataset ----
assert INPUT.is_dir(), "Expected /kaggle/input on Kaggle"
entry_names = sorted(p.name for p in INPUT.iterdir())
print("attached inputs under /kaggle/input:", entry_names, flush=True)
manifest_paths = sorted(INPUT.rglob("manifest.json"))
candidates, rejected = [], []
for m in manifest_paths:
    d = m.parent
    rel = d.relative_to(INPUT).as_posix()
    if SHARD_DATASET and SHARD_DATASET not in rel:
        rejected.append((rel, f"does not match SHARD_DATASET={SHARD_DATASET!r}"))
        continue
    if not (d / "tokenizer.json").is_file():
        rejected.append((rel, "missing tokenizer.json next to manifest.json"))
        continue
    try:
        meta_json = json.loads(m.read_text())
    except Exception as exc:
        rejected.append((rel, f"manifest.json is not valid JSON: {exc}"))
        continue
    if not isinstance(meta_json.get("sources"), dict) or "train_tokens_total" not in meta_json:
        rejected.append((rel, "manifest.json is not a Bloom shard manifest"))
        continue
    candidates.append(d)
print(f"shard manifests found: {len(manifest_paths)}; valid Bloom shard datasets: {len(candidates)}", flush=True)
for rel, why in rejected[:10]:
    print(f"  skipped {rel}: {why}", flush=True)
if not candidates:
    raise RuntimeError(
        "No Bloom shard dataset is attached under /kaggle/input. "
        f"Top-level inputs: {entry_names}. "
        "Open Kaggle's Input panel -> + Add Input -> Datasets -> attach westonrosch/bloom-100m-shards-s5 "
        "(or your own Bloom shard dataset), then rerun Cell 2."
    )
if len(candidates) != 1:
    print("Found multiple shard datasets:", [str(d) for d in candidates], flush=True)
    raise RuntimeError("Attach exactly one Bloom shard dataset, or set SHARD_DATASET in Cell 1 to its folder name.")
shards = candidates[0]
manifest = shards / "manifest.json"
tok = shards / "tokenizer.json"
tok_sha = sha256_file(tok)
man_sha = sha256_file(manifest)
man = json.loads(manifest.read_text())
assert man.get("tokenizer_sha256") == tok_sha, "manifest tokenizer_sha256 does not match tokenizer.json"
print(f"shards: {shards} | tokenizer {tok_sha[:12]} | manifest {man_sha[:12]} | train tokens {man['train_tokens_total']:,}", flush=True)

# ---- Fetch pinned training code into /tmp (never part of Kaggle output) ----
repo = Path(tempfile.mkdtemp(prefix="bloom-code-"))
subprocess.run(["git", "init", "-q", str(repo)], check=True)
subprocess.run(["git", "-C", str(repo), "fetch", "--depth=1", "--quiet",
                "https://github.com/InterstellarNerd8760/centauri-bloom.git", REPO_SHA], check=True, timeout=180)
subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == REPO_SHA
code = repo / "bloom-100m"
sys.path.insert(0, str(code))
from bloom100m.model import load_config, param_count, browser_problems
from bloom100m.shards import verify_files
from bloom100m.train import find_latest
print("code:", code, "| commit", REPO_SHA, flush=True)

# ---- Resolve parent checkpoint (HF resume vs from_scratch) ----
resume_dir = None
PARENT_REVISION = None
parent_session_no = 0
parent_step = 0
PARENT_STATE_SHA = None
state = None
ckpt_prefix = None
ALLOW_DATA_SWITCH = False

if START_MODE == "from_scratch":
    session_no = 1
    config_src = repo / CFG["CONFIG_PATH"]
    assert config_src.is_file(), f"Config not found in repo: {CFG['CONFIG_PATH']}"
    EXPECTED_CONFIG_SHA = sha256_file(config_src)
    EXPECTED_TOKENIZER_SHA = tok_sha
    cfg = load_config(config_src)
    EXPECTED_PARAMETERS = CFG["EXPECTED_PARAMETERS"] or param_count(cfg)
    assert param_count(cfg) == EXPECTED_PARAMETERS and not browser_problems(cfg), "config/architecture check failed"
    tokens_per_step = MICRO_BATCH * GRAD_ACCUM * NPROC * int(cfg.context)
    total_steps = math.ceil(TOTAL_TOKENS / tokens_per_step)
    expected_settings = {
        "config_sha256": EXPECTED_CONFIG_SHA,
        "tokenizer_sha256": EXPECTED_TOKENIZER_SHA,
        "manifest_sha256": man_sha,
        "seed": SEED,
        "global_seqs": MICRO_BATCH * GRAD_ACCUM * NPROC,
        "context": int(cfg.context),
        "peak_lr": PEAK_LR,
        "warmup_steps": WARMUP_STEPS,
        "decay_frac": 0.15,
        "final_frac": 0.1,
        "weight_decay": 0.1,
        "total_steps": total_steps,
    }
    mix = str((man.get("plan") or {}).get("mix") or "custom")
    data_stage = f"session-1 {mix} (Kaggle)"
else:
    from huggingface_hub import HfApi
    hf_public = HfApi()
    PARENT_REVISION = hf_public.model_info(HF_REPO).sha
    repo_files = hf_public.list_repo_files(HF_REPO, revision=PARENT_REVISION)
    found = []
    for repo_path in repo_files:
        m = re.fullmatch(r"training/session-(\d+)/checkpoints/step-(\d+)/state\.json", repo_path)
        if m:
            found.append((int(m.group(1)), int(m.group(2)), repo_path))
    if CFG["PARENT_SESSION"] is not None:
        found = [x for x in found if x[0] == CFG["PARENT_SESSION"]]
    if CFG["PARENT_STEP"] is not None:
        found = [x for x in found if x[1] == CFG["PARENT_STEP"]]
    if not found:
        raise RuntimeError(
            f"No resumable training/session-*/checkpoints/step-*/state.json found in {HF_REPO}@{PARENT_REVISION[:12]}"
            + (f" for session/step filters {CFG['PARENT_SESSION']}/{CFG['PARENT_STEP']}" if CFG["PARENT_SESSION"] or CFG["PARENT_STEP"] else "")
        )
    parent_session_no, parent_step, state_path = max(found)
    ckpt_prefix = state_path.rsplit("/", 1)[0]
    ckpt_name = f"step-{parent_step:07d}"
    session_no = parent_session_no + 1
    print(f"Latest HF checkpoint: {HF_REPO}@{PARENT_REVISION[:12]} | Session {parent_session_no} step {parent_step:,}", flush=True)

    parent_root = Path(tempfile.mkdtemp(prefix="bloom-parent-"))
    assert shutil.disk_usage(parent_root).free > 6 * 2**30, "At least 6 GiB free disk is required under /tmp"
    resume_dir = parent_root / "checkpoints"
    ckpt = resume_dir / ckpt_name
    ckpt.mkdir(parents=True)

    HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/{PARENT_REVISION}"
    http_download(f"{HF_BASE}/{state_path}", ckpt / "state.json")
    PARENT_STATE_SHA = sha256_file(ckpt / "state.json")
    state = json.loads((ckpt / "state.json").read_text())
    assert int(state["step"]) == parent_step, f"state step {state.get('step')} != {parent_step}"
    settings = state["settings"]
    EXPECTED_PARAMETERS = CFG["EXPECTED_PARAMETERS"] or int(state["params"])
    assert int(state["params"]) == EXPECTED_PARAMETERS, f"HF checkpoint params {state.get('params')} != {EXPECTED_PARAMETERS}"
    assert int(state["world"]) == NPROC, f"expected {NPROC}-GPU checkpoint, got world={state.get('world')}"
    EXPECTED_CONFIG_SHA = settings["config_sha256"]
    EXPECTED_TOKENIZER_SHA = settings["tokenizer_sha256"]
    PARENT_MANIFEST_SHA = settings["manifest_sha256"]
    tokens_per_step = MICRO_BATCH * GRAD_ACCUM * NPROC * int(settings["context"])
    assert int(state["tokens_seen"]) == parent_step * tokens_per_step, "unexpected HF token counter"
    total_steps = int(settings["total_steps"])
    expected_settings = {
        "config_sha256": EXPECTED_CONFIG_SHA,
        "tokenizer_sha256": EXPECTED_TOKENIZER_SHA,
        "manifest_sha256": PARENT_MANIFEST_SHA,
        "seed": SEED,
        "global_seqs": MICRO_BATCH * GRAD_ACCUM * NPROC,
        "context": int(settings["context"]),
        "peak_lr": PEAK_LR,
        "warmup_steps": WARMUP_STEPS,
        "decay_frac": settings["decay_frac"],
        "final_frac": settings["final_frac"],
        "weight_decay": settings["weight_decay"],
        "total_steps": total_steps,
    }
    for key, expected in expected_settings.items():
        assert settings.get(key) == expected, f"HF checkpoint setting mismatch for {key}: {settings.get(key)!r} != {expected!r}"
    config_src = parent_root / "config.json"
    tok_parent = parent_root / "tokenizer.json"
    http_download(f"{HF_BASE}/config.json", config_src, expected_sha=EXPECTED_CONFIG_SHA)
    http_download(f"{HF_BASE}/tokenizer.json", tok_parent, expected_sha=EXPECTED_TOKENIZER_SHA)
    for filename, state_key in (("model.safetensors", "weights_sha256"),
                                ("optimizer.pt", "optimizer_sha256"),
                                ("rng.pt", "rng_sha256")):
        expected = state[state_key]
        assert isinstance(expected, str) and len(expected) == 64, state_key
        http_download(f"{HF_BASE}/{ckpt_prefix}/{filename}", ckpt / filename, expected_sha=expected)
    (resume_dir / "latest.json").write_text(json.dumps({"checkpoint": ckpt_name, "step": state["step"]}))
    assert tok_sha == EXPECTED_TOKENIZER_SHA, (
        f"Attached shards use tokenizer {tok_sha[:12]}..., but resuming {HF_REPO} Session {parent_session_no} "
        f"requires {EXPECTED_TOKENIZER_SHA[:12]}..."
    )
    same_data = man_sha == PARENT_MANIFEST_SHA
    if not same_data and DATA_SWITCH_MODE == "require-exact":
        raise RuntimeError(
            f"DATA_SWITCH_MODE='require-exact' rejected attached manifest {man_sha[:12]}... "
            f"(parent checkpoint used {PARENT_MANIFEST_SHA[:12]}...). Attach the exact parent shard dataset "
            "or set DATA_SWITCH_MODE='auto' / 'allow-switch' in Cell 1."
        )
    ALLOW_DATA_SWITCH = not same_data
    mix = str((man.get("plan") or {}).get("mix") or ("same" if same_data else "new"))
    data_stage = f"session-{parent_session_no} manifest (Kaggle)" if same_data else f"Bloom shards {mix} (Kaggle)"
    print(
        "data policy: EXACT CURSOR-RESUME (manifest matches parent; --allow-data-switch NOT passed)"
        if same_data else
        "data policy: DATA SWITCH (--allow-data-switch will reset data cursors to 0 while preserving weights, optimizer, step and RNG)",
        flush=True,
    )

# ---- Verify every shard file hash & prepare workspace ----
t = time.time()
assert verify_files(shards, man), "Shard hash verification failed"
print(f"all shard hashes OK ({time.time() - t:.0f}s)", flush=True)

WORK = Path("/kaggle/working") / (CFG["WORK_NAME"] or f"bloom-{CFG['MODEL_PRESET']}-s{session_no}")
if WORK.exists():
    raise RuntimeError(f"{WORK} already exists; start a fresh Kaggle session or set a new WORK_NAME in Cell 1.")
assert shutil.disk_usage(Path("/kaggle/working")).free > 8 * 2**30, "At least 8 GiB free disk is required under /kaggle/working"
WORK.mkdir(parents=True)
shutil.copy2(manifest, WORK / "manifest.json")
tok_work = WORK / "tokenizer.json"
shutil.copy2(tok, tok_work)
config = WORK / "config.json"
shutil.copy2(config_src, config)
assert sha256_file(tok_work) == EXPECTED_TOKENIZER_SHA
assert sha256_file(config) == EXPECTED_CONFIG_SHA
cfg = load_config(config)
assert param_count(cfg) == EXPECTED_PARAMETERS and not browser_problems(cfg), "config/architecture check failed"
print(f"Verified architecture: {param_count(cfg):,} parameters | config {EXPECTED_CONFIG_SHA[:12]} | "
      f"tokenizer {EXPECTED_TOKENIZER_SHA[:12]} | total schedule {total_steps:,} steps", flush=True)
print(f"PREPARED Session {session_no} (parent step {parent_step:,} -> target {TARGET_STEP or 'time-budget'}) in {WORK}", flush=True)
'''

SESSION_CELL_3 = '''# Cell 3 — Run Bounded DDP Training with Live Telemetry and Verify Saved Checkpoint.
run = WORK / "run"
deadline = T0 + CFG["HARD_STOP_HOURS"] * 3600
if TARGET_STEP and TARGET_STEP > parent_step:
    max_steps = TARGET_STEP - parent_step
elif TARGET_STEP:
    print(f"Parent step {parent_step:,} already >= TARGET_STEP {TARGET_STEP:,}; continuing on the time budget only", flush=True)
    max_steps = None
else:
    max_steps = None

cmd = [
    sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(NPROC), "--master_port", "29562",
    "-m", "bloom100m.train",
    "--config", str(config), "--tokenizer", str(tok_work), "--data", str(shards), "--out", str(run),
    "--total-tokens", str(TOTAL_TOKENS),
    "--micro-batch", str(MICRO_BATCH), "--grad-accum", str(GRAD_ACCUM),
    "--seed", str(SEED), "--peak-lr", str(PEAK_LR), "--warmup-steps", str(WARMUP_STEPS),
    "--time-budget-s", str(CFG["TRAIN_HOURS"] * 3600), "--deadline-unix", str(deadline),
    "--ckpt-every-steps", str(CFG["CKPT_EVERY_STEPS"]), "--ckpt-every-s", str(CFG["CKPT_EVERY_S"]),
    "--eval-every-steps", str(CFG["EVAL_EVERY_STEPS"]), "--eval-windows", str(CFG["EVAL_WINDOWS"]),
    "--log-every", str(CFG["LOG_EVERY"]), "--keep-checkpoints", "2",
]
if resume_dir is not None:
    cmd += ["--resume", str(resume_dir)]
if ALLOW_DATA_SWITCH:
    cmd += ["--allow-data-switch"]
if max_steps:
    cmd += ["--max-steps-this-session", str(max_steps)]

train_env = {**os.environ, "OMP_NUM_THREADS": "2"}
live_push = False
if CFG["TELEMETRY"]:
    cmd += [
        "--telemetry",
        "--telemetry-model", CFG["TELEMETRY_MODEL"],
        "--telemetry-lineage", CFG["TELEMETRY_LINEAGE"],
        "--telemetry-session", f"bloom-{CFG['MODEL_PRESET']}-s{session_no}",
        "--telemetry-dataset-stage", data_stage,
        "--telemetry-hardware", f"{NPROC}x {torch.cuda.get_device_name(0)}",
        "--telemetry-git-revision", REPO_SHA,
    ]
    tel_token = get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-trading-metrics",))
    if tel_token and CFG["TELEMETRY_GITHUB_REPO"]:
        train_env["BLOOM_TELEMETRY_GITHUB_TOKEN"] = tel_token
        del tel_token
        cmd += ["--telemetry-github-repo", CFG["TELEMETRY_GITHUB_REPO"], "--telemetry-push-interval-s", "30"]
        live_push = True
        print(f"live telemetry: pushing updates to {CFG['TELEMETRY_GITHUB_REPO']} -> {CFG['TELEMETRY_SITE_URL']}", flush=True)
    else:
        print("live telemetry: no BLOOM_TELEMETRY_GITHUB_TOKEN set; telemetry stays local", flush=True)

recipe = dict(
    git_revision=REPO_SHA,
    model_preset=CFG["MODEL_PRESET"],
    start_mode=START_MODE,
    hf_repo=HF_REPO,
    hf_revision=PARENT_REVISION,
    hf_checkpoint=ckpt_prefix,
    parent_session=parent_session_no,
    parent_step=parent_step,
    parent_weights_sha256=state["weights_sha256"] if state else None,
    parent_optimizer_sha256=state["optimizer_sha256"] if state else None,
    parent_rng_sha256=state["rng_sha256"] if state else None,
    parent_state_sha256=PARENT_STATE_SHA,
    total_steps=total_steps,
    target_step=TARGET_STEP or None,
    session_max_steps=max_steps,
    command=cmd,
    data_manifest_sha256=man_sha,
    data_mix=mix,
    data_switch_mode=DATA_SWITCH_MODE,
    allow_data_switch=ALLOW_DATA_SWITCH,
    live_telemetry=bool(live_push),
)
(WORK / "recipe.json").write_text(json.dumps(recipe, indent=2))
print(f"Starting Session {session_no} from step {parent_step:,}:", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, cwd=str(code), env=train_env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
train_env.pop("BLOOM_TELEMETRY_GITHUB_TOKEN", None)
with (WORK / "train.log").open("w") as f:
    for line in p.stdout:
        print(line, end="", flush=True)
        f.write(line)
        f.flush()
rc = p.wait()
assert rc == 0, f"Training failed (exit {rc}); inspect {WORK / 'train.log'}"

# ---- Verify saved checkpoint ----
ckpt_out = find_latest(run / "checkpoints")
assert ckpt_out is not None, "No checkpoint saved"
st_out = json.loads((ckpt_out / "state.json").read_text())
for filename, state_key in (("model.safetensors", "weights_sha256"),
                            ("optimizer.pt", "optimizer_sha256"),
                            ("rng.pt", "rng_sha256")):
    assert sha256_file(ckpt_out / filename) == st_out[state_key], f"saved {filename} hash mismatch"
step_out = int(st_out["step"])
assert step_out > parent_step, "training ended before adding a step"
assert int(st_out["tokens_seen"]) == step_out * tokens_per_step, "unexpected token counter"
assert st_out["settings"]["manifest_sha256"] == man_sha, "saved manifest mismatch"
for key, expected in expected_settings.items():
    if key == "manifest_sha256" and ALLOW_DATA_SWITCH:
        continue
    assert st_out["settings"].get(key) == expected, f"saved setting mismatch for {key}: {st_out['settings'].get(key)!r} != {expected!r}"
sess_files = sorted(run.glob("session-*.json"), key=lambda q: q.stat().st_mtime)
assert sess_files, "No session JSON written"
sess = json.loads(sess_files[-1].read_text())
assert sess["started_step"] == parent_step and sess["ended_step"] == step_out, "session JSON step mismatch"

publish_meta = {
    "model_preset": CFG["MODEL_PRESET"],
    "hf_repo": HF_REPO,
    "parent_revision": PARENT_REVISION,
    "parent_session": parent_session_no,
    "parent_step": parent_step,
    "session": session_no,
    "expected_parameters": EXPECTED_PARAMETERS,
    "expected_config_sha256": EXPECTED_CONFIG_SHA,
    "expected_tokenizer_sha256": EXPECTED_TOKENIZER_SHA,
    "repo_sha": REPO_SHA,
}
(WORK / "publish-meta.json").write_text(json.dumps(publish_meta, indent=2))
print("VERIFIED_RESUMABLE_CHECKPOINT", ckpt_out, step_out, st_out["tokens_seen"], flush=True)
print(f"TRAIN session {session_no}: steps {sess['started_step']:,} -> {sess['ended_step']:,} of "
      f"{st_out['settings']['total_steps']:,} | tokens seen {st_out['tokens_seen']:,} | "
      f"{sess['tokens_per_second_this_session']:,.0f} tok/s | {sess['seconds'] / 3600:.2f} h | "
      f"stopped by {sess['stop_reason']} | exit code {rc}", flush=True)
print("NEXT: run Cell 4 to publish the verified checkpoint as a Hugging Face pull request.", flush=True)
'''

SESSION_CELL_4 = '''# Cell 4 — Upload the completed checkpoint as a Hugging Face pull request (create_pr=True).
# Rerun this cell alone to retry an upload; training is never rerun here.
import hashlib, json, os, shutil
from pathlib import Path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _stage_file(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(src, dst)


def _resolve_hf_token():
    if "get_secret" in globals():
        return get_secret("HF_TOKEN")
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""


if "WORK" not in globals() or not (Path(WORK) / "run").is_dir():
    cands = sorted(Path("/kaggle/working").glob("bloom-*-s*/run/checkpoints/latest.json"))
    if not cands:
        cands = sorted(Path("/kaggle/input").rglob("bloom-*-s*/run/checkpoints/latest.json"))
    if len(cands) != 1:
        raise RuntimeError(f"Could not uniquely locate a finished bloom session run; found {len(cands)}. Set WORK to its folder.")
    WORK = cands[0].parents[2]
WORK = Path(WORK)
meta = json.loads((WORK / "publish-meta.json").read_text())
HF_REPO = meta["hf_repo"]
PARENT_REVISION = meta.get("parent_revision")
PARENT_STEP = int(meta["parent_step"])
SESSION_NO = int(meta["session"])

run = WORK / "run"
ptr = json.loads((run / "checkpoints" / "latest.json").read_text())
ckpt_out = run / "checkpoints" / ptr["checkpoint"]
st_out = json.loads((ckpt_out / "state.json").read_text())
step_out = int(st_out["step"])
assert step_out > PARENT_STEP, "checkpoint did not advance past the parent step"
for filename, state_key in (("model.safetensors", "weights_sha256"),
                            ("optimizer.pt", "optimizer_sha256"),
                            ("rng.pt", "rng_sha256")):
    assert _sha256(ckpt_out / filename) == st_out[state_key], f"checkpoint {filename} hash mismatch"
assert _sha256(WORK / "config.json") == meta["expected_config_sha256"], "workspace config hash mismatch"
assert _sha256(WORK / "tokenizer.json") == meta["expected_tokenizer_sha256"], "workspace tokenizer hash mismatch"
assert _sha256(WORK / "manifest.json") == st_out["settings"]["manifest_sha256"], "workspace manifest hash mismatch"
for required_file in (WORK / "recipe.json", WORK / "train.log", ckpt_out / "state.json"):
    assert required_file.is_file(), f"missing required artifact: {required_file}"
print(f"Verified completed Session {SESSION_NO}: step {step_out:,} | {st_out['tokens_seen']:,} exposures | "
      f"weights {st_out['weights_sha256'][:12]}...", flush=True)

cfg_now = get_session_config() if "get_session_config" in globals() else {}
publish_enabled = cfg_now.get("PUBLISH_AS_HF_PR", globals().get("PUBLISH_AS_HF_PR", True))
allow_moved = cfg_now.get("ALLOW_PUBLISH_ON_MOVED_MAIN", globals().get("ALLOW_PUBLISH_ON_MOVED_MAIN", False))

if not publish_enabled:
    print("PUBLISH_DISABLED: PUBLISH_AS_HF_PR is False; completed checkpoint remains in", WORK, flush=True)
else:
    receipt_path = WORK / "upload-result.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        print("Already submitted:", json.dumps(receipt, indent=2), flush=True)
        if receipt.get("pr_url"):
            print("PUBLISHED_AS_HF_PR", receipt["pr_url"], flush=True)
    else:
        hf_token = _resolve_hf_token()
        if not hf_token:
            print("PUBLISH_SKIPPED: HF_TOKEN is not set. Add it in Cell 1 or Kaggle Secrets, then rerun Cell 4 only; "
                  "the completed checkpoint stays in", WORK, flush=True)
        else:
            from huggingface_hub import HfApi
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            try:
                import huggingface_hub.constants as hf_constants
                hf_constants.HF_HUB_DISABLE_XET = True
            except Exception:
                pass
            stage = None
            try:
                api = HfApi(token=hf_token)
                del hf_token
                who = api.whoami()
                print("Authenticated to Hugging Face as:", who.get("name") or who.get("fullname") or "account verified", flush=True)
                info = api.repo_info(HF_REPO, repo_type="model")
                if PARENT_REVISION and info.sha != PARENT_REVISION and not allow_moved:
                    print(f"PUBLISH_SKIPPED_MAIN_MOVED: {HF_REPO} main is now {info.sha[:12]} but training started from "
                          f"{PARENT_REVISION[:12]}. Inspect the new main; set ALLOW_PUBLISH_ON_MOVED_MAIN = True in Cell 1 "
                          "to open the PR anyway.", flush=True)
                else:
                    stage = Path("/kaggle/working") / f".bloom-s{SESSION_NO}-hf-stage"
                    if stage.exists():
                        shutil.rmtree(stage)
                    stage.mkdir(parents=True)
                    _stage_file(WORK / "config.json", stage / "config.json")
                    _stage_file(WORK / "tokenizer.json", stage / "tokenizer.json")
                    _stage_file(ckpt_out / "model.safetensors", stage / "model.safetensors")
                    train_dir = stage / "training" / f"session-{SESSION_NO}"
                    ckpt_stage = train_dir / "checkpoints" / ckpt_out.name
                    ckpt_stage.mkdir(parents=True, exist_ok=True)
                    for filename in ("model.safetensors", "optimizer.pt", "rng.pt", "state.json"):
                        _stage_file(ckpt_out / filename, ckpt_stage / filename)
                    _stage_file(run / "checkpoints" / "latest.json", train_dir / "checkpoints" / "latest.json")
                    for filename in ("manifest.json", "recipe.json", "train.log"):
                        _stage_file(WORK / filename, train_dir / filename)
                    model_card = f"""---
license: apache-2.0
library_name: transformers
---
# Centauri Bloom — {HF_REPO.split("/")[-1]}

Pretrained base text model checkpoint from the Centauri Bloom project (not an instruction-tuned chat model).

## Model details
- Parameters: {meta['expected_parameters']:,}
- Training checkpoint: Session {SESSION_NO}, step {step_out:,}
- Cumulative training token exposures: {st_out['tokens_seen']:,}
- Architecture/configuration and tokenizer: included in this repository

## Files
- `model.safetensors`, `config.json`, `tokenizer.json`: model snapshot
- `training/session-{SESSION_NO}/`: complete resumable checkpoint (including optimizer and RNG state), training log, manifest, and recipe
"""
                    (stage / "README.md").write_text(model_card)
                    staged = [p for p in stage.rglob("*") if p.is_file()]
                    print("Prepared HF PR payload:", len(staged), "files,", f"{sum(p.stat().st_size for p in staged) / 2**30:.2f} GB", flush=True)
                    commit = api.upload_folder(
                        repo_id=HF_REPO,
                        repo_type="model",
                        folder_path=str(stage),
                        path_in_repo="",
                        commit_message=f"Publish verified Bloom Session {SESSION_NO} checkpoint (step {step_out:,})",
                        commit_description=(
                            f"Publishes verified Session {SESSION_NO} step {step_out:,} ({st_out['tokens_seen']:,} token exposures)"
                            + (f", continued from {PARENT_REVISION[:12]} step {PARENT_STEP:,}." if PARENT_REVISION else " (from scratch).")
                            + " Includes model snapshot and resumable optimizer/RNG state."
                        ),
                        create_pr=True,
                    )
                    pr_url = getattr(commit, "pr_url", None)
                    receipt = {
                        "session": SESSION_NO,
                        "step": step_out,
                        "tokens_seen": int(st_out["tokens_seen"]),
                        "hf_repo": HF_REPO,
                        "parent_revision": PARENT_REVISION,
                        "base_revision": info.sha,
                        "commit_url": getattr(commit, "commit_url", None) or getattr(commit, "url", None),
                        "pr_url": pr_url,
                        "oid": getattr(commit, "oid", None),
                        "pr_rev": getattr(commit, "pr_rev", None),
                    }
                    receipt_path.write_text(json.dumps(receipt, indent=2))
                    print("Pull request URL:", pr_url or receipt["commit_url"] or commit, flush=True)
                    if pr_url:
                        print("PUBLISHED_AS_HF_PR", pr_url, flush=True)
            except Exception as exc:
                print("PUBLISH_FAILED:", type(exc).__name__, str(exc), flush=True)
                print("The completed checkpoint is preserved under", WORK, "— retry Cell 4 only; do not retrain.", flush=True)
            finally:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
'''

session_nb = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
    },
    "nbformat": 4, "nbformat_minor": 5,
    "cells": [md(SESSION_MD_0), code(SESSION_CELL_1), code(SESSION_CELL_2), code(SESSION_CELL_3), code(SESSION_CELL_4)],
}
_repo_notebooks = HERE.parents[2] / "notebooks" if len(HERE.parents) >= 3 else None
_train_nb_out = (_repo_notebooks / "train.ipynb") if (_repo_notebooks and _repo_notebooks.is_dir()) else (HERE / "train.ipynb")
_train_nb_out.write_text(json.dumps(session_nb, indent=1))

print("wrote notebooks pinned to", SHA)
