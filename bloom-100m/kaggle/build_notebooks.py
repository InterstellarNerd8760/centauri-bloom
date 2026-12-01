"""Writes the two Kaggle notebooks. Usage: python build_notebooks.py <REPO_SHA>"""
import json
import sys
from pathlib import Path

SHA = sys.argv[1] if len(sys.argv) > 1 else "REPLACE_WITH_COMMIT_SHA"
REF = "bloom-100m-pretrain"
HERE = Path(__file__).resolve().parent


_ids = iter(range(10**6))


def md(s):
    return {"cell_type": "markdown", "id": f"cell-{next(_ids)}", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "id": f"cell-{next(_ids)}", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


GET_CODE = f'''
#@title Get the Bloom 100M code (pinned commit, cloned to /tmp so it is not part of the output)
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
        subprocess.run(["git", "clone", "--quiet", "--branch", REPO_REF, REPO, dst], check=True)
    subprocess.run(["git", "-C", dst, "checkout", "--quiet", REPO_SHA], check=True)
    head = subprocess.run(["git", "-C", dst, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    assert head == REPO_SHA, f"checked out {{head}}, expected {{REPO_SHA}}"
    CODE = dst + "/bloom-100m"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers>=0.19", "safetensors", "huggingface_hub", "pyarrow"], check=True)
sys.path.insert(0, CODE)
print("code:", CODE)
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
**After it finishes:** Save Version (Save & Run All). Then, from the notebook's Output tab, choose **New Dataset**, name it `bloom-100m-shards` and make it **Private**, which gives `westonrosch/bloom-100m-shards`.
**Expected:** about 4.1 GB of output. The box measured 150M tokens in 113 s on 8 cores, so on Kaggle's 4 cores this is an estimate of about 45 min–2 h, well inside the 12 h CPU limit. Read the last lines starting `SHARDS OK` / `NEXT`.
Jaron's private data is **not** used here; it only goes into SFT later.
'''),
        code('''
#@title Settings
import os
BOX_TEST = os.environ.get("BLOOM100M_BOX_TEST") == "1"   # tiny run on the box; False on Kaggle
TOTAL_TRAIN_TOKENS = 2.0e9
TOKENIZER_CHARS = 400e6
VAL_TOKENS = 1.0e6          # per source
SEED = 1003
OUT = "/kaggle/working/bloom-100m-shards"
TMP = "/tmp/bloom100m-dl"
if BOX_TEST:
    TOTAL_TRAIN_TOKENS, TOKENIZER_CHARS, VAL_TOKENS = 2.0e7, 4.0e7, 2.0e5
    OUT = os.environ["BLOOM100M_BOX_OUT"]
print(dict(TOTAL_TRAIN_TOKENS=TOTAL_TRAIN_TOKENS, TOKENIZER_CHARS=TOKENIZER_CHARS, OUT=OUT, BOX_TEST=BOX_TEST))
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
rc, log = run([sys.executable, "-u", "-m", "bloom100m.build_data", "--out", OUT,
               "--tokenizer-chars", str(TOKENIZER_CHARS), "--total-train-tokens", str(TOTAL_TRAIN_TOKENS),
               "--val-tokens", str(VAL_TOKENS), "--seed", str(SEED)],
              env={"TMPDIR": "/tmp"})
assert rc == 0, "build failed: read the error above"
print(f"build took {(time.time() - t0) / 60:.1f} min")
'''),
        code('''
#@title Verify hashes, write the dataset README, final lines
import json, pathlib, hashlib
from bloom100m.shards import verify_files
from bloom100m.sources import SOURCES
out = pathlib.Path(OUT)
m = json.loads((out / "manifest.json").read_text())
verify_files(out, m)
tok_sha = hashlib.sha256((out / "tokenizer.json").read_bytes()).hexdigest()
assert tok_sha == m["tokenizer_sha256"]
files = [p for p in out.rglob("*") if p.is_file()]
size = sum(p.stat().st_size for p in files)
rows = []
for s in SOURCES:
    e = m["sources"][s.name]
    rows.append(f"| {s.name} | {s.repo or 'generated'} | {s.license} | {e['train']['tokens']:,} | {e['share_actual']:.3f} | {e['train_bytes_per_token']:.2f} |")
    print(f"{s.name:14s} train {e['train']['tokens']:>13,} tok  share {e['share_actual']:.3f}  val {e['val']['tokens']:>9,}  {e['train_bytes_per_token']:.2f} B/tok  revision {str(e.get('revision'))[:12]}")
(out / "README.md").write_text("\\n".join([
    "# bloom-100m-shards (private)",
    "Pretraining shards for Bloom 100M (Centauri Bloom). uint16 token ids, documents end with <|endoftext|> (id 0).",
    f"Tokenizer sha256 {tok_sha}. Manifest has per-file sha256, source revisions and licenses.",
    "", "| source | HF dataset | license | train tokens | share | bytes/token |", "|---|---|---|---|---|---|", *rows, "",
    "Wikipedia (GoodWiki) and Stack Exchange text is CC BY-SA 4.0, credited to their contributors.",
]))
print(f"SHARDS OK: {m['train_tokens_total']:,} train tokens | {len(files)} files | {size / 2**30:.2f} GB | tokenizer sha256 {tok_sha}")
print(f"MANIFEST sha256 {hashlib.sha256((out / 'manifest.json').read_bytes()).hexdigest()}")
print("NEXT: Save Version, then Output tab > New Dataset > name 'bloom-100m-shards', Private (westonrosch/bloom-100m-shards)")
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
If the private dataset `bloom-100m-shards` is attached it uses that; otherwise it builds a small shard sample from HF first (about 3–5 min).

**Kaggle settings:** Accelerator **GPU T4 x2** · Internet **On** · Secrets **none** · optional input: dataset `westonrosch/bloom-100m-shards`.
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
attached = [p for p in glob.glob("/kaggle/input/*/manifest.json") + glob.glob("/kaggle/input/*/*/manifest.json")]
SHARDS = os.path.dirname(attached[0]) if attached else "/tmp/bloom100m-speed-shards"
CONFIG = None               # None = configs/bloom-0.3-100m.json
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
    rc, _ = run([sys.executable, "-u", "-m", "bloom100m.build_data", "--out", SHARDS,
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
base = [sys.executable, "-u", "-m", "bloom100m.train", "--config", CONFIG or os.path.join(CODE, "configs/bloom-0.3-100m.json"),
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

(HERE / "bloom-100m-shard-builder.ipynb").write_text(json.dumps(shards, indent=1))
(HERE / "bloom-100m-speed-test.ipynb").write_text(json.dumps(speed, indent=1))
print("wrote notebooks pinned to", SHA)
