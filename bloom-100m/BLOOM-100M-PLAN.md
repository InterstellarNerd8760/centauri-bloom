# Bloom 100M: from-scratch training plan

Written Nov 30, 2026 by Alcor (Bloom Training); updated 1:35 PM PT after Weston's go for box-side work. Updated 6:30 PM PT: Weston said go on the PR, private dataset, HF repo and speed test. The code is in a PR (not merged); Kaggle notebooks are ready but not launched.
"Measured" means it came from real run logs. "Estimate" means I worked it out from those logs and it needs checking.

## 0. What the past runs tell us
- **Measured speed (Bloom-Text-0.2, 54.8M, 512 ctx, one GPU):** 7 Kaggle sessions each trained 163.84M tokens in 5,313–6,286 s. That is **26,100–30,800 tokens/s (about 28k average)**, taken from `metrics.json` on Text-0.2 PRs #1–#7. The trainer only uses one GPU (no DDP), so the second T4 sat idle.
- **About the 60,049,920 figure:** Chat 0.2's 60,049,920 counts the tied embedding/head matrix twice (54,807,040 + 8192×640). The real unique count is 54.8M.
- **The 50M saw the same data many times.** Each session streamed only about 100M FineWeb-Edu tokens (session 1 used about 21M) and looped over them, giving 1.15B exposures from far fewer unique tokens. Val rose from 2.7147 at PR #6 to 2.7433 at PR #7. Each session also restarted its own warmup and cosine schedule and dropped the optimizer state (`optimizer_state_restored: False`). Fixing these three things is worth as much as the extra parameters.
- RL plateaued at 5/200 on the locked arithmetic eval. The 200 items are 50 additions, 86 subtractions and 64 multiplications (numbers up to 80, answers up to 2,960). 46 of them are 2-digit × 2-digit multiplications, which are hard for any model this size.

## 1. Architecture (same Bloom block, just bigger)
| | Chat 0.2 | **Bloom 100M (proposed)** |
|---|---|---|
| width / layers / heads | 640 / 10 / 10 | **768 / 12 / 12** (head dim 64) |
| context | 512 | **1024** |
| vocab | 8192 | **16384** (new tokenizer) |
| unique params | 54.8M | **98,425,344** (about 111M if counted the 0.2 way) |
- Keep the exact current block: pre-LayerNorm with biases, GELU, 4× MLP, learned position embeddings, tied head, PyTorch `TransformerEncoderLayer` weight names. The browser engines in `web/bloom` (JS, WASM and WebGPU) read `width/heads/layers/context/vocab_size` from `config.json` and handle any shape where width % heads == 0, head dim % 4 == 0 and vocab % 4 == 0. The WebGPU attention keeps a `CTX`-sized float array in workgroup memory, which is 4 KB at 1024 and fine. Switching to RoPE, SwiGLU or RMSNorm would mean rewriting all three engines, so it's out of scope for now.
- Browser cost (estimate): the f16 weights are about 197 MB, and the WASM KV cache at 1024 ctx is about 75 MB. Expect it to run around 2× slower per token than 0.2.
- Alternative: 14 layers gives 112.6M params, costs about 15% more compute per token, and needs a smaller token budget for the same hours. I'd stay at 12.

## 2. Tokenizer (built and tested on the box)
- 16,384-token byte-level BPE in the same tokenizer.json format as 0.2: `<|endoftext|>`=0, `<|unk|>`=1, and all 256 byte symbols.
- **Digits are always single tokens.** After training, every merge that would create a token containing a digit is deleted, and the vocab is trimmed to exactly 16,384. Why not a "Digits" pre-tokenizer: the browser (`createBPE` in web/bloom/inference.js) ignores `pre_tokenizer` and always uses the GPT-2 regex, so a Digits tokenizer *does* disagree with it. A test shows this. Removing the merges gives the same ids in both by construction.
- **Being honest about the gain:** the live 0.2 tokenizer already nearly splits digits. Only 4 of its 8,192 tokens contain a digit plus anything else. So this isn't a new math lever. The real tokenizer gains are: (a) full byte coverage, where 0.2 turns many non-ASCII characters (ï, 日, curly quotes) into `<|unk|>`; and (b) a 2× bigger vocab, so each token carries more text.
- It breaks compatibility with old checkpoints, which is fine for a new model. Because of that, everything is compared in **bits per byte**, not raw loss.

## 3. Data mix (~2B training tokens)
| share | tokens | HF dataset (config) | license (card) | why |
|---|---|---|---|---|
| 72% | 1.44B | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | ODC-By 1.0 | Base: educational web English and general knowledge (priority 1) |
| 8% | 160M | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, 39,134,000 rows) | ODC-By 1.0 | Textbook-style explanations; clear explaining English |
| 8% | 160M | `HuggingFaceTB/finemath` (`finemath-4plus`, 6,699,493 rows) | ODC-By 1.0 | Step-by-step math (priority 3) |
| 4.5% | 90M | `donfu/oa-stackexchange`, 26 math/science/English sites, accepted answer, answer score ≥2, question score ≥1 | CC BY-SA 4.0 | Real questions with good short answers (priority 2) |
| 3.5% | 70M | generated arithmetic, worked digit by digit (`bloom100m/arithmetic.py`) | ours | Basic math; all 205 numeric locked-eval questions excluded |
| 3% | 60M | `euirim/goodwiki`, Wikipedia Good + Featured articles, filtered | dataset MIT; text CC BY-SA 4.0 | A tiny, high-quality factual slice (priority 4) |
| 1% | 20M | `roneneldan/TinyStories` | CDLA-Sharing-1.0 | Trimmed from 3%; a little simple fluent English |
- **The Wikipedia slice is a tiny, curated set.** GoodWiki has 44,754 Good/Featured articles in total (179M tokens per its card). The keep rule (`bloom100m/wiki_filter.py`) keeps an article only if a category is science, math, nature, history, geography, language, medicine, philosophy, technology and so on, and no category is films, games, music, TV, sports, roads, fiction and so on. Stubs under 2,000 characters are dropped. **Measured on the full file:** 11,799 articles kept (11,805 before the length cut), 255M characters, about **66M tokens** with the box sample tokenizer (that count is an estimate until the final tokenizer exists). So 60M is about one pass. The keep rule shows its picks are mostly species, science, history and law, with some military units, ships, transit stations and old software mixed in. Weston's "vital articles" list isn't on HF as a dataset, so Good/Featured is the quality proxy.
- **Stack Exchange.** These are measured numbers from all 14 parquet files (6,331,083 rows, 186 sites):
  - After the filters, 308,059 Q&A pairs remain, 312M characters, about **103M tokens** (box sample tokenizer, an estimate).
  - math.stackexchange is about two-thirds of it (209M characters). Next come english, physics, stats, ell, academia, cs and chemistry.
  - No code sites (Stack Overflow is excluded) and no non-English sites. `medicalsciences` isn't in this dataset.
  - Answers in this dataset are capped at under 1,000 characters each, which suits "no rambling".
- **Licensing:** the ShareAlike sources (Wikipedia, Stack Exchange) need attribution in the model card. This was already the case for the 0.2 data notes.
- **Not included:** YouTube, code repos, and anything private. **Jaron's data goes into SFT only**, read from the cleaned v2 file in `data/jaron-instruct/` (open-sourced, credited to Jaron, she/her; proposed for Hugging Face dataset Centauri-Bloom/Bloom-Text-Instructions PR #1; no SPDX license recorded yet). The pretraining shard builder never touches it.
- Curated sources (Wikipedia, Stack Exchange) may come in a little under budget. In that case they just weigh slightly less; they are never repeated many times. All other sources must fill their budget or the build stops.

## 4. Compute and schedule (all estimates, based on the 28k tok/s measurement)
- Compute per token is about 1.9× the 50M (12 layers × 768 at 1024 ctx, plus a bigger head), so **one T4 should do about 13.6k–16.1k tok/s.**
- **2B tokens on one T4: about 35–41 GPU-hours**, plus about 10% for startup, evals and uploads, so **about 4 sessions of 11h.**
- **With DDP on both T4s** (new code, untested): if scaling is 1.6–1.9×, that's **about 20–26 h, or 2–3 sessions**. Kaggle bills session time, so the second GPU should be free (check on the quota page).
- **Calendar:** Kaggle gives about 30 h/week. That's **about 1 week of quota with DDP, or about 1.5 weeks without**. This week only about 14–15h remain, which is enough for setup, the speed test and maybe one session.
- **Resume across 12h sessions:** stop training at about 11h. Save the weights, the AdamW state (about 0.8 GB), the scaler, RNG, the global step and the data shard offset every 30 min. The next session attaches the previous session's notebook output, so nothing restarts. Use one global **warmup-stable-decay** schedule: peak LR about 6e-4 (estimate), 1k warmup steps, flat, then decay over the last ~15%. That way we can choose 2B or 3B tokens late without wasting a cosine. Batch is about 64k tokens/step (8×1024 × accum, per GPU), so 2B is about 30.5k steps.
- **Uploads:** each session's checkpoint goes up as a **new HF PR on a new repo, Centauri-Bloom/Bloom-Text-0.3**, only if its val beats the previous session's. Never replace `model.safetensors` on main. That repo doesn't exist publicly yet, and creating it needs Weston's go. The chat model goes to a new Bloom-Chat-0.3 repo, which also needs his go.
- **Modal overflow:** the listed GPU-only rate is $0.000164/s for a T4, about $0.59/h, so $30 covers at most about 50 T4-hours before CPU and RAM charges. Use it only if Kaggle stalls, and check the cap first.

## 5. Post-training (after pretrain, about 1 more week of light quota)
1. **SFT** (about 1–2 h, estimate): the existing instruct mix (Dolly, OASST1, GSM8K train) + **Jaron data from the cleaned v2 file in `data/jaron-instruct/` only** (open-sourced; no SPDX license recorded yet) + short answers from license-OK sources: `HuggingFaceTB/smoltalk` (Apache-2.0 subsets), our own synthetic math, and optionally answers written by Qwen2.5-1.5B-Instruct (Apache-2.0) on Kaggle. The teacher answers are only data. Bloom's weights still start from random init. Answers stay short, with a no-rambling filter.
2. **DPO** on Weston's thumbs ratings (the same recipe that worked for PR #6, minutes of compute).
3. **GRPO only for checkable math**, and only if SFT leaves room. It's capped by the beat-parent gate.

## 6. Evals, gates and what success looks like
- **Pretrain gate:** bits per byte on a fixed FineWeb-Edu held-out set, also computed for Text-0.2 so there's a fair baseline. The 100M must beat Text-0.2. Also track zero-shot HellaSwag and ARC-Easy, where small models sit near chance, so small gains above chance are the signal.
- **Chat gate vs Bloom Chat 0.2 (PR #6):** locked arithmetic at least 5/200, format 1.0, repetition 0, and public val (Dolly/GSM8K/OASST1) no worse **in bits per byte**. Only then does it become a new selectable model on the playground, as the default and with the old versions kept.
- **Realistic success:** clearly better writing and fewer rambles, reliable 1-digit and 2-digit addition and subtraction, and maybe 20–40/200 on the locked set. That range is a guess, not a promise. Addition and subtraction (136 items) is where the gains should show, and the 64 multiplications will mostly stay wrong. It still won't be "smart" in a ChatGPT sense.

## 7. Risks
- The throughput numbers are estimates until a 30-min test run. DDP and fp16 (T4 has no bf16) could cause instability or loss-scale skips, so watch `optimizer_updates`.
- Kaggle queue waits (run 4 waited about 2h) and weekly quota stretch the calendar. A missed resume could waste a session, so do a box resume test first.
- A JS tokenizer mismatch would break the browser model, which is why the parity test comes before pretraining.
- Data licenses are ODC-By and CC-style, so the model card must credit the sources.
- Browser download goes from about 110 MB to about 197 MB, and phones may be slow.

## 8. Code status and the first step once approved
**Built on the box (`/workspace/bloom-100m`, not committed anywhere):**
- `configs/bloom-0.3-100m.json` (768/12/12, 1024 ctx, 16,384 vocab).
- `bloom100m/`, which contains:
  - `model.py`: the same module layout as Bloom 0.2, plus GPT-2 init and browser shape checks.
  - `tokenizer.py`: 16k BPE with digit merges removed.
  - `sources.py` and `wiki_filter.py`: the 7 sources, their filters and licenses.
  - `arithmetic.py`.
  - `shards.py`: uint16 shards, a manifest with hashes, a hash-based val split and exact dedup.
  - `build_data.py`: tokenizer + shards, streaming from HF on Kaggle or from local files.
  - `data.py`: a deterministic mixture loader whose state is just cursors; DDP ranks split each global batch.
  - `schedule.py`: one WSD schedule across all sessions.
  - `train.py`: fp16 on T4, optional `torchrun` DDP, a wall-clock stop at 11h, atomic checkpoints every 30 min / 1k steps (weights + AdamW + scaler + step + data cursors + hashes). Resume works from the same folder or from a previous session's folder, and it refuses changed settings.
  - `export.py`: model.safetensors, model.f16.safetensors, config.json, tokenizer.json, metrics.json.
- `tests/`: 28 pytest tests, all passing on CPU in about 13 s. They include:
  - Browser/Python tokenizer parity in Node against a snapshot of web/bloom at centauri-bloom e93c2ae. This covers 300+ texts with zero mismatches, plus a control run with the live 0.2 tokenizer.
  - PyTorch vs browser JS and WASM engine logits on a saved checkpoint. They match within 1e-3, and the f16 copy loads too.
  - Resume is bit-identical: 12 steps in one go equals 6 + 6 across a "session" break.
  - Two-process DDP matches a single process.
- **Smoke runs:** the full 100M model does forward + backward on CPU, with starting loss 9.86 against ln(16384) = 9.70. A tiny 2.5M model trained 782 steps on the sample shards: val bits per byte fell from 2.51 to 2.27, and the export worked.
- The box tokenizer was trained on only about 8 MB of samples. The real one gets trained in step 2 below.

**Status after Weston's go (Nov 30, 6:30 PM PT):**
1. This folder is in a GitHub PR to centauri-bloom, for Weston to review (not merged).
2. `kaggle/bloom-100m-shard-builder.ipynb` (CPU, internet on, no secrets) trains the tokenizer on about 400M characters, streams the 2B tokens and writes about 4 GB of shards. Estimated 45 min–2 h on Kaggle CPU (box measurement: 150M tokens in 113 s on 8 cores). Then Save Version and make the output the **private** dataset `westonrosch/bloom-100m-shards`.
3. `kaggle/bloom-100m-speed-test.ipynb` (GPU T4 x2, internet on, no secrets): 1 GPU vs `torchrun` on 2, plus a GPU resume check. Estimated 20–30 min. After that, start session 1 of pretraining.
4. HF repo **Centauri-Bloom/Bloom-Text-0.3** (public, like Bloom-Chat-0.2; not created yet because the current token can't create repos in the org) will hold only a model card on main; checkpoints go in as PRs, never touching `model.safetensors` on main. Bloom-Chat-0.3 comes later.

**Results and session 1 (Nov 30, 8:30 PM PT):**
- Speed test on Kaggle T4 x2: 1 GPU 17,763 tok/s; 2 GPUs (DDP) 32,881 tok/s (1.85x), 6.51 GB peak per GPU, loss sanity OK, resume OK.
- Shards: 2,000,005,422 train tokens, 53 files, 3.74 GB, in the private dataset `westonrosch/bloom-100m-shards` (v1).
- `kaggle/bloom-100m-pretrain.ipynb` runs one session: 65,536 tokens/step, 30,518 steps for 2.0B tokens, WSD schedule (1,000 warmup steps, decay from step 25,940). At about 32.9k tok/s, 11 h is about 1.3B tokens (about 19,800 steps). Session 2 needs about 6 h. It checkpoints every 30 min and at the stop (weights, AdamW, scaler, step, data cursors, per-rank RNG), then runs evals and writes export-ready files. Nothing is uploaded.
- **Resume:** session 2 attaches session 1's notebook output as an input (plus the shards) and sets `SESSION = 2`. The box test showed that 6 + 4 steps across two notebook runs give bit-identical weights to 10 steps in one run.

**Still needs Weston's go:** merging the PR, Bloom-Chat-0.3, any Modal spend, and adding Bloom 100M to the live chat site.
