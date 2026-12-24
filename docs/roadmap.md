# Roadmap

## Model lineup & roadmap (0.1 → 1.0)

### Built & in progress (0.1 → 0.4)

| Model | Status | Params (unique) | Shape (L × W, H) | Context | Vocab | Notes |
|---|---|---|---|---|---|---|
| **0.1** | Published (`Text-0.1`) | 13,989,888 (~14.0M) | 6 × 384, 6 | 512 | 8,192 | First from-scratch baseline (`bloom/`) |
| **0.2** | Published (`Text/Chat-0.2`) | 54,807,040 (~54.8M) | 10 × 640, 10 | 512 | 8,192 | First usable base + chat fine-tune (`bloom/`) |
| **0.3** | Published (`Text/Chat-0.3`) | 98,425,344 (~98.4M) | 12 × 768, 12 | 1,024 | 16,384 | Current public flagship; digit-split tokenizer (`bloom-100m/`) |
| **0.4** | Pretraining in progress | 197,655,552 (~197.7M) | 26 × 768, 12 | 1,024 | 16,384 | Deeper 0.3 block; provisional 4B token horizon; no public weights yet |

All four share the same core transformer block (pre-LN, GELU, 4× MLP, learned positional embeddings, tied input/output embeddings). Reference configs live in [`configs/`](../configs/).

### Planned roadmap (0.5 → 1.0)

Everything from 0.5 onward is a provisional target — exact dimensions and step sizes may adjust based on available free compute and evals. Token targets follow ~20 tokens per parameter (Chinchilla-optimal).

| Model | Target class | Target shape (L × W, H) | Context | Vocab | Target tokens | Focus |
|---|---|---|---|---|---|---|
| **0.5** | ~350M | ~24 × 1,024, 16 | 2,048 | 16,384–32,768 | ~7B | Wider `d_model` (1,024); upgraded `s5` mix (full filtered Wikipedia, CC-BY YouTube transcripts, Stack Overflow); candidate point to adopt RoPE + SwiGLU/RMSNorm |
| **0.6–0.7** | ~500M–600M | ~28–32 × 1,280, 20 | 2,048–4,096 | 32,768 | ~10–12B | Stronger math/reasoning data mix + DPO/GRPO post-training |
| **0.8–0.9** | ~750M–850M | ~32 × 1,536, 24 | 4,096 | 32,768 | ~15–17B | Pre-v1 release candidate: full eval suite, [OSAID 1.0](open-source-ai.md) data/license audit, multi-turn chat polish |
| **1.0** | ~1.0B | ~28–32 × 1,792–2,048 (GQA) | 4,096–8,192 | 32,768+ | ~20B+ | Flagship 1B: add code training alongside full Wikipedia, clean YouTube transcripts, Stack Overflow, math, and educational web; SFT + DPO/GRPO |

---

## Where the project is now (December 2026)

- **Bloom 0.1** (~14M) and **Bloom 0.2** (~55M) were trained with the root `bloom/` package.
- **Bloom 0.3**: [Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) (`refs/pr/8`, 98,425,344 parameters) and its instruction-tuned [Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) (`refs/pr/9`) are the current public model family. Earlier Chat 0.3 fine-tunes were first labeled "Chat 0.4" (`refs/pr/5`) and "Chat 0.5" (`refs/pr/7`); see the [Chat 0.3, session 5 card](../hf/Bloom-Chat-0.3-session5-README.md).
- **Bloom Text 0.4**: a 197,655,552-parameter from-scratch pretraining run (vocabulary 16,384, context 1,024, width 768, 12 heads, 26 layers) is in progress on Kaggle. The 4B token-exposure horizon is provisional. No 0.4 weights are published and no Chat 0.4 of this generation exists. See the [training monitor](https://westonrosch.com/projects/centauri-bloom/training/) and the [200M readiness checklist](200m-readiness.md).
- Full English Wikipedia and CC-BY YouTube transcript data prep (`s5`) is underway for post-1B / Bloom 0.5 runs.

Notebooks by generation: [notebook index](../notebooks/README.md).

---

## Original project stages

### 0 — Scaffold
- Review model, CPU smoke test and aggregation baseline.
- Code license: Apache-2.0. Review conduct and maintainers.
- Establish a reproducible dependency lock and CI.

### 1 — Real text baseline
- Use the [initial English corpus and offline fixture](text-dataset.md) with whole-document held-out splits and exact deduplication.
- Run the CPU text demo with the byte tokenizer, data loader and dataset manifest. Implement checkpoint exchange and measure a reproducible single-worker baseline.
- Choose model dimensions and confirm actual parameter count.

### 2 — Independent workers
- Implement artifact validation, bounded jobs and exact parent matching.
- Compare a two-computer run with a matched single-worker baseline.
- Record loss, token count, wall time, failures and rollback tests.

### 3 — Community pilot
- Publish a reviewed contributor notebook and model card; review the [OSAID release checklist](open-source-ai.md).
- Enable controlled artifact submission and validation; no automatic execution of contributor code.
- Publish measured results before expanding compute or model size.
