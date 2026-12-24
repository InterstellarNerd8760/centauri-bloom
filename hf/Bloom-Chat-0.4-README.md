---
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- centauri-bloom
- instruction-tuning
- work-in-progress
base_model: Centauri-Bloom/Bloom-Text-0.3
---

# Bloom Chat 0.3, fine-tune from session 3 (instruction-tuned Bloom 100M)

> **Historical alias.** This checkpoint was first labeled **Bloom Chat 0.4**; that earlier name survives only in this file's name (`hf/Bloom-Chat-0.4-README.md`). It is a **Bloom Chat 0.3** version of the 98.4M-parameter 0.3 generation (width 768, 12 layers), published as [`Centauri-Bloom/Bloom-Text-0.3` `refs/pr/5`](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/5). It is **not** the 197,655,552-parameter Bloom Text 0.4 generation, which is a separate from-scratch pretraining run, and no Chat 0.4 of that generation exists.

Instruction-tuned chat checkpoint of Bloom 100M. It is a version of Bloom Chat 0.3 (the earlier name for this checkpoint was Chat 0.4), trained from the session 3 base (`Centauri-Bloom/Bloom-Text-0.3` `refs/pr/4`, step 30,518, about 2.0B tokens). It is still a small 100M model: it often answers simple questions and then stops, but it also gets facts and math wrong.

These files live as a **pull request** on the Text 0.3 repo for now, only because a separate Chat repo is not created yet. They are **not** on `main` and they do not replace the base-model checkpoints.

## How to prompt
```
User: {question}
Assistant:
```
Turns are joined by a newline. `<|endoftext|>` (id 0) ends the last reply. The browser chat also stops at a new `User:` or `Assistant:` line.

## Training
- Track: instruction-tuning, 5 epochs, 1,571 steps, about 31 minutes on Kaggle T4 x2 (fp16).
- Batch: 32,768 tokens, peak LR 8e-5, warmup 25 steps.
- 108,105 examples: Jaron instruction data (60,000), SmolTalk (16,000), generated arithmetic (16,000), GSM8K (3,500), everyday conversations (2,005), plus multi-turn memory, math, and concat slices. Same recipe as the first Chat 0.3 version (PR #3); only the base changed (session 3 instead of session 2).
- Prompt format stored in `metrics.json` as `User: {prompt}\nAssistant:`.

## Results (this checkpoint vs the first Chat 0.3 version, PR #3)

| | This PR | Earlier Chat 0.3 version |
|---|---|---|
| Validation loss (assistant tokens) | 0.8199 | 0.8662 |
| Locked arithmetic, chat prompt (205 items) | 67.8% exact | 67.3% |
| Stopped with end-of-text on the locked set | 100% | 100% |

Validation loss on the same assistant tokens for the session 3 base before tuning was 2.2971.

It can use earlier turns when they are in the prompt (for example, “My name is Sam.” later answered as “Your name is Sam.”).

It is still clearly a 100M model. In the short question set in `eval.json` it said the moon is made of water, a whale is a fish, and a week is 7 days "and a day is 48 days" in greedy mode. Don't rely on its facts.

## Model
About 98.4M parameters: width 768, 12 layers, 12 heads, context 1024. Same block as Bloom 0.2 (pre-LayerNorm, GELU, learned positions, tied embeddings), so it runs in the Bloom in-browser engine. `config.json` and `tokenizer.json` are byte-identical to the PR #3 version and Text 0.3 session 3. The tokenizer is the 16,384-token byte-level BPE used by Text 0.3; it is not compatible with Bloom 0.1 or 0.2.

Files: `model.safetensors` (fp32, sha256 `cef33a07c04ad7443ab247796cec2f8a60d1b1b87283c574be8d09e2d174770b`), `model.f16.safetensors` (fp16, used by the browser engine), `config.json`, `tokenizer.json`, `metrics.json`, `eval.json`.

Training code lives at [InterstellarNerd8760/centauri-bloom](https://github.com/InterstellarNerd8760/centauri-bloom).
