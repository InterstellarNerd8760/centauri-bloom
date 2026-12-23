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

# Bloom Chat 0.3 (instruction-tuned from session 5)

Instruction-tuned chat checkpoint of Bloom 100M, trained from the session 5 base (`Centauri-Bloom/Bloom-Text-0.3` `refs/pr/8`, step 46,998, about 3.08B tokens). It is still a small 100M model: it often answers simple questions and then stops, but it also gets facts and math wrong.

These files live as a **pull request** on the Text 0.3 repo for now, only because a separate Chat repo is not created yet. They are **not** on `main` and they do not replace the base-model checkpoints.

## How to prompt
```
User: {question}
Assistant:
```
Turns are joined by a newline. `<|endoftext|>` (id 0) ends the last reply. The browser chat also stops at a new `User:` or `Assistant:` line.

## Training
- Track: instruction-tuning, 5 epochs, 1,571 steps, about 33 minutes on Kaggle T4 x2 (fp16).
- Batch: 32,768 tokens, peak LR 8e-5, warmup 25 steps.
- 108,105 training examples and 400 held-out examples. The pre-split input included 60,000 Jaron contributor instructions (59,768 train; 232 held out), plus [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), generated arithmetic, GSM8K, everyday conversations, and multi-turn memory, math, and concatenation slices. This follows the previous Chat 0.3 recipe (PR #7) with a new session 5 base. It is not the proposed Dolly/OASST1 recipe.
- The exact prepared input was private on Kaggle; its public upstream contributor dataset, revision and license have not been verified. Downloadable weights do not imply the training mixture can be reconstructed exactly. See the [post-training notes](../docs/post-training.md).
- Base weights sha256 `69ca03008f938e3cd8c728e5025326090613887a687c0d9cc46da28fc232400e`.
- Prompt format stored in `metrics.json` as `User: {prompt}\nAssistant:`.

## Results (this checkpoint vs the previous Chat 0.3, PR #7)

| | This PR (SFT on session 5) | Chat 0.3 PR #7 (SFT on session 4) |
|---|---|---|
| Validation loss (assistant tokens) | 0.7914 | 0.8006 |
| Locked arithmetic, chat prompt (205 items) | 71.7% exact | 70.2% |
| Stopped with end-of-text on the locked set | 100% | 100% |

Validation loss on the same assistant tokens for the session 5 base before tuning was 2.1863.

It can use earlier turns when they are in the prompt (for example, "My name is Sam." later answered as "Your name is Sam.").

It is still clearly a 100M model. In the short question set in `eval.json` it said a week has 365 days, that a whale is a fish, and that Earth is the fourth planet from the Sun, all in greedy mode. At temperature 0.7 it got 100 minus 37 wrong (43). Don't rely on its facts.

## Model
About 98.4M parameters: width 768, 12 layers, 12 heads, context 1024. Same block as Bloom 0.2 (pre-LayerNorm, GELU, learned positions, tied embeddings), so it runs in the Bloom in-browser engine. `config.json` and `tokenizer.json` are byte-identical to Chat 0.3 PR #7. The tokenizer is the 16,384-token byte-level BPE used by Text 0.3; it is not compatible with Bloom 0.1 or 0.2.

Files: `model.safetensors` (fp32, sha256 `55d0c7d686cd0b2a954048f65f59727e0204c99af2e1f7b191f4363314a27512`), `model.f16.safetensors` (fp16, used by the browser engine), `config.json`, `tokenizer.json`, `metrics.json`, `eval.json`.

Training code lives at [InterstellarNerd8760/centauri-bloom](https://github.com/InterstellarNerd8760/centauri-bloom).
