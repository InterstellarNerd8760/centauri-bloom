# Bloom Chat 0.3: signed arithmetic prompt diagnostic

This is a follow-up to the [independent locked arithmetic evaluation](../chat-03-session5-cpu/README.md) and issue #21. That evaluation found zero correct negative subtraction answers. This diagnostic asks whether the failure is restricted to reversed subtraction or also occurs with explicitly negative operands and short net-change scenarios, and whether a direct formatting instruction helps.

The three families each contain four matched pairs with equal magnitudes and opposite correct signs. Each of the 24 independently composed development prompts is evaluated twice: as written, and with ` Reply with only the signed integer.` appended. All 48 prompts have distinct IDs and no exact normalized match in the committed locked evaluation. We did not audit private training data or establish that the arithmetic operands are unseen. These probes are development-only, not a new locked benchmark or training/RL data.

## Results

All 48 replies terminated with end-of-text. Numeric exact matches (existing `bloom.rft.numbers_match` rule):

| Family | Neutral positive | Neutral negative | Integer-only positive | Integer-only negative |
| --- | ---: | ---: | ---: | ---: |
| Reversed subtraction | 4/4 | 0/4 | 1/4 | 0/4 |
| Signed addition | 0/4 | 0/4 | 0/4 | 0/4 |
| Net-change word problems | 0/4 | 0/4 | 0/4 | 0/4 |
| Total | 4/12 | 0/12 | 1/12 | 0/12 |

The formatting instruction did not improve these results and yielded zero correct whole-response integers. All negative answers were incorrect, not merely correct magnitudes with missing signs. For example, the neutral model answered `149 - 67 = 82` correctly, but `67 minus 149 is 7.` for the reversed prompt (gold -82). Signed-addition prompts often lost the word "negative"; all net-change prompts received zero.

This small diagnostic suggests evaluating the sign, operation interpretation and numerical magnitude separately when comparing future training candidates. It does **not** establish the cause, general mathematical accuracy, or a change in model weights. Do not consider the pooled 5/48 score a replacement for the locked 147/205 benchmark.

## Reproduce

Use `model.safetensors` (FP32), `config.json` and `tokenizer.json` from [the session 5 Chat 0.3 candidate](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) at exact HF commit `d668c2c0e2fda1afcb34aa5cbfe5b78de0c0a61a`. The weights digest is checked by the script, and the three artifact hashes are recorded in [results.json](results.json). Use the repository root:

```bash
PYTHONPATH=. python experiments/chat-03-sign-diagnostic/run.py \
  --checkpoint /path/to/export \
  --revision d668c2c0e2fda1afcb34aa5cbfe5b78de0c0a61a \
  --weights-sha256 55d0c7d686cd0b2a954048f65f59727e0204c99af2e1f7b191f4363314a27512 \
  --output /tmp/sign-diagnostic.json --threads 4
```

The script uses the existing `bloom.fastgen` cached decoder and RFT numeric scoring, not a hosted API or judge. Greedy FP32, seed 47, max 96 new tokens, EOS 0, 16 max rows per batch, 4 Torch threads. Code base revision: `6841782`. Linux/x86-64 CPU (AMD EPYC 7763 virtual CPU), PyTorch 2.16.0+cpu. Time: 73.889 s for token generation (565 tokens including EOT, 7.647 tokens/s across batches); peak process RSS 1037.98 MiB. Loading, tokenization and scoring are excluded from the generation time. Validation loss was not measured, and throughput is not comparable to the earlier CPU run because hardware and batch sizes differ.

## Reviewer checklist

- [ ] Check the three input hashes and pinned revision.
- [ ] Recompute each paired answer and verify 12 pairs, two signs and two prompt modes.
- [ ] Run the script, check per-row text, parse and correctness, and compare the four groups.
- [ ] Keep these prompts out of training/RL rewards; retain the existing locked evaluation unchanged.

No training, checkpoint upload, private data or changes to the model were performed.
