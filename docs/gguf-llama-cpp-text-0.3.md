# Bloom Text 0.3 GGUF on CPU with llama.cpp

Measured CPU check for [#72](https://github.com/InterstellarNerd8760/centauri-bloom/issues/72), run December 23–24, 2026 on a Linux x86-64 box. This records what happened; it is not a release approval, and no GGUF was uploaded anywhere.

## Short result

- **Blocker found and fixed:** GGUF files written by the current exporter on `main` (and by [PR #76](https://github.com/InterstellarNerd8760/centauri-bloom/pull/76)) do not load in llama.cpp. The exporter names the learned position embedding `pos_embd.weight`, but llama.cpp looks for `position_embd.weight`. Commit 0b3548e (Nov 26, 2026) renamed it from `position_embd.weight` to `pos_embd.weight`. The fix is [PR #92](https://github.com/InterstellarNerd8760/centauri-bloom/pull/92).
- **F32 works after that one-line rename:** llama.cpp loaded the file and generated text. Greedy output matched the native Bloom PyTorch greedy output exactly for both test prompts.
- **Quantized variants load and generate**, but their greedy continuations differ from F32 (see below). They work as files; they are not output-equivalent to F32.

## Inputs and checksums

Source: public [Bloom Text 0.3 session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/commit/77b3850eeeb99b69771fa3c39220c47d780ffd26) checkpoint, revision `77b3850eeeb99b69771fa3c39220c47d780ffd26` (step 46,998). A local copy was used; its SHA-256 values equal the ones recorded in that revision's `metrics.json`.

| File | SHA-256 |
| --- | --- |
| `model.safetensors` | `69ca03008f938e3cd8c728e5025326090613887a687c0d9cc46da28fc232400e` |
| `config.json` | `ff93bccc00734c5b6f58fd3a6a36c0451bba411e0855d9ea334d4f48a939e183` |
| `tokenizer.json` | `5f378a4af580b6ec5e14cb09fdd2022a04bff6a7a72459af9408695ff00a5f29` |
| `metrics.json` | `589393127e22c236f660b2f1dc653043b887add5db9329806f489097f2c0d2e7` |

Architecture: 98,425,344 unique parameters (tied embedding/head counted once), 12 layers, width 768, 12 heads, context 1,024, vocabulary 16,384.

## Export

The checkpoint's `config.json` has a `notes` field, and its `metrics.json` records the SHA-256 of the config file, so the exporter on `main` cannot convert it. The export used `bloom.gguf_export.export_gguf(weights, config, tokenizer, output, metrics)` from PR #76 at commit `817f6cacd2d7bb2555c9839b6ece58c56e92dd5d`, called locally from Python. The `--current --revision` upload CLI was not used, and no HF token was needed.

```python
import json
from bloom.gguf_export import export_gguf
metrics = json.load(open("metrics.json"))
export_gguf("model.safetensors", "config.json", "tokenizer.json", "text03-s5-f32.gguf", metrics)
```

| GGUF | Bytes | SHA-256 |
| --- | ---: | --- |
| F32, PR #76 exporter unchanged | 444,608,928 | `480e1b1644ef4fe99a35fd8abd8e8a85c602cbcccad7d558ee01cac1b0b04145` |
| F32, PR #76 exporter + `pos_embd` → `position_embd` rename | 444,608,928 | `55e305fcf296e45453a6038e724be04beda89ed7161784cd6beb9d00a750e799` |
| Q8_0 (from the renamed F32) | 121,191,968 | `ef80841d7e96f689fc975deeb89843a13e92b7282757149058272de1c0ea402b` |
| Q4_K_M (from the renamed F32) | 75,772,448 | `a47379727448abb2547fe1c0db2e3983322cb91b4b051cb5bc3091b3b2a1e052` |

Only the tensor name differs between the two F32 files.

## Runtime and machine

- llama.cpp release `b13683`, build 13683, commit `d5805a310`, prebuilt `llama-b13683-bin-ubuntu-x64.tar.gz` (CPU).
- Debian GNU/Linux 13, kernel 6.12.115 x86_64, Intel Xeon (8 vCPUs visible), 15 GiB RAM. 4 threads used.

## Load results

Unchanged export:

```text
llama_model_load: error loading model: check_tensor_dims: tensor 'position_embd.weight' not found
```

Renamed export: loaded. Metadata read by llama.cpp: architecture `gpt2`, 12 layers, width 768, 12 heads, context 1,024. llama.cpp reports 111.01M parameters because it counts the tied token embedding and output head separately.

Tokenization matched the native tokenizer for both prompts:

| Prompt | Token IDs (native and llama.cpp) |
| --- | --- |
| `The Earth orbits the` | `[477, 2735, 10195, 822, 264]` |
| `2 + 2 =` | `[19, 481, 222, 19, 351]` |

## Generation compared with native Bloom

llama.cpp command (greedy):

```bash
llama-completion -m text03-s5-f32-fixed.gguf -p "The Earth orbits the" -n 32 \
  --temp 0 --top-k 1 --seed 0 -no-cnv -t 4 --no-display-prompt
```

Native reference: `bloom100m.evaluate.generate` on `model.safetensors` in float32 on CPU, greedy (`temperature=0`), 32 new tokens, stopping at the end-of-text token.

| Prompt | Native Bloom (PyTorch) | llama.cpp F32 | llama.cpp Q8_0 | llama.cpp Q4_K_M |
| --- | --- | --- | --- | --- |
| `The Earth orbits the` | ` Sun at a distance of 100,000 light years from Earth.\nThe Sun is a giant planet, and its surface is a sphere` | same as native | ` Sun at a distance of 100,000 km (60,000 mi). The Sun is 100,0` | ` Sun at a distance of 100,000 km (60,000 mi).\nThe Sun is a planet that is ` |
| `2 + 2 =` | ` 3, write 3\nSo the answer is 323.` | same as native | ` 3, write 3\nSo the answer is 312.` | ` 10, write 0, carry 1\ntens: 0 + 0 plus carry 1 = 1, write 1\nhundreds` |

F32 in llama.cpp reproduced the native continuation token for token on these two prompts. The quantized files diverge from F32 after a shared prefix; that is a quality difference from quantization, not a load failure. These are two prompts from a base model, not an evaluation.

Quantization command:

```bash
llama-quantize text03-s5-f32-fixed.gguf text03-s5-Q8_0.gguf Q8_0
llama-quantize text03-s5-f32-fixed.gguf text03-s5-Q4_K_M.gguf Q4_K_M
```

## Speed (llama-bench, 4 threads, 3 repeats)

```bash
llama-bench -m <file> -p 16 -n 64 -t 4 -r 3 -o md
```

| File | Size | Prompt processing, 16 tokens (t/s) | Generation, 64 tokens (t/s) |
| --- | ---: | ---: | ---: |
| F32 | 423.46 MiB | 702.43 ± 22.69 | 143.90 ± 2.62 |
| Q8_0 | 115.03 MiB | 3,592.79 ± 530.57 | 732.65 ± 3.28 |
| Q4_K_M | 71.71 MiB | 2,807.76 ± 351.35 | 772.66 ± 3.95 |

Time to first token and peak memory were not measured separately.

## Still open

- Merge or revise the tensor-name fix (#92) before any GGUF is offered for download. GGUF files exported earlier with `pos_embd.weight` would need to be exported again.
- PR #76 is still needed for 100M-track configs, and its upload CLI still sets `create_pr = (revision == "main")`, which can commit straight onto a non-`main` Hub revision. Use the Python function for local exports.
- Chat 0.3 checkpoints were not tested here.
- Independent checks on other machines are still welcome on #72.
