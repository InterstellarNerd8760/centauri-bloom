# Jaron's instruction dataset (cleaned v2)

**Author:** Jaron (she/her). Jaron created this instruction dataset for Centauri Bloom, and it was open-sourced for Centauri Bloom training.

This folder holds the **newest cleaned version only**.

| File | Rows | Size | SHA-256 |
|---|---:|---:|---|
| `bloom_instruction_expanded_v2.json` | 99,971 | 11,295,925 bytes | `395fbe80c62ed9890a1646944d9b266a2825936c2e0dee6adc913fcc5fef88b0` |

The same file is proposed on Hugging Face in [Centauri-Bloom/Bloom-Text-Instructions PR #1](https://huggingface.co/datasets/Centauri-Bloom/Bloom-Text-Instructions/discussions/1).

## Schema

A JSON array of objects, each with exactly two string fields, `prompt` and `response`:

```json
{"prompt": "What's 548 plus 58?", "response": "548 + 58 equals 606."}
```

## Trainer note

`bloom/trainer_data.py` already lists this hash in `KNOWN_JARON_SHAS`:

```python
JARON_V2_SHA = "395fbe80c62ed9890a1646944d9b266a2825936c2e0dee6adc913fcc5fef88b0"
KNOWN_JARON_SHAS = {
    JARON_SHA: "bloom_instruction_expanded",
    JARON_V2_SHA: "bloom_instruction_expanded_v2",
}
```

So `load_jaron_rows` accepts this file as-is. The older allowlisted file, `bloom_instruction_expanded` (`2b9f251e…`, 28,121 rows), is a different, earlier version and is not included here. This PR does not change any trainer code.

## How the cleaned v2 was made

It started from a 100,000-row attachment from Jaron. 29 rows whose prompts overlapped the locked 210-item evaluation set (`datasets/rft-eval-v1/locked-eval.json`) were removed. There were no invalid, empty, or duplicate pairs.

## Privacy check

A pattern scan found no email addresses, phone numbers, SSN-like numbers, IP addresses, URLs, credit-card-like numbers, or token/secret patterns. Name-memory items use ordinary first names as synthetic chat drills.

## License

Jaron open-sourced this dataset for Centauri Bloom training. No formal license (SPDX identifier) has been recorded yet, so reuse terms beyond Centauri Bloom training still need confirmation from Jaron. The repository's Apache-2.0 `LICENSE` covers the code, not necessarily this dataset.
