# Roadmap

## 0 — Scaffold
- Review model, CPU smoke test and aggregation baseline.
- Code license: Apache-2.0. Review conduct and maintainers.
- Establish a reproducible dependency lock and CI.

## 1 — Real text baseline
- Use the [initial English corpus and offline fixture](text-dataset.md) with whole-document held-out splits and exact deduplication.
- Run the CPU text demo with the byte tokenizer, data loader and dataset manifest. Implement checkpoint exchange and measure a reproducible single-worker baseline.
- Choose model dimensions and confirm actual parameter count.

## 2 — Independent workers
- Implement artifact validation, bounded jobs and exact parent matching.
- Compare a two-computer run with a matched single-worker baseline.
- Record loss, token count, wall time, failures and rollback tests.

## 3 — Community pilot
- Publish a reviewed contributor notebook and model card; review the [OSAID release checklist](open-source-ai.md).
- Enable controlled artifact submission and validation; no automatic execution of contributor code.
- Publish measured results before expanding compute or model size.

## Where the project is now (December 2026)

The stages above are the original plan. Since then:

- **Bloom 0.1** (about 14M) and **Bloom 0.2** (50M) were trained with the root `bloom/` package.
- **Bloom 0.3**: [Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) (`refs/pr/8`, 98,425,344 parameters) and its instruction-tuned [Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) (`refs/pr/9`) are the current public model family. Earlier Chat 0.3 fine-tunes were first labeled "Chat 0.4" (`refs/pr/5`) and "Chat 0.5" (`refs/pr/7`); see the [Chat 0.3, session 5 card](../hf/Bloom-Chat-0.3-session5-README.md).
- **Bloom Text 0.4**: a 197,655,552-parameter from-scratch pretraining run (vocabulary 16,384, context 1,024, width 768, 12 heads, 26 layers) is in progress on Kaggle. The 4B token-exposure horizon is provisional. No 0.4 weights are published and no Chat 0.4 of this generation exists. See the [training monitor](https://westonrosch.com/projects/centauri-bloom/training/) and the [200M readiness checklist](200m-readiness.md).
- An English Wikipedia expansion stage and later instruction tuning are planned, not done.

Notebooks by generation: [notebook index](../notebooks/README.md).
