---
license: apache-2.0
---

<p align="center">
  <img src="https://raw.githubusercontent.com/InterstellarNerd8760/centauri-bloom/9ce1b52358a99a8dcf8f57936989d539950ff8be/web/public/icons/apple-touch-icon.png" width="88" height="88" alt="Centauri Bloom logo">
</p>

# Centauri Bloom 0.3

Centauri Bloom is an independent project training small language models from scratch. It is not BigScience BLOOM or a wrapper around a hosted model. These are experimental checkpoints, not a reviewed Open Source AI release.

## Download a checkpoint

This repository's `main` branch is documentation only. Choose the checkpoint revision explicitly and use the weights, config and tokenizer from that same revision.

| Checkpoint | Revision | Purpose |
| --- | --- | --- |
| [Bloom Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) | `refs/pr/8` · [pinned commit](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/commit/77b3850eeeb99b69771fa3c39220c47d780ffd26) | Pretrained 98,425,344-parameter base for text completion or further training |
| [Bloom Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) | `refs/pr/9` · [pinned commit](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/commit/d668c2c0e2fda1afcb34aa5cbfe5b78de0c0a61a) | The same architecture after instruction tuning, prompted with `User:` and `Assistant:` |

Chat session 5 reports 147/205 (71.7%) on the locked arithmetic evaluation. This is a narrow benchmark, not a general reliability score. See the [Chat model card](https://github.com/InterstellarNerd8760/centauri-bloom/blob/main/hf/Bloom-Chat-0.3-session5-README.md) for the training record, prompting and limitations.

## Train or rebuild

The [100M training code and shard builder](https://github.com/InterstellarNerd8760/centauri-bloom/tree/main/bloom-100m) are public. You can train a new variant from a published checkpoint or build your own shards from permitted data. The public record does not currently link the exact assembled Text shards or the full pinned Chat mix. The Chat record reports 60,000 contributor instruction examples within the 108,105-example mixture without pinning the upstream dataset URL and revision for that run.

[Model lineage and rebuild notes](https://github.com/InterstellarNerd8760/centauri-bloom#model-lineage-and-rebuilding) · [Dataset breakdown](https://westonrosch.com/projects/centauri-bloom/#datasets) · [Bloom Hub](https://chat.westonrosch.com/)
