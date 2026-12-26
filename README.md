# ![Centauri Bloom](docs/assets/bloom-readme-banner.svg)

**One model. Many contributors. Built from scratch.**

An independent, community-driven experiment in training a small language model from random initialization using volunteer computing resources. The first model name was inspired by the Anti-Doomer community; this is not an official initiative of that community or affiliated with BigScience BLOOM.

[Try Bloom Hub](https://chat.westonrosch.com/) · [Explore the models](#model-lineage-and-rebuilding) · [Project page](https://westonrosch.com/projects/centauri-bloom/) · [Contribute](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Discord](https://discord.gg/mThAEaEgWf)

## License and open AI commitment

Original project code and documentation are licensed under [Apache License 2.0](LICENSE), except where otherwise noted. Bloom targets the [Open Source AI Definition 1.0](https://opensource.org/ai/open-source-ai-definition) for official releases. See our [release policy and checklist](docs/open-source-ai.md) for model and dataset licensing, reproducibility and review requirements. No model is claimed to conform until reviewed.

## Status

Bloom Text 0.3 (98.4M parameters) and its instruction-tuned variants remain the current public chat family. Bloom Text 0.4 is a **197,655,552-parameter** from-scratch pretraining run on a 4B-token schedule (61,036 steps); its latest public checkpoint is **Session 5 (step 22,888, 1.50B token exposures, val 0.9346 bpb)** on [Centauri-Bloom/Bloom-Text-0.4](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4). Follow the [training monitor](https://westonrosch.com/projects/centauri-bloom/training/) for live progress and the [readiness checklist](docs/200m-readiness.md) for release gates. No 0.4 Chat release has been published yet, and there is no live distributed training network.

## Model lineage and rebuilding

| Generation | Base model | Instruction-tuned variant |
|---|---|---|
| 0.1 | [Text 0.1](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.1), 13,989,888 parameters in the initial checkpoint | Historical continuation experiments |
| 0.2 | [Text 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.2), ~50M parameters | [Chat 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.2) |
| 0.3 | [Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) (`refs/pr/8`), 98,425,344 parameters | [Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) (`refs/pr/9` on the same Hugging Face repo) |
| 0.4 | [Text 0.4, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4) (step 22,888 / 1.50B exposures), 197,655,552 parameters | Planned after base pretraining and evaluation |

Text is the pretrained base. Chat fine-tunes it to answer instructions without changing its parameter count. A session is a training checkpoint within a generation; it is not a new architecture.

- **Run the existing checkpoint:** Open Bloom Hub, or use the model weights, config and tokenizer from the matching Hugging Face revision. The [Chat session 5 card](hf/Bloom-Chat-0.3-session5-README.md) records its file names, base, prompt format and evals.
- **Train your own variant:** Use the [100M training code and shard builder](bloom-100m/) with authorized data, or fine-tune the published Text checkpoint. For 0.1/0.2 and earlier recipes, see the [unified training guide](docs/unified-training.md).
- **Rebuild the exact release:** The public record does not link the exact prepared Text shards or a complete versioned Chat mixture. Chat session 5 records 108,105 training examples and 400 held-out examples. Of the 60,000 contributor instructions selected before the split, 59,768 were used in training and 232 were held out. The exact public upstream dataset revision and license are unverified. Use only sources with confirmed rights and document their provenance. See the [release checklist](docs/open-source-ai.md) for what is needed before claiming an official Open Source AI release.


## Looking for contributors

We need help with evaluation, documentation, dataset audits, and issue triage — many tasks need no GPU at all. While 0.4 pretraining runs, CPU-only evaluation, documentation, and dataset provenance work are particularly useful.

| Task | What you'd do | GPU needed? | Good first issue? |
|------|--------------|-------------|-------------------|
| [Benchmark Bloom 0.3](https://github.com/InterstellarNerd8760/centauri-bloom/issues/21) | Reproduce the locked arithmetic evaluation, report results, suggest harder test sets | No | Yes |
| [Audit Text 0.3 model card](https://github.com/InterstellarNerd8760/centauri-bloom/issues/61) | Inspect the Hugging Face model card for missing architecture, data license, or evaluation info | No | Yes |
| [Document 200M readiness checklist](https://github.com/InterstellarNerd8760/centauri-bloom/issues/62) | Write the plan for when compute returns so a 200M experiment can start without re-deciding priorities | No | Yes |
| [Audit checkpoint releases](https://github.com/InterstellarNerd8760/centauri-bloom/issues/12) | Verify model cards, SafeTensors, config, tokenizer, checksums on Hugging Face repos | No | Yes |
| [Review training datasets](https://github.com/InterstellarNerd8760/centauri-bloom/issues/11) | Propose or audit a corpus; document license, provenance, deduplication | No | Yes |
| [Maintain model registry](https://github.com/InterstellarNerd8760/centauri-bloom/issues/22) | Keep a canonical registry of checkpoints, revisions, and lineage | No | Yes |
| [Community eval & RL pilot](https://github.com/InterstellarNerd8760/centauri-bloom/issues/33) | Write rubrics, score candidate pairs, build evaluation scripts | No | Yes |
| [Playground local checkpoint detection](https://github.com/InterstellarNerd8760/centauri-bloom/issues/65) | Surface locally uploaded checkpoints as selectable models in the browser playground | No | Yes |

See [open issues](https://github.com/InterstellarNerd8760/centauri-bloom/issues) for the full list. New contributors are welcome — read [CONTRIBUTING.md](CONTRIBUTING.md) first, then pick an issue.

## Train Bloom

**Choose the workflow before launching a notebook.** The [training paths guide](docs/training-paths.md) explains the current 0.4 corpus-to-training pipeline, Chat fine-tuning, math data, and the older model workflows. The [training workspace](training/README.md) lists the runnable notebooks by workflow.

- **Build the expanded 0.4 corpus:** open [the shard-builder notebook](training/pretraining/kaggle/bloom-100m-shard-builder.ipynb), set `MIX = "s5"`, and save the generated tokenizer, shards, and manifest as a Kaggle Dataset. This mix includes filtered English Wikipedia and YouTube-Commons transcripts, alongside FineWeb-Edu, Cosmopedia, FineMath, Stack Exchange, generated arithmetic, and TinyStories.
- **Train or resume Bloom (primary contributor entrypoint):** open [the universal Kaggle session notebook](notebooks/train.ipynb) (`notebooks/train.ipynb`). Configure your model (`0.4`, `0.3`, or custom), session mode (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch), duration, shard dataset/data-switch policy, tokens, live telemetry, and explicit authorization right in Cell 1. It streams live telemetry to [the training monitor](https://westonrosch.com/projects/centauri-bloom/training/) when enabled and opens a Hugging Face pull request when finished. Coordinate with the maintainer before starting or resuming an active 0.4 session. (For historical single-session notebooks, see [bloom-100m-pretrain.ipynb](training/pretraining/kaggle/bloom-100m-pretrain.ipynb) and [bloom-200m-04-s6-resume.ipynb](training/pretraining/kaggle/bloom-200m-04-s6-resume.ipynb).)
- **Fine-tune Chat 0.3:** use [post-SFT](training/post-training/sft/bloom-post-sft.ipynb), then optionally [post-RL](training/post-training/rl/bloom-post-rl.ipynb). The SFT instruction mixture includes GSM8K training examples; it is not a separate math-only notebook.
- **Train/continue 0.1 or 0.2:** use the [unified trainer](training/legacy/bloom-trainer.ipynb). It does not train the 0.3/0.4 architectures.

Do not start a second run against an active 0.4 session. Do not edit generated Kaggle notebooks directly: update `training/pretraining/kaggle/build_notebooks.py` and regenerate them.

## Project resources

GitHub is the canonical home for project documentation, source code, technical decisions and issues.

- [Bloom Hub](web/) — browser chat app and local development instructions.
- [Design system](DESIGN.md) — shared visual standards for Bloom websites and tools.
- [Architecture](docs/architecture.md) — model and collaborative training protocol.
- [Roadmap](docs/roadmap.md) — development milestones.
- [Repository map](docs/repository-map.md) — where code, data, experiments, and applications live.
- [Training paths](docs/training-paths.md) — which corpus builder, pretraining, SFT, RL, or recovery workflow to use.
- [Training workspace](training/README.md) — canonical notebook index, organized by workflow.
- [Post-training plan](docs/post-training.md) — design notes for supervised fine-tuning and response-level RL.
- [Training guide](docs/training.md) — saved baseline, CPU/CUDA and continuation.
- [Text dataset and tokenizer](docs/text-dataset.md) — offline example, corpus reconstruction and checkpoint metadata.
- [Governance](GOVERNANCE.md) and [contributing](CONTRIBUTING.md) — community workflow.
- [Community model website](https://mironox.de/Bloom) and [Tiny GPT Trainer](https://mironox.de/Bloom/Training) — independent experimental tools, not verified official releases.
- [Hugging Face](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.1) — canonical experimental checkpoint storage; candidate PRs require review.

### Community experiments

The Tiny GPT Trainer advertises WebGPU training, a 14.9M-parameter byte-level transformer (8 layers, hidden dimension 392, 8 attention heads, context 128 bytes, vocabulary 256), JSON datasets, checkpoint import/export and GGUF export. These are interface-reported specifications, not source-verified results. A mobile training attempt did not complete successfully. The trainer source, exact checkpoint format and inference compatibility need review before integration.

An experimental text-conditioned image checkpoint has also been shared privately. Its training code, dataset provenance, license and outputs need review before any public release. No contributor weights or datasets are published here without permission.

The proposed text baseline in this repository is separate from the browser prototype until architecture and checkpoint compatibility have been demonstrated. Cloud continuation training is available through the unified Colab notebook.

## Quick start

Python 3.11 recommended. Use a virtual environment and authorized hardware.

```sh
git clone https://github.com/InterstellarNerd8760/centauri-bloom.git
cd centauri-bloom
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip install -r bloom-100m/requirements.txt   # required for 0.3/0.4 pretraining, shards, and bloom-100m tests
python -m pytest
python -m bloom.smoke
```

On Windows activate using the PowerShell script in the virtual environment's Scripts directory. The smoke test is CPU-only, uses synthetic data, and does not upload results.

Run the text pipeline offline from the repository root with the bundled fixture:

```sh
python -m bloom.dataset build tests/fixtures/text/sources.json runs/text-fixture
python -m bloom.dataset verify runs/text-fixture
python -m bloom.text_smoke runs/text-fixture
```

For the initial English corpus and its redistribution terms, see the [dataset card](datasets/public-domain-v1/README.md).

## Roadmap

1. Review the tiny causal transformer and tokenizer baseline.
2. Apply the approved code license; review dataset and weight licenses and document data provenance.
3. Establish a reproducible single-worker baseline.
4. Train two workers from the same checkpoint on disjoint data; validate their updates and compare aggregation with the baseline.
5. Publish results, checkpoint formats and a volunteer notebook. Scale only after measuring reliability and available compute.

See [architecture](docs/architecture.md), [governance](GOVERNANCE.md), and [roadmap](docs/roadmap.md). Use public issues and reviewed pull requests; do not share secrets or private data. Discord is for project discussion, not submission of executable artifacts.
