# Repository map

This page explains where things live. It describes the current repository layout; it does not imply that every older experiment is a recommended starting point.

## Start with the task

| If you want to… | Start here |
|---|---|
| Understand which training notebook to run | [Training paths](training-paths.md) and [notebook index](../training/README.md) |
| Build the large pretraining corpus (including Wikipedia + YouTube-Commons) | [Shard-builder notebook](../training/pretraining/kaggle/bloom-100m-shard-builder.ipynb), with `MIX = "s5"` |
| Run or resume 0.3/0.4 pretraining | [Kaggle pretraining notebook](../training/pretraining/kaggle/bloom-100m-pretrain.ipynb) |
| Fine-tune 0.3 for Chat | [SFT notebook](../training/post-training/sft/bloom-post-sft.ipynb) |
| Apply response-level RL to a Chat candidate | [RL notebook](../training/post-training/rl/bloom-post-rl.ipynb) |
| Continue or fine-tune the older 14M/50M models | [Unified trainer](../training/legacy/bloom-trainer.ipynb) |
| Contribute docs, tests, dataset audits, or evaluation | [Contributing guide](../CONTRIBUTING.md) and [open issues](https://github.com/InterstellarNerd8760/centauri-bloom/issues) |

## Current top-level layout

```text
centauri-bloom/
├── bloom/                 # Original shared trainer and utilities; 0.1/0.2 lineage
├── bloom-100m/            # Separate pretraining implementation for 0.3/0.4
│   ├── bloom100m/         # Model, data sources, shard builder, trainer, eval, export
│   ├── configs/           # 0.3 pretraining config
│   ├── kaggle/            # Legacy path marker; notebooks moved to training/
│   ├── samples/           # Small licensed samples for tests
│   └── tests/             # Tests for this separate implementation
├── configs/               # Shared/legacy and post-training model configs
├── data/                  # Contributor-provided instruction data
├── datasets/              # Dataset manifests, source locks, and evaluation sets
├── docs/                  # Architecture, training, release, evaluation, and project docs
├── experiments/           # Recorded experiment artifacts and diagnostics
├── hf/                    # Hugging Face model cards and release metadata
├── training/              # Canonical pretraining, post-training, legacy, and support notebooks
├── notebooks/             # Compatibility pointer to training/README.md
├── tests/                 # Repository-wide tests and baseline fixtures
├── web/                   # Bloom Hub browser application
└── .github/               # CI, issue templates, and pull-request templates
```

## Why there are two training codebases

- `bloom/` is the original package. It supports the small baseline and the 0.1/0.2 training lineage. The unified trainer notebook uses it. The 0.3 Chat post-training notebooks also use its compatible 98M model path.
- `bloom-100m/` is a separate, self-contained implementation. Despite its historical directory name, it supports the 98.4M Text 0.3 architecture and the 197.7M Text 0.4 architecture. Its package is named `bloom100m`.

Do not rename either directory casually. Imports, notebook setup cells, generated notebooks, tests, and hosted notebook paths refer to these locations.

## Data is not all interchangeable

- `bloom-100m/bloom100m/sources.py` defines the 0.3 `s4` and expanded 0.4 `s5` pretraining mixtures.
- `bloom-100m/samples/` contains small test samples, not the full pretraining corpus.
- `data/jaron-instruct/` contains instruction-tuning data; it is not the base text corpus.
- `datasets/` contains versioned manifests and evaluation data.
- The shard-builder notebook downloads/filters upstream datasets and creates the actual tokenized training shards. The resulting multi-gigabyte shard dataset is an external Kaggle dataset, not committed to Git.

## Reorganization policy

The runnable notebooks have been moved into `training/`, grouped by workflow. The Python packages remain at `bloom/` and `bloom-100m/` for now because their import paths are consumed by notebook setup and packaging. `notebooks/README.md` and `bloom-100m/kaggle/README.md` are compatibility pointers; new links should use `training/`.
