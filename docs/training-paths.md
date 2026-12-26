# Training paths

Use this page to select the right workflow. The full notebook inventory and run settings are in [training/README.md](../training/README.md).

## Pretraining data: Session 5 versus the next corpus

The large text corpus is assembled by a notebook; it is not a single committed corpus file.

```text
Upstream Hugging Face datasets
        │
        ▼
bloom-100m-shard-builder.ipynb
  MIX = "s5"
        │
        ├── FineWeb-Edu
        ├── English Wikipedia (filtered)
        ├── Cosmopedia
        ├── FineMath
        ├── YouTube-Commons transcripts
        ├── Stack Exchange Q&A
        ├── generated arithmetic
        └── TinyStories
        │
        ▼
Kaggle output: tokenizer + shards + manifest
        │  save as a Kaggle Dataset
        ▼
bloom-100m-pretrain.ipynb
  MODEL_SIZE = "0.4"
  attach shard dataset; set SESSION/resume inputs
        │
        ▼
resumable training checkpoint + evals + export artifacts
```

The `s5` mixture is defined in [sources.py](../bloom-100m/bloom100m/sources.py) and was used for Session 5. Its planned token shares were: FineWeb-Edu 62%, Wikipedia 12%, Cosmopedia 7%, FineMath 7%, YouTube-Commons 4.5%, Stack Exchange 4%, generated arithmetic 2.5%, and TinyStories 1%. These are recipe targets, not proof of the realized proportions in a particular run.

**Do not rebuild `s5` just to start another session.** It is the Session 5 recipe. The shard builder's default is `MIX = "s4"`; `s5` must be selected explicitly. Its default `TOTAL_TRAIN_TOKENS` is 2.0 billion, so a 12% Wikipedia share is about 240 million token slots—not a complete pass over Wikipedia. Although the source points to the full November 2023 English Wikipedia snapshot, the filter removes stubs, lists, and disambiguation pages, and the token budget limits how much is actually written. YouTube-Commons is licensed educational/lecture transcripts, not comments.

**To train (primary contributor entrypoint):** use the [universal Kaggle session notebook](../notebooks/train.ipynb) (`notebooks/train.ipynb`). Configure model preset (`"0.4"`, `"0.3"`, or `"custom"`), session mode (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch), duration, shard dataset/data-switch policy, tokens, live telemetry, and explicit authorization right in Cell 1, then run Cells 2–4. Check the live training monitor and coordinate with the maintainer before starting another session. Do not interrupt or duplicate an active 0.4 run.

**Local `bloom100m.build_data --mix s5` caveat (downloads & RAM):** when running `python -m bloom100m.build_data --mix s5 ...` locally, *any* source in `s5` that is not overridden with `--local name=path` will stream/download from Hugging Face (for example, `youtube-commons` can pull large parquet files and spike RAM above 10 GB). For offline or low-RAM local smoke tests, override every non-generated `s5` source with `--local` (`arithmetic` is generated locally):

```sh
python -m bloom100m.build_data --mix s5 --out /tmp/s5-smoke --total-train-tokens 50000 --val-tokens 5000 --min-frequency 1 \
  --local fineweb-edu=samples/fineweb.jsonl --local wikipedia=samples/wiki.jsonl \
  --local cosmopedia-v2=samples/cosmo.jsonl --local finemath=samples/math.jsonl \
  --local youtube-commons=samples/yt.jsonl --local stackexchange=samples/se.jsonl \
  --local tinystories=samples/ts.jsonl
```

## Chat and math fine-tuning

There is not currently a separate, dedicated 0.4 math-fine-tuning notebook.

- [Bloom Post-SFT](../training/post-training/sft/bloom-post-sft.ipynb) turns a 0.3 Text checkpoint into a Chat candidate. Its Instruct mix v2 includes cleaned Jaron instructions, Dolly, OASST1, and GSM8K training examples. GSM8K is the math component of the mixed instruction set; this is not a math-only fine-tune.
- [Bloom Post-RL](../training/post-training/rl/bloom-post-rl.ipynb) starts from an SFT Chat candidate and applies response-level, rule-based rewards. Its checks include arithmetic and other verifiable tasks. It is not base-model pretraining.
- [Unified trainer](../training/legacy/bloom-trainer.ipynb) is the older 0.1/0.2 workflow. It has instruction-tuning and arithmetic-related options, but it is not the current 0.3/0.4 pretraining path.

Keep pretraining, supervised fine-tuning (SFT), and response-level RL separate: they start from different checkpoints, use different data, and produce different model variants.

## Notebook roles at a glance

| Notebook | Role | Model line |
|---|---|---|
| `bloom-100m-shard-builder.ipynb` | Download/filter corpus, train/reuse tokenizer, write shards + manifest | 0.3/0.4 |
| `notebooks/train.ipynb` | **Primary universal contributor notebook:** configure any model/session in Cell 1, auto-resume HF latest, live telemetry, HF PR upload | 0.3/0.4/custom |
| `bloom-100m-pretrain.ipynb` | Classic Kaggle-output-chained pretraining notebook | 0.3/0.4 |
| `bloom-200m-04-s6-resume.ipynb` | Historical Session 6 resume notebook (superseded for general use by `notebooks/train.ipynb`) | 0.4 |
| `bloom-100m-speed-test.ipynb` | Measure accelerator throughput, memory, and resume behavior | 0.3/0.4 |
| `bloom-post-sft.ipynb` | Instruction/chat supervised fine-tuning | 0.3 |
| `bloom-post-rl.ipynb` | Response-level reinforcement-learning experiment | 0.3 |
| `bloom-trainer.ipynb` | Unified legacy training/continuation workflow | 0.1/0.2 |
| `bloom-upload-recovery.ipynb` | Recover completed upload/export without retraining | 0.1/0.2 |
| Other notebooks in `training/legacy/` | Historical experiments and contributor smoke test | Legacy |

## Important operational rules

1. Do not assume a notebook is current because it is still in Git. Check this index and the notebook's pinned repository revision.
2. The generated Kaggle notebooks under `training/pretraining/kaggle/` are generated by `training/pretraining/kaggle/build_notebooks.py`. Edit the generator and regenerate; do not hand-edit generated notebooks unless the generator is updated too.
3. Save large shards and resumable checkpoints as versioned Kaggle datasets/outputs. Git is for code, manifests, small samples, and documentation—not multi-gigabyte run state.
4. Record the exact Git commit, dataset manifest/hash, model config, session number, and parent checkpoint for every run.
5. Candidate model uploads open Hugging Face pull requests. Review and merge them deliberately; do not treat a successful upload as a release.
