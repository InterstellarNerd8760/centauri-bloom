---
name: Training run proposal
about: Propose a bounded training experiment (requires GPU)
title: "[TRAIN] "
labels: ["help wanted", "gpu required"]
assignees: ""
---

## Goal
Briefly describe what you want to train and why.

## Hardware
- Provider (Kaggle / Colab / local GPU / other):
- GPU type and count:
- Estimated GPU hours:

## Parent checkpoint
- Repository:
- Revision (commit SHA or HF discussion link):
- Cumulative tokens (if known):

## Dataset
- Recipe (e.g. Instruct mix v2, FineWeb-Edu + literature + TinyStories):
- Step budget:
- Jaron data (if any): the cleaned v2 is open-sourced in `data/jaron-instruct/` (see its README; no SPDX license recorded yet)

## Steps
1. Comment here before starting, with hardware, planned shard, token/step budget, and parent revision.
2. Run from the latest agreed parent checkpoint.
3. Submit a review-only HF PR (never `main`).
4. Comment here with the HF PR link, metrics, and hardware notes.

## Acceptance criteria
- [ ] Run announced before starting
- [ ] Parent pinned to commit SHA
- [ ] Review-only HF PR open
- [ ] `metrics.json` and `evaluation.json` included
- [ ] PR not self-merged
