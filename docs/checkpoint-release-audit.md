# Hugging Face checkpoint release audit

This document records a point-in-time audit of the public Hugging Face
repositories named in issue #12. It is a readiness review, not a publication
or OSAID conformance claim. Review candidate and accepted revisions before any
official release; do not publish private data, credentials, or unreviewed
artifacts.

Audit date: 2026-12-18 (public HF API and public repo files only). No private
logs, credentials, or non-public candidate artifacts were inspected.

## Scope

| Repo | Requested | Main revision (audited) | Release status |
|---|---|---|---|
| `Centauri-Bloom/Bloom-Text-0.1` | Text-0.1 | `71c6df56f776e75eb13e7c50aa86be69c44f1e12` | Experimental candidate checkpoint on main; not release-ready as an official/OSAID release |
| `Centauri-Bloom/Bloom-Text-0.2` | Text-0.2 | `b6e16cc8ce462326bf4ce4446dfc2f8941bdcb73` | Placeholder only; no accepted model artifacts on main |
| `Centauri-Bloom/Bloom-Chat-0.2` | Chat-0.2 | `7b86680989b8a40881e4e4872824400ec4e396f4` | Experimental artifacts on main; model card/review incomplete |

Related HF activity observed during audit (not fully audited): `Bloom-Text-0.3`
and local `hf/upload_chat0*.py` scripts exist in this repo, but they were not
part of the issue #12 request.

## Checklist (per repo)

| Check | Text-0.1 (main) | Text-0.2 (main) | Chat-0.2 (main) |
|---|---|---|---|
| Repo/model card present | Yes (`README.md`) | Minimal (`README.md`, license only) | Minimal (`README.md`, license only) |
| License metadata | `apache-2.0` | `apache-2.0` | `apache-2.0` |
| SafeTensors weights | Yes (`model.safetensors`, 68,550,160 bytes, LFS) | Missing | Yes (`model.safetensors`, 240,212,408 bytes, LFS) |
| Config | Yes (`config.json`) | Missing | Yes (`config.json`) |
| Tokenizer | Yes (`tokenizer.json`) | Missing | Yes (`tokenizer.json`) |
| Metrics | Yes (`metrics.json`) | Missing | Yes (`metrics.json`) |
| Evaluation | Yes (`evaluation.json`) | Missing | Yes (`evaluation.json`) |
| Data provenance | Yes (`data-provenance.json`) | Missing | Yes (`data-provenance.json`) |
| Checksums / digests | Weight SHA-256 recorded in `metrics.json` and matches LFS oid; config SHA-256 in metrics. No standalone checksums manifest. | Missing | Weight SHA-256 recorded in `metrics.json` and matches LFS oid; config/provenance/eval hashes in metrics. No standalone checksums manifest. |
| Source commit recorded | Not recorded in HF artifacts; README links notebook path but not an immutable commit. | N/A | Not recorded in HF artifacts. |
| Training/evaluation logs | Summary JSON only; no raw training logs. | Missing | Summary JSON/yield fields only; no raw training logs. |
| GGUF export | `bloom-f32.gguf` present (PR #14 merged). Exporter exists (`bloom/gguf_export.py`) but no recorded llama.cpp tokenization/logit verification for this artifact. | Not applicable (no accepted weights) | `bloom-f32.gguf` present. No recorded llama.cpp tokenization/logit verification for this artifact. |
| Candidate/accepted revision review | 14 merged PRs visible; main contains accepted artifacts. | 7 open PRs, 0 merged; candidates not audited here. | 2 merged PRs, 4 open PRs visible; main contains accepted artifacts. Open PRs not audited here. |
| Private data / credentials | No secrets observed in public files; Jaron corpus is referenced by name/provenance only. The cleaned v2 dataset is open-sourced in `data/jaron-instruct/` (added after this audit date). | No artifacts on main. | Provenance references instruction mix including Jaron-derived data; no raw private data/credentials observed in public files. |

## Findings and missing artifacts

### Bloom-Text-0.1

- **Present:** model card, Apache-2.0 metadata, SafeTensors, config, tokenizer,
  metrics, evaluation, data provenance, GGUF.
- **Inconsistencies / gaps:** README describes the original 3,000-step Colab T4
  TinyStories/public-domain baseline, but current `metrics.json` on main
  describes a later Jaron instruction-tuning continuation (`step` 18200,
  `training_track` instruction-tuning, parent revision/weights recorded). The
  model card should be reconciled with the actual merged weights and history.
- **Missing for release readiness:** immutable source commit for the producing
  run, raw training logs or equivalent run record, standalone checksum manifest,
  explicit dataset/license review for every merged continuation, and documented
  GGUF runtime verification (tokenization/logits) before claiming support.
- **OSAID/release policy:** do not label as OSAID-conforming. Apply
  `docs/open-source-ai.md` before any official release.

### Bloom-Text-0.2

- **Present:** placeholder README and Apache-2.0 license metadata only.
- **Missing:** SafeTensors, config, tokenizer, metrics, evaluation, data
  provenance, training/evaluation logs, checksums, source commit, GGUF.
- **Candidates:** 7 open PRs were visible at audit time (pretrain /
  pretrain-continue runs). These are candidates only; they were not merged and
  were not audited for artifact completeness or safety.
- **Release readiness:** not ready. A reviewed candidate must include the
  required artifacts, provenance, hashes, source commit, and OSAID checklist
  review before merge/release.

### Bloom-Chat-0.2

- **Present:** SafeTensors, config, tokenizer, metrics, evaluation, data
  provenance, GGUF on main.
- **Gaps:** README is license-only and does not document the model, data,
  training recipe, evaluation, limitations, or usage. Metrics indicate an RFT
  run with validation-loss regression (`candidate_val_loss` > `parent_val_loss`)
  despite being merged; release notes should explain acceptance criteria.
- **Missing for release readiness:** complete model card, immutable source
  commit, raw training logs, standalone checksum manifest, clear license/PII
  review for the instruction/RFT data mix (including Jaron-derived data
  and third-party dataset terms), and documented GGUF runtime verification.
- **OSAID/release policy:** do not label as OSAID-conforming. Apply
  `docs/open-source-ai.md` before any official release.

## GGUF verification note

`bloom/gguf_export.py` can export an F32 GGUF and checks tensor round-trip
equality against source weights. That is necessary but not sufficient for
release support: a reviewer should also confirm tokenizer behavior and logits
in the target runtime (for example llama.cpp) and record the result.

## Recommended next actions

1. For each candidate PR, attach/verify: `model.safetensors`, `config.json`,
   `tokenizer.json`, `metrics.json`, `evaluation.json`, `data-provenance.json`,
   README/model card, source commit, and artifact hashes.
2. Add a small machine-readable checksums manifest per release (or equivalent
   immutable digest record) and verify it matches LFS/object hashes.
3. Publish training/evaluation logs or an equivalent redacted run record; keep
   secrets and private/raw personal data out of HF repos.
4. Reconcile Text-0.1 model card with merged weights/history; expand Chat-0.2
   README into a real model card.
5. For GGUF, record runtime smoke-test evidence (load, tokenize, generate,
   compare logits on a small prompt set) before marking supported.
6. Require an explicit OSAID 1.0 checklist review (`docs/open-source-ai.md`)
   before labeling any release official/conforming.
