# Progress evaluation v1 (experimental)

This small, public **evaluation-only** suite supplements—not replaces—the locked 205 arithmetic items and validation bits-per-byte. See [#21](https://github.com/InterstellarNerd8760/centauri-bloom/issues/21). It is designed for repeated checkpoint comparisons across the three current priorities: fresh arithmetic/instruction following, context retention over ten turns, and storytelling/scene conversion. Prompts and rubric are versioned in `bloom/progress_eval.py`; the JSON report pins their canonical digest and hashes the local model artifacts.

Keep these probes out of all pretraining, SFT, reinforcement/reward data, and prompt tuning. They are newly authored and checked against the existing locked evaluation prompts; exact absence from external datasets or older training mixtures is not established. Once public, they are regression probes, not a secret benchmark. A new unseen set is needed to substantiate a release-quality claim.

## Run

From the repository root (`python -m pip install -e '.[test]'` in your virtual environment), supply a matched local set of FP32 Bloom weights, config and tokenizer. No network calls, training, uploads or modifications of checkpoints occur. Use an immutable revision or checkpoint identifier and keep the resulting reports separate.

```bash
mkdir -p runs/eval
python -m bloom.progress_eval \
  --weights /path/to/model.safetensors \
  --config /path/to/config.json \
  --tokenizer /path/to/tokenizer.json \
  --revision <pinned-revision-or-step> \
  --out runs/eval/progress-v1.json
```

The suite runs greedy, one completion per prompt, in the existing cached inference engine. It uses a `User: …\nAssistant:` text format, no system message, and fixed response budgets (32 tokens for math/chat, 256 for story). The chat is stateful: only actual replies are carried forward, never gold answers. If adding a turn exceeds the context budget, whole oldest turns are dropped; the report includes the exact text sent, token IDs, end flag, dropped-turn count and raw answer. Retention probes whose required user turn was dropped have `exact: null` (unscored); their raw match and count remain visible. Very small-context checkpoints may not support this full protocol. Compare within identical fixture version, mode and decoding; do not interpret a base-model chat-template miss as a general ability ranking.

## Read results

- **Math:** strict integer-only exact scores, separated by addition, multiplication, subtraction, negative answers, division and multi-step problems. No credit for a matching number in an otherwise wrong answer. This deliberately combines math with instruction following; keep the existing locked arithmetic scores separate.
- **Chat:** exact response checks and explicit context exclusion. Inspect raw completions, role leaks, empty responses and repeated-answer flags. A repetition indicator alone does not establish a pathological loop; inspect content. Report scored/total, not only a percentage.
- **Stories:** three prompts with four-item qualitative rubrics. `human_review: null` means no human judgment has been made, not failure or success. Two reviewers can independently mark each criterion pass/fail with evidence, resolve disagreements, and retain original answers for review. Word counts and role-leak flags are diagnostics only; never use them as a proxy for coherent language. In the 100–150 word task, separately note whether length is within the requested range; a token-budget stop is visible via `ended: false`.

No automatic combined score or release threshold is prescribed. These are a practical first step toward the math, conversation and story milestones; report failures and compare raw answers in context. Do not claim a score for a checkpoint that wasn't actually run.
