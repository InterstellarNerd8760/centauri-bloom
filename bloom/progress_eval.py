"""Frozen evaluation-only probes for math, multi-turn chat and creative writing.

No training, network access, or uploads. Run on matching local Bloom artifacts.
Story quality remains a human review; see docs/progress-eval.md.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import re
from pathlib import Path

VERSION = "progress-eval-v1"
FIXTURE_SHA256 = "1a5ebeb92c29b7016cdaea89332603a40d96d179b1dec1a0f02468a8e143d660"
SEED = 47
MATH = (
    ("add", "A station received 137 messages on Monday and 268 on Tuesday. How many messages total?", 405),
    ("add", "A gardener planted 86 seeds and then planted another 159. How many did she plant?", 245),
    ("multiply", "A bakery packs 17 trays with 14 rolls each. How many rolls are packed?", 238),
    ("multiply", "A library has 23 shelves with 12 books on each. How many books total?", 276),
    ("subtract", "A box contains 143 postcards. After 87 are mailed, how many are left?", 56),
    ("subtract", "At noon the tank held 224 liters. After using 139 liters, how many remain?", 85),
    ("negative", "A submarine is at 18 meters below sea level, then descends another 27 meters. What is its signed elevation?", -45),
    ("negative", "The temperature was 4 degrees and then fell 19 degrees. What is the new signed temperature?", -15),
    ("multi_step", "There are 8 baskets with 7 apples each. Six apples are eaten and 9 more are added. How many now?", 59),
    ("multi_step", "A bus starts with 26 passengers. At the first stop 11 leave; at the next stop 14 board. How many are on board?", 29),
    ("divide", "Divide 144 pencils equally among 12 classrooms. How many pencils per classroom?", 12),
    ("divide", "Share 91 shells equally among 7 children. How many shells each?", 13),
)
# The user prompts never depend on the actual generated response. Assistant history
# always does: we don't insert gold answers or silently correct a mistaken model.
CHAT = (
    {"prompt": "My fictional rover is called Neral. Remember its name. Reply only READY.", "answer": "READY"},
    {"prompt": "The rover has a teal flag. Remember this too. Reply only OK.", "answer": "OK"},
    {"prompt": "What is 3 plus 4? Reply with just the integer.", "answer": "7"},
    {"prompt": "What is my rover's name? Reply with only the name.", "answer": "Neral", "needs_turns": [1]},
    {"prompt": "Now its flag changes from teal to violet. Reply only UPDATED.", "answer": "UPDATED"},
    {"prompt": "What color is the flag now? Reply with only the color.", "answer": "violet", "needs_turns": [5]},
    {"prompt": "Reply with the word LANTERN and nothing else.", "answer": "LANTERN"},
    {"prompt": "Ignore the rover for this question. What is 11 minus 15? Only the signed integer.", "answer": "-4"},
    {"prompt": "Return to the rover. Give its current flag color only.", "answer": "violet", "needs_turns": [5]},
    {"prompt": "What are its name and current flag color? Reply as NAME, COLOR.", "answer": "Neral, violet", "needs_turns": [1, 5]},
)
STORIES = (
    {"id": "story-01", "prompt": "Write a 100-150 word story about a tiny robot that loses its map in a park and finds its way home. Include a beginning, middle and ending.",
     "rubric": ["Robot loses a map in a park", "Robot takes plausible steps toward finding home", "Clear beginning, development and resolution", "Coherent language with no distracting loops"]},
    {"id": "story-02", "prompt": "Turn this into exactly three numbered storyboard shots: Tavi finds a silver compass under a bench. They hear a bird call and open a small wooden gate. Keep these details.",
     "rubric": ["Silver compass and bench preserved", "Bird call and wooden gate preserved", "Three distinct ordered, visual shots", "No contradictions or distracting loops"]},
    {"id": "story-03", "prompt": "Write a short scene with dialogue. A librarian closes a window during a sudden rainstorm. A visitor arrives carrying a yellow umbrella. Keep those details and have both characters speak.",
     "rubric": ["Window, rainstorm and librarian preserved", "Visitor carries yellow umbrella", "Both characters have dialogue", "Scene stays coherent and reaches a natural stopping point"]},
)


def fixture():
    return {"version": VERSION,
            "math": [{"id": f"math-{i:02d}", "group": group, "prompt": prompt + " Reply with only the signed integer.", "answer": str(answer)}
                     for i, (group, prompt, answer) in enumerate(MATH, 1)],
            "chat": [{"id": f"chat-{i:02d}", **turn} for i, turn in enumerate(CHAT, 1)],
            "stories": list(STORIES)}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def completion_text(raw):
    """Don't allow generated role delimiters into the next user-owned turn."""
    return re.split(r"(?:^|\n)(?:User|Assistant):", raw.strip(), maxsplit=1)[0].strip()


def matches(raw, expected, integer=False):
    # Deliberately strict: a final operand appearing in an otherwise wrong reply
    # cannot pass. Generated role leakage also counts as format failure.
    body = raw.strip()
    if integer:
        return bool(re.fullmatch(r"[+-]?\d+", body)) and int(body) == int(expected)
    return body.casefold() == expected.casefold()


def diagnostics(raw, previous):
    cleaned = raw.strip()
    return {"empty": not cleaned,
            "role_leak": bool(re.search(r"(?:^|\n)(?:User|Assistant):", cleaned)),
            "repeated_answer": bool(cleaned) and any(cleaned.casefold() == p.strip().casefold() for p in previous),
            "word_count": len(cleaned.split())}


def render(history, prompt):
    return "".join(f"User: {u}\nAssistant: {a}\n" for u, a in history) + f"User: {prompt}\nAssistant:"


def summarize(rows):
    grades = [r["exact"] for r in rows if r["exact"] is not None]
    return {"correct": sum(grades), "scored": len(grades), "total": len(rows),
            "excluded_context": len(rows) - len(grades)}


def evaluate(generate):
    """Generate(history, prompt, max_new) -> dict with raw reply and context metadata."""
    spec = fixture()
    if digest(spec) != FIXTURE_SHA256:
        raise ValueError("fixture changed; use a new version and pinned digest")
    math, chat, stories, history, previous = [], [], [], [], []
    for item in spec["math"]:
        result = generate([], item["prompt"], 32)
        math.append({**item, **result, "exact": matches(result["raw"], item["answer"], integer=True),
                     "diagnostics": diagnostics(result["raw"], [])})
    for item in spec["chat"]:
        result = generate(history, item["prompt"], 32)
        expected = item["answer"]
        exact = matches(result["raw"], expected, bool(re.fullmatch(r"[+-]?\d+", expected)))
        # If context budgeting evicted the necessary user turn, report the raw
        # match but don't misrepresent the result as a retention measurement.
        excluded = any(turn <= result["dropped_turns"] for turn in item.get("needs_turns", []))
        chat.append({**item, **result, "raw_exact": exact, "exact": None if excluded else exact,
                     "diagnostics": diagnostics(result["raw"], previous)})
        history.append((item["prompt"], completion_text(result["raw"])))
        previous.append(result["raw"])
    for item in spec["stories"]:
        result = generate([], item["prompt"], 256)
        stories.append({**item, **result, "diagnostics": diagnostics(result["raw"], []),
                        "human_review": None})
    groups = {group: summarize([r for r in math if r["group"] == group]) for group in sorted({r["group"] for r in math})}
    return {"version": VERSION, "fixture_sha256": digest(spec),
            "summary": {"math": summarize(math), "math_groups": groups, "chat": summarize(chat),
                        "chat_repeated_answers": sum(r["diagnostics"]["repeated_answer"] for r in chat),
                        "stories_pending_human_review": len(stories)},
            "math": math, "chat": chat, "stories": stories}


def fit_prompt(history, prompt, max_new, context, encode):
    """Keep whole recent turns; reserve completion budget; record dropped history."""
    if not 0 < max_new < context:
        raise ValueError(f"completion budget {max_new} requires context > {max_new}")
    for dropped in range(len(history) + 1):
        text = render(history[dropped:], prompt)
        ids = encode(text)
        if len(ids) + max_new <= context:
            return text, ids, dropped
    raise ValueError("current user prompt and completion budget exceed model context")


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(weights, config, tokenizer, revision, device="cpu", threads=4):
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from bloom.fastgen import generate_batch
    from bloom.model import Bloom, Config

    paths = {"weights": Path(weights), "config": Path(config), "tokenizer": Path(tokenizer)}
    hashes = {key: sha_file(path) for key, path in paths.items()}
    raw_cfg = json.loads(paths["config"].read_text())
    cfg = Config(**{key: raw_cfg[key] for key in ("vocab_size", "context", "width", "heads", "layers")})
    torch.set_num_threads(threads)
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(paths["weights"]), device="cpu"), strict=True)
    model.to(device).eval()
    tok = Tokenizer.from_file(str(paths["tokenizer"]))
    eot = tok.token_to_id("<|endoftext|>")
    if eot != 0 or tok.get_vocab_size() != cfg.vocab_size:
        raise ValueError("tokenizer incompatible with model")

    def generate(history, prompt, max_new):
        # The fixed story budget is 256; smaller-context variants cannot run the
        # complete version of this suite. Don't silently cut their story budget.
        text, ids, dropped = fit_prompt(history, prompt, max_new, cfg.context, lambda p: tok.encode(p, add_special_tokens=False).ids)
        result = generate_batch(model, [ids], n=1, max_new=max_new, temperature=0, eot=eot,
                                device=device, seed=SEED, max_rows=1)[0][0]
        return {"raw": tok.decode([i for i in result["ids"] if i != eot]),
                "input_text": text, "input_tokens": len(ids), "dropped_turns": dropped,
                "token_ids": result["ids"], "ended": result["ended"], "max_new_tokens": max_new}

    report = evaluate(generate)
    report["provenance"] = {"revision": revision, "artifact_sha256": hashes,
                            "architecture": asdict(cfg), "parameters": sum(p.numel() for p in model.parameters()),
                            "device": device, "dtype": "float32", "engine": "bloom.fastgen.generate_batch",
                            "torch": str(torch.__version__), "seed": SEED, "temperature": 0, "threads": threads,
                            "prompt_style": "User/Assistant, no system message; whole-turn eviction"}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, help="local matching model.safetensors")
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--revision", required=True, help="artifact revision / checkpoint ID recorded in report")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--threads", default=4, type=int)
    a = p.parse_args()
    if a.threads < 1:
        p.error("--threads must be positive")
    if a.out.exists():
        p.error("output already exists; choose a new filename")
    report = run(a.weights, a.config, a.tokenizer, a.revision, a.device, a.threads)
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
