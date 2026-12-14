"""Generated arithmetic practice text for pretraining, written out digit by digit.

Every (operation, operands) pair that appears in the locked RFT eval
(centauri-bloom datasets/rft-eval-v1/locked-eval.json, 10 probes + 200 items) is
excluded, in either operand order for + and x, so the eval stays clean.
"""
import json
import random
import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
# In the centauri-bloom repo this folder sits next to datasets/; the box copy keeps its own copy.
LOCKED_EVAL = next((p for p in (_HERE.parent / "datasets" / "rft-eval-v1" / "locked-eval.json",
                                _HERE / "data" / "locked-eval.json") if p.is_file()),
                   _HERE.parent / "datasets" / "rft-eval-v1" / "locked-eval.json")

_OPS = (("add", r"\bplus\b|\badd|\bsum\b|\+"), ("sub", r"\bminus\b|\bsubtract|take away|-"),
        ("mul", r"\btimes\b|\bmultipl|\bproduct\b|\bx\b|\*"), ("div", r"\bdivid|/"))
_APPLY = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
          "mul": lambda a, b: a * b, "div": lambda a, b: a // b}


def parse_item(prompt):
    """Return (op, a, b) as used for exclusion, or None."""
    p = prompt.lower()
    nums = [int(x) for x in re.findall(r"\d+", p)]
    if len(nums) != 2:
        return None
    a, b = nums
    for op, pat in _OPS:
        if re.search(pat, p):
            if op == "sub" and p.startswith("subtract"):
                a, b = b, a          # "Subtract 15 from 40" means 40 - 15
            if op == "div" and "into" in p:
                a, b = b, a
            return op, a, b
    return None


def locked_pairs(path=LOCKED_EVAL):
    items = json.loads(Path(path).read_text())["items"]
    out = set()
    for it in items:
        if it.get("task") != "exact-number":
            continue
        k = parse_item(it["prompt"])
        if k is None or str(_APPLY[k[0]](k[1], k[2])) != str(it["answer"]):
            raise ValueError("cannot parse locked eval prompt: " + it["prompt"])
        op, a, b = k
        out.add((op, a, b))
        if op in ("add", "mul"):
            out.add((op, b, a))
    return out


def _column_add(a, b):
    xs, ys = str(a)[::-1], str(b)[::-1]
    carry, lines, digits = 0, [], []
    for i in range(max(len(xs), len(ys))):
        x = int(xs[i]) if i < len(xs) else 0
        y = int(ys[i]) if i < len(ys) else 0
        s = x + y + carry
        place = ["ones", "tens", "hundreds", "thousands", "ten-thousands"][min(i, 4)]
        note = f" plus carry {carry}" if carry else ""
        lines.append(f"{place}: {x} + {y}{note} = {s}, write {s % 10}" + (", carry 1" if s >= 10 else ""))
        carry = s // 10
        digits.append(str(s % 10))
    if carry:
        lines.append(f"final carry: write {carry}")
        digits.append(str(carry))
    return lines, int("".join(reversed(digits)))


def _column_sub(a, b):
    xs, ys = str(a)[::-1], str(b)[::-1]
    borrow, lines, digits = 0, [], []
    for i in range(len(xs)):
        x = int(xs[i]) - borrow
        y = int(ys[i]) if i < len(ys) else 0
        place = ["ones", "tens", "hundreds", "thousands", "ten-thousands"][min(i, 4)]
        if x < y:
            lines.append(f"{place}: {x} is less than {y}, borrow: {x + 10} - {y} = {x + 10 - y}")
            digits.append(str(x + 10 - y)); borrow = 1
        else:
            lines.append(f"{place}: {x} - {y} = {x - y}")
            digits.append(str(x - y)); borrow = 0
    return lines, int("".join(reversed(digits)))


def _mul_steps(a, b):
    lines, total = [], 0
    for i, d in enumerate(reversed(str(b))):
        part = a * int(d) * 10 ** i
        lines.append(f"{a} x {d}{'0' * i} = {part}")
        total += part
    if len(str(b)) > 1:
        lines.append("add the parts: " + " + ".join(str(a * int(d) * 10 ** i)
                                                     for i, d in enumerate(reversed(str(b)))) + f" = {total}")
    return lines, total


QUESTION = {
    "add": ["What is {a} plus {b}?", "Add {a} and {b}.", "{a} + {b} = ?", "Find the sum of {a} and {b}."],
    "sub": ["What is {a} minus {b}?", "Subtract {b} from {a}.", "{a} - {b} = ?", "Take {b} away from {a}."],
    "mul": ["What is {a} times {b}?", "Multiply {a} by {b}.", "{a} x {b} = ?", "Find the product of {a} and {b}."],
    "div": ["What is {a} divided by {b}?", "Divide {a} by {b}.", "{a} / {b} = ?"],
}


def make_problem(rng, excluded, max_digits=4):
    while True:
        op = rng.choice(["add", "add", "sub", "sub", "mul", "mul", "div"])
        da, db = rng.randint(1, max_digits), rng.randint(1, max_digits)
        a, b = rng.randint(10 ** (da - 1), 10 ** da - 1), rng.randint(10 ** (db - 1), 10 ** db - 1)
        if op == "sub" and b > a:
            a, b = b, a
        if op == "mul":
            b = rng.randint(1, 99) if b > 99 else b      # keep long multiplication short
        if op == "div":
            b = rng.randint(2, 12); q = rng.randint(1, 999); a = b * q
        if (op, a, b) in excluded:
            continue
        q = rng.choice(QUESTION[op]).format(a=a, b=b)
        if op == "add":
            steps, ans = _column_add(a, b)
        elif op == "sub":
            steps, ans = _column_sub(a, b)
        elif op == "mul":
            steps, ans = _mul_steps(a, b)
        else:
            steps, ans = [f"{b} x {a // b} = {a}, so {a} / {b} = {a // b}"], a // b
        style = rng.random()
        if style < 0.35:                          # short answer, like a chat reply
            text = f"{q}\n{ans}"
        else:
            text = f"{q}\n" + "\n".join(steps) + f"\nSo the answer is {ans}."
        return {"op": op, "a": a, "b": b, "answer": ans, "text": text}


def generate(n, seed=0, excluded=None):
    rng = random.Random(seed)
    excluded = locked_pairs() if excluded is None else excluded
    for _ in range(n):
        yield make_problem(rng, excluded)


def check(problem):
    op, a, b, ans = problem["op"], problem["a"], problem["b"], problem["answer"]
    want = {"add": a + b, "sub": a - b, "mul": a * b, "div": a // b}[op]
    return ans == want and problem["text"].rstrip(".").endswith(str(ans))
