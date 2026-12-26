import json
from tests.pretrain.conftest import ROOT
from bloom.pretrain import arithmetic as A


def test_locked_eval_parsed_and_excluded():
    items = [i for i in json.loads(A.LOCKED_EVAL.read_text())["items"]
             if i["task"] == "exact-number"]
    assert len(items) == 205                      # 5 numeric probes + 200 held-out items
    locked = A.locked_pairs()
    for it in items:
        assert A.parse_item(it["prompt"]) in locked
    n = 0
    for p in A.generate(30000, seed=11):
        assert (p["op"], p["a"], p["b"]) not in locked
        assert A.check(p), p
        n += 1
    assert n == 30000


def test_locked_items_really_get_skipped():
    import random
    locked = A.locked_pairs()
    # force the generator onto a locked pair: it must resample
    excluded = set(locked)
    rng = random.Random(0)
    for _ in range(2000):
        p = A.make_problem(rng, excluded, max_digits=2)
        assert (p["op"], p["a"], p["b"]) not in excluded
