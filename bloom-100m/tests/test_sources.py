import json
from conftest import LOCAL
from bloom100m.wiki_filter import keep_article
from bloom100m.sources import BY_NAME, SOURCES, texts, iter_local, se_site, SE_SITES


def test_shares_sum_to_one():
    assert abs(sum(s.share for s in SOURCES) - 1) < 1e-9
    assert {s.name for s in SOURCES} == {"fineweb-edu", "cosmopedia-v2", "finemath", "arithmetic",
                                         "goodwiki", "stackexchange", "tinystories"}


def test_wiki_filter_examples():
    assert keep_article(["Physics", "Thermodynamics"])
    assert keep_article(["Ancient Rome", "Roman Empire"])
    assert not keep_article(["English footballers", "Premier League players"])
    assert not keep_article(["2010 video games", "Science fiction video games"])
    assert not keep_article(["Songs about physics"])            # DROP wins
    assert not keep_article([])
    assert not keep_article(["1990 births", "Living people"])   # no KEEP match


def test_goodwiki_sample_filtered():
    src = BY_NAME["goodwiki"]
    rows = list(iter_local(LOCAL["goodwiki"]))
    kept = list(texts(src, rows))
    assert 0 < len(kept) < len(rows)
    assert all(len(t) >= 2000 for t in kept)


def test_stackexchange_filter():
    src = BY_NAME["stackexchange"]
    rows = list(iter_local(LOCAL["stackexchange"]))
    out = [(r, src.to_text(r)) for r in rows]
    for r, t in out:
        if se_site(r["SOURCE"]) not in SE_SITES:
            assert t is None
        if t:
            assert t.startswith("Question: ") and "\n\nAnswer: " in t
            assert r["METADATA"]["answer_score"] >= 2
    assert sum(1 for _, t in out if t) > 500
