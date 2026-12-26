import json
from tests.pretrain.conftest import LOCAL
from bloom.pretrain.wiki_filter import keep_article
from bloom.pretrain.sources import BY_NAME, SOURCES, texts, iter_local, se_site, SE_SITES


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


def test_s5_shares_sum_to_one_and_mixes():
    from bloom.pretrain.sources import MIXES, SOURCES_S5, get_sources
    assert abs(sum(s.share for s in SOURCES_S5) - 1.0) < 1e-9
    expected = {
        "fineweb-edu": 0.62,
        "wikipedia": 0.12,
        "cosmopedia-v2": 0.07,
        "finemath": 0.07,
        "youtube-commons": 0.045,
        "stackexchange": 0.04,
        "arithmetic": 0.025,
        "tinystories": 0.01,
    }
    assert {s.name: s.share for s in SOURCES_S5} == expected
    by_s5 = {s.name: s for s in SOURCES_S5}
    assert by_s5["youtube-commons"].finite is True
    assert by_s5["wikipedia"].finite is False
    assert get_sources("s4") is SOURCES
    assert get_sources("s5") is SOURCES_S5
    assert set(MIXES) == {"s4", "s5"}


def test_clean_text_and_local_parquet_dir(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from bloom.pretrain.sources import clean_text

    raw = "  Hello &amp; welcome\xa0\xa0to   Bloom! \n\n\n  Line   two &quot;ok&quot;.  "
    assert clean_text(raw) == 'Hello & welcome to Bloom!\n\nLine two "ok".'
    assert clean_text("   ") is None
    assert clean_text(None) is None

    d = tmp_path / "shards"
    d.mkdir()
    pq.write_table(pa.table({"text": ["a", "b"], "extra": [1, 2]}), d / "part_0.parquet")
    pq.write_table(pa.table({"text": ["c"], "extra": [3]}), d / "part_1.parquet")
    rows = list(iter_local(d, seed=42, columns=("text",)))
    assert sorted(r["text"] for r in rows) == ["a", "b", "c"]
    assert all(list(r.keys()) == ["text"] for r in rows)
