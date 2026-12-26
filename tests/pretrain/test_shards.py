import json
import numpy as np
import pytest
from bloom.pretrain.shards import verify_files
from bloom.pretrain import tokenizer as T


def test_manifest_and_files(sample_data):
    m = json.loads((sample_data / "manifest.json").read_text())
    tok_sha = __import__("hashlib").sha256((sample_data / "tokenizer.json").read_bytes()).hexdigest()
    assert m["tokenizer_sha256"] == tok_sha
    assert set(m["sources"]) == {"fineweb-edu", "cosmopedia-v2", "finemath", "arithmetic",
                                 "goodwiki", "stackexchange", "tinystories"}
    assert verify_files(sample_data)
    for name, e in m["sources"].items():
        for fn, info in e["files"].items():
            arr = np.fromfile(sample_data / name / fn, dtype=np.uint16)
            assert len(arr) == info["tokens"] and arr.max() < 16384
        # docs may straddle train shard files, but each split as a whole ends with EOT
        last_train = np.fromfile(sample_data / name / e["train_files"][-1], dtype=np.uint16)
        assert last_train[-1] == 0
        assert np.fromfile(sample_data / name / e["val_file"], dtype=np.uint16)[-1] == 0
        assert sum(e["files"][f]["tokens"] for f in e["train_files"]) == e["train"]["tokens"]


def test_val_and_train_disjoint(sample_data):
    tok = T.load(sample_data / "tokenizer.json")
    m = json.loads((sample_data / "manifest.json").read_text())
    for name, e in m["sources"].items():
        def docs(files):
            arr = np.concatenate([np.fromfile(sample_data / name / f, dtype=np.uint16) for f in files])
            cut = np.where(arr == 0)[0]
            return {tuple(arr[s + 1 if i else 0:c]) for i, (s, c) in enumerate(zip(np.r_[-1, cut[:-1]], cut))}
        tr, va = docs(e["train_files"]), docs([e["val_file"]])
        assert not (tr & va), name


def test_tamper_detected(sample_data, tmp_path):
    import shutil
    d = tmp_path / "copy"; shutil.copytree(sample_data, d)
    f = d / "goodwiki" / "val.bin"
    b = bytearray(f.read_bytes()); b[10] ^= 1; f.write_bytes(bytes(b))
    with pytest.raises(RuntimeError):
        verify_files(d)
