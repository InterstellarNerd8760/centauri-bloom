"""Deterministic, resumable mixture loader over the uint16 shards.

Every optimizer step draws `global_seqs` windows of context+1 tokens. Which source each slot
uses comes from numpy's RNG seeded by (seed, step), weighted by each source's actual train
tokens, so all sources run out at about the same time. Each source keeps a cursor; a window
is the next context+1 tokens (cursor advances by context). The whole loader state is the
step plus the cursors, so a resumed session continues on exactly the next tokens.
With DDP every rank computes the same assignment and cursor moves, and reads only slots
j where j % world == rank.
"""
import json
from pathlib import Path

import numpy as np


class _Stream:
    def __init__(self, folder, files):
        self.maps = [np.memmap(Path(folder) / fn, dtype=np.uint16, mode="r") for fn in files]
        self.lengths = np.array([len(m) for m in self.maps], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)])
        self.total = int(self.starts[-1])

    def read(self, start, n):
        out = np.empty(n, dtype=np.int64)
        got = 0
        while got < n:
            pos = (start + got) % self.total
            i = int(np.searchsorted(self.starts, pos, side="right") - 1)
            off = pos - int(self.starts[i])
            take = min(n - got, int(self.lengths[i]) - off)
            out[got:got + take] = self.maps[i][off:off + take]
            got += take
        return out


class MixtureLoader:
    def __init__(self, data_dir, context, seed, global_seqs, rank=0, world=1):
        self.dir = Path(data_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.context, self.seed, self.global_seqs = context, seed, global_seqs
        self.rank, self.world = rank, world
        if global_seqs % world:
            raise ValueError("global batch must divide evenly across ranks")
        self.names = sorted(self.manifest["sources"])
        self.streams = {n: _Stream(self.dir / n, self.manifest["sources"][n]["train_files"]) for n in self.names}
        w = np.array([self.streams[n].total for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()
        self.cursors = {n: 0 for n in self.names}
        self.wraps = {n: 0 for n in self.names}

    def state(self):
        return {"cursors": dict(self.cursors), "wraps": dict(self.wraps)}

    def load_state(self, state):
        if set(state["cursors"]) != set(self.names):
            raise RuntimeError("checkpoint data sources differ from this manifest")
        self.cursors = {k: int(v) for k, v in state["cursors"].items()}
        self.wraps = {k: int(v) for k, v in state["wraps"].items()}

    def assignment(self, step):
        rng = np.random.default_rng([self.seed, step])
        return rng.choice(len(self.names), size=self.global_seqs, p=self.probs)

    def batch(self, step):
        """Return (x, y) int64 arrays of shape [global_seqs // world, context] for this rank."""
        idx = self.assignment(step)
        n = self.context + 1
        rows = []
        for j, s in enumerate(idx):
            name = self.names[s]
            stream = self.streams[name]
            start = self.cursors[name]
            if j % self.world == self.rank:
                rows.append(stream.read(start, n))
            nxt = start + self.context
            if nxt + 1 > stream.total:
                self.wraps[name] += 1
                nxt %= stream.total
            self.cursors[name] = nxt
        arr = np.stack(rows)
        return arr[:, :-1], arr[:, 1:]


def val_windows(data_dir, context, max_windows_per_source):
    """Fixed validation windows per source (non-overlapping, from the start of val.bin)."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    out = {}
    for name, e in sorted(manifest["sources"].items()):
        if not e.get("val_file"):
            continue
        arr = np.memmap(data_dir / name / e["val_file"], dtype=np.uint16, mode="r")
        k = min(max_windows_per_source, (len(arr) - 1) // context)
        if k <= 0:
            continue
        rows = [np.asarray(arr[i * context:i * context + context + 1], dtype=np.int64) for i in range(k)]
        out[name] = (np.stack(rows), e["val_bytes_per_token"])
    return out
