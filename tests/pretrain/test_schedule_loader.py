import numpy as np
from bloom.pretrain.schedule import lr_at, can_extend, decay_start_step
from bloom.pretrain.data import MixtureLoader


def test_wsd_schedule():
    T, peak = 1000, 6e-4
    assert abs(lr_at(0, T, peak, 100) - peak / 100) < 1e-12
    assert lr_at(99, T, peak, 100) == peak
    assert lr_at(500, T, peak, 100) == peak
    assert decay_start_step(T) == 850
    assert lr_at(849, T, peak, 100) == peak
    assert abs(lr_at(1000, T, peak, 100) - 0.1 * peak) < 1e-12
    vals = [lr_at(s, T, peak, 100) for s in range(850, 1001)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert can_extend(800, 1000, 1500) and not can_extend(900, 1000, 1500) and not can_extend(10, 1000, 900)


def test_loader_deterministic_and_resumable(sample_data):
    a = MixtureLoader(sample_data, 32, seed=5, global_seqs=8)
    b = MixtureLoader(sample_data, 32, seed=5, global_seqs=8)
    for s in range(10):
        xa, ya = a.batch(s); xb, yb = b.batch(s)
        assert (xa == xb).all() and (ya == yb).all()
        assert (xa[:, 1:] == ya[:, :-1]).all()
    st = a.state()
    c = MixtureLoader(sample_data, 32, seed=5, global_seqs=8); c.load_state(st)
    for s in range(10, 20):
        assert (a.batch(s)[0] == c.batch(s)[0]).all()


def test_loader_ranks_partition_global_batch(sample_data):
    full = MixtureLoader(sample_data, 32, seed=9, global_seqs=8)
    r0 = MixtureLoader(sample_data, 32, seed=9, global_seqs=8, rank=0, world=2)
    r1 = MixtureLoader(sample_data, 32, seed=9, global_seqs=8, rank=1, world=2)
    for s in range(5):
        f = full.batch(s)[0]; a = r0.batch(s)[0]; b = r1.batch(s)[0]
        assert (f[0::2] == a).all() and (f[1::2] == b).all()
    assert full.state() == r0.state() == r1.state()


def test_mixture_roughly_follows_shares(sample_data):
    l = MixtureLoader(sample_data, 32, seed=1, global_seqs=64)
    counts = np.bincount(np.concatenate([l.assignment(s) for s in range(200)]), minlength=len(l.names))
    got = counts / counts.sum()
    assert np.abs(got - l.probs).max() < 0.02
