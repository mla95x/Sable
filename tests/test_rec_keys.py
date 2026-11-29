"""Recorder value keys (2026-11-24): alg._keys gives each column of a (D, m) view, or a (D,) value, the key
(first, step) in place of its tuple of D element addresses.  The keys must be equal exactly when the address tuples
are, over numpy and torch views with assorted strides and offsets, so that register / lookup find the same nodes as
before; and register's vectorized link check must equal alg._random per value."""
import numpy as np
import torch

from zk.field import P
from zk.recur import alg


def _tuples(a, D):
    ptr, st, it, base = alg._addr(a)
    bptr, _, bit, _ = alg._addr(base)
    if not (len(st) in (1, 2) and a.shape[0] == D):
        return None
    if len(st) == 1:
        gs = [[ptr // it + i * st[0] for i in range(D)]]
    else:
        gs = [[ptr // it + j * st[1] + i * st[0] for i in range(D)] for j in range(a.shape[1])]
    return [tuple(x - bptr // bit for x in g) for g in gs]


def _views(base):
    out = []
    for D in (1, 4, 8):
        n = base.shape[0]
        if n >= D:
            out.append((base[:D], D))
            out.append((base[n - D:], D))
        if base.ndim == 2 or True:
            m = base.reshape(-1)
            for step in (1, 2, 3):
                for off in (0, 1, 5):
                    if off + step * (D - 1) < m.shape[0]:
                        out.append((m[off:off + step * (D - 1) + 1:step], D))
        b2 = base.reshape(8, -1)
        if D <= 8:
            out.append((b2[:D], D))
            out.append((b2[8 - D:, 1:], D))
            out.append((b2[:D, ::2], D))
            out.append((b2.T.T[:D, 1::3], D))
            t = b2.T
            if t.shape[0] >= D:
                out.append((t[:D], D))
    return out


def test_keys_match_address_tuples():
    rng = np.random.default_rng(0)
    for mk in (lambda: np.arange(8 * 12, dtype=np.int64), lambda: torch.arange(8 * 12, dtype=torch.int64)):
        base = mk()
        views = _views(base)
        assert len(views) > 40
        ks = []
        for v, D in views:
            k, b = alg._groups(v, D)
            t = _tuples(v, D)
            assert (k is None) == (t is None)
            if k is None:
                continue
            assert len(k) == len(t)
            ks += [((D, kk), (D, tt)) for kk, tt in zip(k, t)]
        # equal keys exactly when equal address tuples (per D, as the table of a base has one D)
        for i in rng.choice(len(ks), size=min(len(ks), 400), replace=False):
            for j in rng.choice(len(ks), size=min(len(ks), 400), replace=False):
                assert (ks[i][0] == ks[j][0]) == (ks[i][1] == ks[j][1])


def test_register_link_check():
    class G:
        def __init__(self):
            self.nprov, self.byval = {}, {}
    rng = np.random.default_rng(1)
    vals = []
    for _ in range(300):
        kind = rng.integers(0, 5)
        v = [0] * 8
        if kind == 1:
            v[rng.integers(0, 8)] = int(rng.integers(1, 1 << 21))
        elif kind == 2:
            v[rng.integers(0, 8)] = int(rng.integers(0, P))
        elif kind == 3:
            v = [int(x) for x in rng.integers(0, P, 8)]
        elif kind == 4:
            v[0] = int(rng.integers(P, 1 << 32))          # an unreduced limb (uint32 view of a device tensor)
        vals.append(v)
    vals += [[P - (1 << 20)] + [0] * 7, [(1 << 20) + 1] + [0] * 7, [1 << 20] + [0] * 7]
    res = np.zeros((8, len(vals)), dtype=np.int64)
    outs = []
    for j, v in enumerate(vals):
        x = alg.V(tuple(v))
        x.n = j
        outs.append(x)
    g = G()
    alg.register(g, res, outs, 8)
    want = {}
    for v in outs:
        if alg._random(tuple(v)):
            want[tuple(int(x) % P for x in v)] = v.n
    assert g.byval == want
    assert [g.nprov[id(res)][2][k] for k in alg._groups(res, 8)[0]] == list(range(len(vals)))
    assert alg.lookup(g, res, 8) == list(range(len(vals)))
    assert alg.lookup(g, res[:, 3:7], 8) == [3, 4, 5, 6]
    assert alg.lookup(g, res[:, 3], 8) == [3]
    assert alg.lookup(g, res[:4], 4) is None


if __name__ == "__main__":
    test_keys_match_address_tuples()
    test_register_link_check()
    print("ok")
