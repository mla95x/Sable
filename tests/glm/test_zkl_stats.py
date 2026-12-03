"""Empirical zero-knowledge tests of zk/recur/zkl.py on a small circuit: a product domain (c = a b, a looked
up in a table) and the table (fixed values, witness multiplicities), one public input.  For two witnesses
of the same public input, many proofs each: per message of the proof, the distribution of its revealed
field values (16 buckets of the top bits) must not tell the witnesses apart (chi-square two-sample test),
and values may repeat across proofs no more often than uniform values would by chance (about 7 * 10^4 revealed
values give 0.15 expected birthday collisions; 4 or more has Poisson probability 2 * 10^-5).  A control with the
prover's randomness set to zero (no padding, masks or Libra polynomial) must fail the same test.  (The
targeted test of the commitment's hiding is tests/test_zkpcs.py.)  Runs with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np

NPROOF = 24
PCS = dict(queries=6, grind=2)


def _circuit(seed):
    from zk.field import P
    from zk import domain as dm
    from zk.poly import Poly
    rng = np.random.default_rng(seed)
    n, N = 7, 100
    a = np.zeros(1 << n, dtype=np.int64)
    a[:N] = rng.integers(0, 32, N)
    b = np.zeros(1 << n, dtype=np.int64)
    b[:N] = rng.integers(0, P, N)
    c = a * b % P
    act = (np.arange(1 << n) < N).astype(np.int64)
    A = dm.Domain("prod", n, 1)
    va = A.col("a", a)
    vb = A.col("b", b)
    vc = A.col("c", c)
    vact = A.col("act", act, role="public")
    A.zero(vc - va * vb)
    A.lookup(Poly.const(7), va, num=vact)
    T = dm.Domain("table", 5, 1)
    vv = T.col("v", np.arange(32, dtype=np.int64), role="public")
    vm = T.col("m", np.bincount(a[:N], minlength=32).astype(np.int64))
    T.lookup(Poly.const(7), vv, num=-vm)
    return [A, T]


def _values(msgs, nfix):
    """Per message index: its field values; the public input and the opened leaves of the fixed columns'
    tree (public data: the leaf message of nfix columns and no salt rows, (Q, nfix, 4)) excluded."""
    out = {}
    for i, m in enumerate(msgs):
        if not i or isinstance(m, (bytes, bytearray)):
            continue
        a = np.asarray(m, dtype=np.int64)
        if a.ndim == 3 and a.shape[1:] == (nfix, 4):
            continue
        out[i] = a.reshape(-1)
    return out


def _hist(v):
    return np.bincount((v >> 27).astype(np.int64), minlength=16)


def _run(zero):
    import zk.transcript as T
    from zk.recur_glm import zkl, zkpcs
    if zero:
        def rf(n, dev="cuda"):
            import torch
            return torch.zeros(n, dtype=torch.int32, device=dev)
        zkpcs.rand_field = zkl.rand_field = rf
    X = np.arange(8, dtype=np.int64).reshape(2, 4)
    doms = {s: _circuit(s) for s in (1, 2)}
    vk = zkl.setup(doms[1], spec={}, nx=2, **PCS)
    assert zkl.setup(doms[2], spec={}, nx=2, **PCS) == vk
    nfix = zkl.Shape(doms[1], vk["ext"]).vecs["F"].ncols
    hists, seen = {}, {}
    for s, d in doms.items():
        for _ in range(NPROOF):
            tr = T.Transcript(b"zkl-stats", 4, hash=zkl.HASH)
            zkl.prove(tr, d, vk, X, **PCS)
            assert np.array_equal(zkl.verify(T.Transcript(b"zkl-stats", 4, msgs=tr.msgs, hash=zkl.HASH), d, vk, {}, **PCS), X)
            for i, v in _values(tr.msgs, nfix).items():
                hists.setdefault(i, {1: np.zeros(16, np.int64), 2: np.zeros(16, np.int64)})[s] += _hist(v)
                seen.setdefault(i, []).append(v)
    # chi-square two-sample statistic per message, pooled: sum over messages and buckets
    stat, dof = 0.0, 0
    for i, h in hists.items():
        a, b = h[1], h[2]
        tot = a + b
        k = tot > 0
        na, nb = a.sum(), b.sum()
        ea, eb = tot[k] * na / (na + nb), tot[k] * nb / (na + nb)
        stat += float(((a[k] - ea) ** 2 / ea).sum() + ((b[k] - eb) ** 2 / eb).sum())
        dof += int(k.sum()) - 1
    z = (stat - dof) / np.sqrt(2 * dof)
    rep, expect = 0, 0.0         # values seen in two proofs (two queries may open one leaf of a proof)
    for i, vs in seen.items():
        allv = np.concatenate([np.unique(v[v > 1]) for v in vs])
        rep += allv.size - np.unique(allv).size
        expect += allv.size * (allv.size - 1) / 2 / (2**31 - 2**24 + 1)
    print(f"cross-proof collisions {rep}, uniform values expect {expect:.2f}")
    print(f"{'zero randomness' if zero else 'prover randomness'}: chi-square {stat:.0f} on {dof} dof "
          f"(z = {z:.1f}), {rep} repeated values")
    return z, rep


def test_zkl_stats():
    env = dict(os.environ, ZK_HASH="poseidon2")
    out = subprocess.run([sys.executable, __file__, "run"], env=env, check=True, capture_output=True, text=True)
    print(out.stdout)
    z, rep = map(float, out.stdout.split("RESULT")[1].split())
    assert abs(z) < 4 and rep <= 3, (z, rep)
    out = subprocess.run([sys.executable, __file__, "zero"], env=env, check=True, capture_output=True, text=True)
    print(out.stdout)
    z0, rep0 = map(float, out.stdout.split("RESULT")[1].split())
    assert z0 > 10 or rep0 > 100, (z0, rep0)


if __name__ == "__main__":
    if sys.argv[1:] in (["run"], ["zero"]):
        z, rep = _run(sys.argv[1] == "zero")
        print("RESULT", z, rep)
    else:
        test_zkl_stats()
