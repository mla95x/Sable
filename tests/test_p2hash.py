"""Poseidon2 hashing (zk/p2hash.py): the sponge and the 2-to-1 compression follow their definitions
(Plonky3's PaddingFreeSponge and TruncatedPermutation), and the GPU path equals the numpy reference
for inputs of every length up to three blocks."""
import numpy as np
from zk import poseidon2 as P2, p2hash as H
from zk.field import P


def test_definitions():
    rng = np.random.default_rng(0)
    x = rng.integers(0, P, (3, 8))
    assert np.array_equal(H.sponge(x), P2.permute(np.concatenate([x, np.zeros((3, 8), np.int64)], 1))[:, :8])
    y = rng.integers(0, P, (3, 11))                 # a partial second block overwrites only its prefix
    s = P2.permute(np.concatenate([y[:, :8], np.zeros((3, 8), np.int64)], 1))
    s[:, :3] = y[:, 8:]
    assert np.array_equal(H.sponge(y), P2.permute(s)[:, :8])
    l, r = rng.integers(0, P, (2, 4, 8))
    assert np.array_equal(H.compress(l, r), P2.permute(np.concatenate([l, r], 1))[:, :8])
    lv = rng.integers(0, P, (8, 8))
    t = H.compress(H.compress(lv[0::2], lv[1::2])[0::2], H.compress(lv[0::2], lv[1::2])[1::2])
    assert np.array_equal(H.merkle_root(lv), H.compress(t[0::2], t[1::2])[0])


def test_gpu():
    import cupy as cp
    rng = np.random.default_rng(1)
    for L in range(1, 25):
        x = rng.integers(0, P, (37, L))
        assert np.array_equal(cp.asnumpy(H.sponge(cp.asarray(x, dtype=cp.uint32), gpu=True)), H.sponge(x)), L
    lv = rng.integers(0, P, (64, 8))
    assert np.array_equal(cp.asnumpy(H.merkle_root(cp.asarray(lv, dtype=cp.uint32), gpu=True)), H.merkle_root(lv))


if __name__ == "__main__":
    test_definitions()
    test_gpu()
    print("Poseidon2 sponge and compression: definitions hold, GPU equals reference")
