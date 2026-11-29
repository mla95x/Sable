"""Hashing with Poseidon2 over KoalaBear (zk/poseidon2.py), in Plonky3's conventions:
  sponge(x)      PaddingFreeSponge<WIDTH 16, RATE 8, OUT 8>: absorb x (field elements) 8 at a time
                 by overwriting the rate, permuting after each block (the last block partial, its
                 tail left as it was); the digest is the first 8 state elements
  compress(l, r) TruncatedPermutation<N 2, CHUNK 8, WIDTH 16>: the first 8 elements of the
                 permutation of l || r (Merkle nodes)
A digest is 8 field elements (248 bits).  The functions are batched over rows: numpy reference
(xp=np) or the GPU kernel (zk/p2gpu.py) on cupy arrays (xp=cp)."""
import numpy as np
from .field import P
from . import poseidon2 as P2

WIDTH, RATE, OUT = 16, 8, 8


def _perm(st, gpu):
    if gpu:
        from . import p2gpu
        return p2gpu.permute(st)
    from .mhash import TR_P2
    if TR_P2:                       # the compiled permutation of the transcript library (5x numpy)
        from .b3s import p2_permute
        return p2_permute(st)
    return P2.permute(st)


def sponge(x, gpu=False):
    """x: (N, L) field elements (int64 numpy, or uint32 cupy with gpu); returns (N, 8) digests."""
    xp = __import__("cupy") if gpu else np
    N, L = x.shape
    st = xp.zeros((N, WIDTH), dtype=xp.uint32 if gpu else np.int64)
    for i in range(0, L, RATE):
        blk = x[:, i:i + RATE]
        st[:, :blk.shape[1]] = blk
        st = _perm(st, gpu)
    return st[:, :OUT].copy()


def compress(left, right, gpu=False):
    """left, right: (N, 8) digests; returns (N, 8)."""
    xp = __import__("cupy") if gpu else np
    st = xp.concatenate([left, right], axis=1)
    if gpu:
        st = xp.ascontiguousarray(st, dtype=xp.uint32)
    return _perm(st, gpu)[:, :OUT].copy()


def merkle_root(leaves, gpu=False):
    """leaves: (2^n, 8) digests; the root (8,) of the binary tree of compress."""
    h = leaves
    while h.shape[0] > 1:
        h = compress(h[0::2], h[1::2], gpu)
    return h[0]


def side(vals, k=OUT):
    """k elements squeezed from a fresh duplex sponge (the transcript sponge's rules, zk/recur/p2rec.py
    Sponge) after absorbing vals: a Poseidon2 hash of private data that a recorded verifier proves
    (p2rec.side_digest); vals: field elements, the first a domain tag."""
    st = np.zeros((1, WIDTH), dtype=np.int64)
    nin = nout = 0
    for x in np.asarray(vals, dtype=np.int64).reshape(-1) % P:
        nout = 0
        st[0, nin] = x
        nin += 1
        if nin == RATE:
            st = np.asarray(_perm(st, False), dtype=np.int64)
            nin = 0
    out = []
    for _ in range(k):
        if nin or not nout:
            st = np.asarray(_perm(st, False), dtype=np.int64)
            nin, nout = 0, RATE
        out.append(int(st[0, RATE - nout]))
        nout -= 1
    return np.array(out, dtype=np.int64)
