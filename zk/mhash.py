"""The hash of the main proof: BLAKE3 (the default) or Poseidon2 over KoalaBear (ZK_HASH=poseidon2),
for the commitment's Merkle trees (zk/gpcs.py), the Fiat-Shamir transcript and the proofs of work
(zk/transcript.py, zk/cuda/p2s.cuh).  The transcript's hash is fixed per process (TR_P2: its kernels
and host libraries are built for it); use(...) switches only the Merkle trees (tests).

Poseidon2 (zk/p2hash.py): a leaf chunk of <= 64 columns is the sponge of its 4 ncols field elements,
row-major; chunks chain as h = compress(h, d); nodes are compress(left, right), and the mixed
trees inject a class's leaf digest as compress(node, digest).  A digest is 8 field elements, sent
and stored as 8 little-endian 32-bit words like a BLAKE3 digest.

The verifier checks the Poseidon2 openings batched over the queries (numpy permutations cost about
the same for one row as for a hundred); leaves(), paths() take (Q, ...) arrays."""
import os
import numpy as np
from .field import P

MODES = ("blake3", "poseidon2")
MODE = [os.environ.get("ZK_HASH", "blake3")]
assert MODE[0] in MODES, MODE[0]
TR_P2 = MODE[0] == "poseidon2"
MODE[0] = os.environ.get("ZK_MERKLE", MODE[0])  # ablation: the Merkle trees' hash alone (not recursion-ready)
assert MODE[0] in MODES, MODE[0]
CHUNK = 64


def poseidon():
    return MODE[0] == "poseidon2"


def use(mode):
    """Select the hash; returns the previous mode."""
    assert mode in MODES, mode
    old = MODE[0]
    MODE[0] = mode
    return old


def leaves(vals, prev=None):
    """Poseidon2 leaf digests: vals (Q, ncols, 4) field values -> (Q, 8); prev (Q, 8): the digests
    of the leaves' earlier part (merged trees), chained like the chunks."""
    from . import p2hash as H
    v = np.asarray(vals, dtype=np.int64) % P
    h = prev
    for i in range(0, v.shape[1], CHUNK):
        d = H.sponge(v[:, i:i + CHUNK].reshape(v.shape[0], -1))
        h = d if h is None else H.compress(h, d)
    return h


def paths(h, path, idx, cap, cm=None, inject=None):
    """Poseidon2 Merkle paths of Q leaves: h (Q, 8) leaf digests, path (Q, depth, 8) siblings, idx
    (Q,) leaf indices, cap (rows, 8).  Mixed trees: after level L the digest of class cm - L,
    inject[cm - L] (Q, 8), is compressed in when present.  Returns (Q,) bool: the path ends at its
    cap entry (and every sibling is a field element)."""
    from . import p2hash as H
    path = np.asarray(path, dtype=np.int64)
    ok = np.all(path < P, axis=(1, 2))
    h = np.asarray(h, dtype=np.int64)
    i = np.asarray(idx, dtype=np.int64).copy()
    for L in range(path.shape[1]):
        sib = path[:, L]
        odd = (i & 1).astype(bool)[:, None]
        h = H.compress(np.where(odd, sib, h), np.where(odd, h, sib))
        i >>= 1
        if inject is not None and inject.get(cm - L - 1) is not None:
            h = H.compress(h, inject[cm - L - 1])
    return ok & np.all(h == np.asarray(cap, dtype=np.int64)[i], axis=1)
