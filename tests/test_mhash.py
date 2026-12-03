"""The Poseidon2 Merkle trees of the main commitment (zk/mhash.py, ZK_HASH=poseidon2): the GPU leaf
and node kernels equal the host definitions (chunks of up to 64 columns, odd column counts, chained
chunks), and the commitment's tests pass with Poseidon2 as with BLAKE3: honest proofs verify and a
changed claim, leaf, cap or committed column is rejected."""
import numpy as np
import torch
from zk import mhash, p2gpu, gpcs, codec, p2hash as H
from zk.field import P
from tests import test_gpcs


def _host_states(cw):
    """cw (ncols, N): leaf digests (N/4, 8) of the chunks of 64 rows, chained."""
    nl = cw.shape[1] // 4
    return mhash.leaves(cw.reshape(cw.shape[0], nl, 4).transpose(1, 0, 2))


def test_kernels():
    rng = np.random.default_rng(0)
    for ncols in (1, 2, 3, 8, 64, 70, 133):
        cw = rng.integers(0, P, (ncols, 64))
        rows = torch.from_numpy(cw.astype(np.int32)).cuda()
        st = torch.empty((16, 8), dtype=torch.int32, device="cuda")
        for i in range(0, ncols, 64):
            p2gpu.leaf_chunk(rows[i:i + 64], st, 1 if i else 0)
        assert np.array_equal(st.cpu().numpy().astype(np.int64), _host_states(cw)), ncols
    lv = rng.integers(0, P, (32, 8))
    old = mhash.use("poseidon2")
    try:
        levels = codec.merkle_levels(torch.from_numpy(lv.astype(np.int32)).cuda())
    finally:
        mhash.use(old)
    assert np.array_equal(levels[-1][0].cpu().numpy().astype(np.int64), H.merkle_root(lv))
    assert np.array_equal(levels[1].cpu().numpy().astype(np.int64), H.compress(lv[0::2], lv[1::2]))


def test_gpcs_poseidon():
    old = mhash.use("poseidon2")
    try:
        test_gpcs.test_gpcs()
    finally:
        mhash.use(old)


if __name__ == "__main__":
    test_kernels()
    test_gpcs_poseidon()
    print("Poseidon2 Merkle trees: kernels equal the definitions, the commitment proves and verifies")
