"""The GPU compression-chip witness (zk/recur/b3gpu.py) equals the reference path (b3ref.compress,
trxchip.g_witness / out_witness, table_mult of the G and output rows' lookups) on random inputs,
for a count of compressions that is not a power of two."""
import numpy as np
import torch
from zk.recur_glm import b3ref as R, b3gpu as G, trxchip as T, big
from zk.recur_glm.trxchip import _nb


def test_b3gpu(N=1000, seed=0):
    rng = np.random.default_rng(seed)
    cv = rng.integers(0, 1 << 32, (N, 8), dtype=np.int64)
    bl = rng.integers(0, 1 << 32, (N, 16), dtype=np.int64)
    ctr = rng.integers(0, 1 << 40, N, dtype=np.int64)
    blen = rng.integers(0, 65, N, dtype=np.int64)
    flg = rng.integers(0, 16, N, dtype=np.int64)
    trace = []
    out = R.compress(cv, bl, ctr, blen, flg, trace)
    cu = lambda a: torch.from_numpy(a).cuda()
    tr, fin_g = G.compress(cu(cv), cu(bl), cu(ctr), cu(blen), cu(flg))
    fin = fin_g.cpu().numpy()                     # the final state; its output words must match
    assert np.array_equal(np.concatenate([fin[:, :8] ^ fin[:, 8:], fin[:, 8:] ^ cv], axis=1), out)
    gw = T.g_witness(trace, N)
    ow = T.out_witness(type("P", (), {"N": N})(), cv, fin)     # out_witness reads only N from its plan
    m_ref = T.table_mult(big._g_lookups(gw, ow), T.NT)
    Np = 1 << _nb(N)
    gw_g = G.g_columns(tr, N, Np)
    ow_g = G.out_columns(cu(cv), fin_g, Np)
    for c, v in gw.items():
        assert np.array_equal(gw_g[c].cpu().numpy(), v), c
    for c, v in ow.items():
        assert np.array_equal(ow_g[c].cpu().numpy(), v), c
    for ref, h in ((gw, G.to_host(gw_g)), (ow, G.to_host(ow_g))):    # narrowed copies, same values
        for c, v in ref.items():
            assert h[c].dtype == np.uint8 and np.array_equal(h[c], v), c
    _, off = T.table_rows()
    m_g = G.table_mult(big._g_lookups(gw_g, ow_g), T.NT, off)
    assert np.array_equal(m_g, m_ref)


if __name__ == "__main__":
    test_b3gpu()
    print("GPU compression witness equals the reference")
