"""Poseidon2 over KoalaBear (zk/poseidon2.py) gives Plonky3's known answer for its default width-16
permutation (koala-bear/src/poseidon2.rs, test_default_koalabear_poseidon2_width_16), and the linear
layers are the matrices they stand for."""
import numpy as np
from zk import poseidon2 as P2
from zk.field import P

IN = [894848333, 1437655012, 1200606629, 1690012884, 71131202, 1749206695, 1717947831, 120589055,
      19776022, 42382981, 1831865506, 724844064, 171220207, 1299207443, 227047920, 1783754913]
OUT = [1934285469, 604889435, 133449501, 1026180808, 1830659359, 176667110, 1391183747, 351743874,
       1238264085, 1292768839, 2023573270, 1201586780, 1360691759, 1230682461, 748270449, 651545025]


def test_known_answer():
    assert P2.permute(np.array(IN)).tolist() == OUT
    batch = np.stack([IN, OUT, [0] * 16])
    out = P2.permute(batch)
    assert out[0].tolist() == OUT and out[1].tolist() == P2.permute(np.array(OUT)).tolist()


def test_linear_layers():
    rng = np.random.default_rng(0)
    s = rng.integers(0, P, (3, 16))
    ME = np.kron(np.array([[2, 1, 1, 1], [1, 2, 1, 1], [1, 1, 2, 1], [1, 1, 1, 2]]), P2.M4)
    MI = (np.ones((16, 16), dtype=object) + np.diag([int(v) for v in P2.V16]))
    for x in s:
        assert P2.external_linear(x[None])[0].tolist() == [int(v) % P for v in ME.astype(object) @ x.astype(object)]
        assert P2.internal_linear(x[None])[0].tolist() == [int(v) % P for v in MI @ x.astype(object)]


def test_gpu():
    import cupy as cp
    from zk import p2gpu
    rng = np.random.default_rng(1)
    x = rng.integers(0, P, (4096, 16))
    x[0] = IN
    g = p2gpu.permute(cp.asarray(x.astype(np.uint32)))
    out = cp.asnumpy(g).astype(np.int64)
    assert out[0].tolist() == OUT
    assert np.array_equal(out, P2.permute(x))


if __name__ == "__main__":
    test_known_answer()
    test_linear_layers()
    test_gpu()
    print("Poseidon2 (KoalaBear, width 16) matches Plonky3's known answer")
