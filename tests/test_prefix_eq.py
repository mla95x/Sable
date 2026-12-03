"""gkr.prefix_eq: the O(k) closed form of the block-weight sums against the K-term sums it replaces
(block_weights / mle_vec / pad_q) for every K, F4 and F8."""
import numpy as np
from zk import gkr
from zk.field import P
from zk.fe import fe


def _eq(D, x, b):
    """eq(x, b) for the bits of b (bit i = column i of x) with fe ops."""
    F = fe(D)
    r = F.one
    for i in range(x.shape[1]):
        xi = F.c(x[:, i])
        r = F.mul(r, xi if b >> i & 1 else F.sub(F.one, xi))
    return r


def test_prefix_eq():
    rng = np.random.default_rng(5)
    for D in (4, 8):
        F = fe(D)
        for k in range(0, 5):
            x = rng.integers(0, P, (D, k))
            y = rng.integers(0, P, (D, k))
            for K in range(1, (1 << k) + 1):
                s1, s2 = F.zero, F.zero
                for b in range(K):
                    ex = _eq(D, x, b)
                    s1 = F.add(s1, ex)
                    s2 = F.add(s2, F.mul(ex, _eq(D, y, b)))
                assert gkr.prefix_eq(x, K) == s1, (D, k, K)
                assert gkr.prefix_eq(x, K, y) == s2, (D, k, K)
