"""Closed-form MLEs of the GLM verifier's structured public columns (the MLA's visibility masks and its
periodic position bias), in fe arithmetic: O(bits) operations, which the recursive verifier traces (the
entry-by-entry MLE of these columns is millions of operations per evaluation at real sizes).

Points are (D, n) arrays of little-endian coordinates, as R_pub passes them (the column's in-block bits)."""
import numpy as np
from .fe import fe


def _cols(F, pt):
    return [F.c(pt[:, i]) for i in range(pt.shape[1])]


def _w(F, x, b):
    """The eq weight of bit value b at x: x a traced coordinate, or a constant bit (0 / 1)."""
    if isinstance(x, int):
        return F.one if x == b else F.zero
    return x if b else F.sub(F.one, x)


def le(F, a_bits, t_bits):
    """MLE of [A <= t] over the variables among the bits (little-endian lists of traced values or constant 0 / 1;
    bits beyond a list are 0).  Every bit's weights sum to 1, so the weight of "A <= t on the low bits" follows
    le_{i+1} = w_a(0) w_t(1) + (w_a(0) w_t(0) + w_a(1) w_t(1)) le_i, le_0 = 1."""
    out = F.one
    for i in range(max(len(a_bits), len(t_bits))):
        a = a_bits[i] if i < len(a_bits) else 0
        t = t_bits[i] if i < len(t_bits) else 0
        lt = F.mul(_w(F, a, 0), _w(F, t, 1))
        eqb = F.add(F.mul(_w(F, a, 0), _w(F, t, 0)), F.mul(_w(F, a, 1), _w(F, t, 1)))
        out = F.add(lt, F.mul(eqb, out))
    return out


def _const_bits(v, n):
    return [(v >> i) & 1 for i in range(n)]


def vis_jt(pt, jb):
    """(D, 1): the (T, 2^jb) mask [j < (t + 1) // 4] = [4 j + 3 <= t] at pt (bits: j low, then t)."""
    F = fe(pt.shape[0])
    x = _cols(F, pt)
    return np.array([le(F, [1, 1] + x[:jb], x[jb:])], dtype=np.int64).T


def _eq2(F, b0, b1):
    """eq weights of the four values of two bits."""
    return [F.mul(_w(F, b0, v & 1), _w(F, b1, v >> 1)) for v in range(4)]


def nu_blocks(pt, kp, Ks, tbits):
    """(D, Ks): the attention mask's blocks at pt, whose last tbits coordinates are t's bits and first two
    are u's (the head bits between): block k < kp is [4 k + 3 <= t] (every u and head), block kp is
    [u <= t % 4][t % 4 != 3], blocks above are 0."""
    F = fe(pt.shape[0])
    x = _cols(F, pt)
    t = x[len(x) - tbits:]
    out = [le(F, _const_bits(4 * k + 3, tbits + 2), t) for k in range(min(kp, Ks))]
    if kp < Ks:
        eu, et = _eq2(F, x[0], x[1]), _eq2(F, t[0], t[1])
        g = F.zero
        for l in range(3):                          # t % 4 = l != 3, u <= l
            s = F.zero
            for v in range(l + 1):
                s = F.add(s, eu[v])
            g = F.add(g, F.mul(et[l], s))
        out.append(g)
    out += [F.zero] * (Ks - len(out))
    return np.array(out, dtype=np.int64).T


def periodic4(pt, table, xbits):
    """(D, 1): the (T, 2^xbits) column table[t % 4] (table (4, 2^xbits) public ints) at pt (bits: x low, then t)."""
    from . import mlepub
    F = fe(pt.shape[0])
    x = _cols(F, pt)
    ex = mlepub.eq_rows(F, x[:xbits], 1 << xbits)
    et = _eq2(F, x[xbits], x[xbits + 1])
    tot = F.zero
    for l in range(4):
        s = F.zero
        for e, v in zip(ex, table[l]):
            if int(v):
                s = F.add(s, F.smul(e, int(v)))
        tot = F.add(tot, F.mul(et[l], s))
    return np.array([tot], dtype=np.int64).T
