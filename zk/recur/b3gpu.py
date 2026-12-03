"""The compression chips' witness on the GPU: BLAKE3 compressions with their G-row columns
(b3dom.COLS, 64 rows per compression, 56 used), output-row columns and the table multiplicities of
their lookups, from (cv, block, counter, block length, flags).  The same values as
b3ref.compress + trxchip.g_witness + trxchip.out_witness + table_mult, computed with torch on the
device (int64 words, exact)."""
import torch
from .b3ref import IV, SCHED, G_IDX
from . import b3dom as B

M32 = 0xFFFFFFFF


def _rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def _bytes(w):
    return [(w >> (8 * j)) & 255 for j in range(4)]


def compress(cv, block, counter, blen, flags):
    """cv (N, 8), block (N, 16), counter, blen, flags (N,) int64 CUDA tensors.  Returns (G-row word
    arrays (N, 56) per trace field, final state (N, 16))."""
    N = cv.shape[0]
    dv = cv.device
    st = [cv[:, i].clone() for i in range(8)] + [torch.full((N,), int(IV[i]), dtype=torch.int64, device=dv)
                                                 for i in range(4)] + \
        [counter & M32, (counter >> 32) & M32, blen.clone(), flags.clone()]
    tr = {k: torch.empty((N, 56), dtype=torch.int64, device=dv)
          for k in ("a", "b", "c", "d", "mx", "my", "s1", "x1", "s2", "x2", "s3", "x3", "s4", "x4")}
    for r in range(7):
        m = [block[:, SCHED[r][i]] for i in range(16)]
        for i, (ia, ib, ic, id_) in enumerate(G_IDX):
            a, b, c, d, mx, my = st[ia], st[ib], st[ic], st[id_], m[2 * i], m[2 * i + 1]
            s1 = (a + b + mx) & M32
            x1 = d ^ s1
            d1 = _rotr(x1, 16)
            s2 = (c + d1) & M32
            x2 = b ^ s2
            b1 = _rotr(x2, 12)
            s3 = (s1 + b1 + my) & M32
            x3 = d1 ^ s3
            d2 = _rotr(x3, 8)
            s4 = (s2 + d2) & M32
            x4 = b1 ^ s4
            b2 = _rotr(x4, 7)
            k = 8 * r + i
            for nm, v in (("a", a), ("b", b), ("c", c), ("d", d), ("mx", mx), ("my", my), ("s1", s1), ("x1", x1),
                          ("s2", s2), ("x2", x2), ("s3", s3), ("x3", x3), ("s4", s4), ("x4", x4)):
                tr[nm][:, k] = v
            st[ia], st[ib], st[ic], st[id_] = s3, b2, s4, d2
    return tr, torch.stack(st, dim=1)


def g_columns(tr, N, Np):
    """b3dom.witness on the device, laid out as trxchip.g_witness: (Np * 64,) int64 per column."""
    rows = {k: v for k, v in tr.items()}
    out = {}
    for w in B.WORDS:
        for j, v in enumerate(_bytes(rows[w])):
            out[f"{w}{j}"] = v
    rows["d1"] = _rotr(rows["x1"], 16)
    rows["b1"] = _rotr(rows["x2"], 12)
    rows["d2"] = _rotr(rows["x3"], 8)
    adds = {1: ("a", "b", "mx"), 2: ("c", "d1", None), 3: ("s1", "b1", "my"), 4: ("s2", "d2", None)}
    for i, (u, v, m) in adds.items():
        bu, bv = _bytes(rows[u]), _bytes(rows[v])
        bm = _bytes(rows[m]) if m else [0] * 4
        carry = 0
        for j in range(4):
            tot = bu[j] + bv[j] + bm[j] + carry
            out[f"s{i}_{j}"] = tot & 255
            carry = tot >> 8
            out[f"k{i}_{j + 1}"] = carry
    xb = {i: _bytes(rows[f"x{i}"]) for i in range(1, 5)}
    for i in (1, 3):
        for j, v in enumerate(xb[i]):
            out[f"x{i}_{j}"] = v
    for j in range(4):
        out[f"h{j}"], out[f"l{j}"] = xb[2][j] >> 4, xb[2][j] & 15
        out[f"t{j}"], out[f"r{j}"] = xb[4][j] >> 7, xb[4][j] & 127
    res = {}
    for c in B.COLS:
        a = torch.zeros((Np, 64), dtype=torch.int64, device=tr["a"].device)
        a[:N, :56] = out[c]
        res[c] = a.reshape(-1)
    return res


def out_columns(cv, final, Np):
    """trxchip.out_witness on the device."""
    N = cv.shape[0]
    u = torch.zeros((Np, 16), dtype=torch.int64, device=cv.device)
    v = torch.zeros((Np, 16), dtype=torch.int64, device=cv.device)
    u[:N, :8], v[:N, :8] = final[:, :8], final[:, 8:]
    u[:N, 8:], v[:N, 8:] = final[:, 8:], cv
    W = {}
    for nm, a in (("u", u), ("v", v), ("o", u ^ v)):
        for j, b in enumerate(_bytes(a.reshape(-1))):
            W[f"{nm}{j}"] = b
    return W


def table_mult(lks, nT, off):
    """trxchip.table_mult of device columns: (2^nT,) int64 on the host."""
    m = torch.zeros(1 << nT, dtype=torch.int64, device="cuda")
    for tag, vals in lks:
        if tag in (B.XOR_TAG, B.XORN_TAG, B.XOR7_TAG):
            idx = off[tag] + vals[0] * 256 + vals[1]
        else:
            idx = off[tag] + vals[0]
        m += torch.bincount(idx.reshape(-1), minlength=1 << nT)
    return m.cpu().numpy()


def to_host(cols):
    """Device columns to host numpy arrays, as uint8 where the values are bytes (all G and output
    columns are), else int64 (trxchip._dev narrows those)."""
    out = {}
    for c, x in cols.items():
        small = bool(((x >= 0) & (x < 256)).all())
        out[c] = (x.to(torch.uint8) if small else x).cpu().numpy()
    return out
