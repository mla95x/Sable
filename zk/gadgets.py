"""Gadget emitters and witnesses shared by the GLM-5.3-Flash protocol (glm.py).

Emitters add columns, lookups and constraints to a domain builder (llm.DB); the witness
functions compute the committed values exactly as glm_model.py defines F.  Conventions:
a (T x N) tensor is laid out row-major in blocks of 2^cb columns (llm.rm), so its domain is
(cb + t) variables x N >> cb blocks; per-row values are ROW columns (c = cb, shared).

Gadgets (spec names; B = 127 or a wider bound):
  Requant(B)      q = round(a / 2^e), e least in [e0, emax] with all |a| fitting B + 1/2
  NormScale(eps)  Sigma = sum q^2 + eps(lu), eps from a table indexed by the row's unit lu
  SatShift(B)     q = clamp(round(acc / 2^k) + bias, -B, B), k = kc[col] + Eh[row] >= 1
  ShiftRound      c = round(acc / 2^k), k per row in [-16, 24] (SR tuple)
  Div             c = floor((2 F a + s) / (2 s)), s >= 1
  Limbs           x = 2^12 xh + xl, xl in [0, 2^12), xh in [-2^11, 2^11)
"""
import numpy as np
import torch
from .field import P
from . import tables as tb
from . import model as mdl
from . import glm_model as G
from .llm import f32, rm, R_blk, R_virt, R_pub, INV2, _jbits, sr_pack, SR_F, SRA_F, SRX_F, RQ_F
from .sumcheck import FULL, ROW, COL

NS_F = ("Eh", "Ep", "pEp", "pEn", "pEh", "delta", "rho", "mu", "ng", "eps")


# =================================================================== witnesses
def rowq(a, emin=0, emax=17, B=127):
    """Requant with its minimality witness: (q, e, jstar, sigma, f, asel); a (..., n) int64."""
    q, e = G.requant(a, emin, emax, B)
    s = mdl.pow2(e).unsqueeze(-1)
    f = e > emin
    # does not fit at e - 1: 4 a >= (2B + 1) s  or  4 a < -(2B + 1) s
    cand = (4 * a >= (2 * B + 1) * s) | (4 * a < -(2 * B + 1) * s)
    jstar = torch.argmax(cand.to(torch.int8), dim=-1)
    jstar = torch.where(f, jstar, torch.zeros_like(jstar))
    asel = torch.gather(a, -1, jstar.unsqueeze(-1)).squeeze(-1)
    sig = torch.where(f, (4 * asel >= (2 * B + 1) * s.squeeze(-1)).to(torch.int64), torch.zeros_like(e))
    return q, e, jstar, sig, f.to(torch.int64), asel


def rq_pack(a, cb, emin=0, emax=17, B=127):
    q, e, js, sig, f, asel = rowq(a, emin, emax, B)
    s = mdl.pow2(e)
    w = f * (sig * (4 * asel - (2 * B + 1) * s) + (1 - sig) * (-4 * asel - (2 * B + 1) * s - 1))
    mdl.check(((w >= 0) & (w < (1 << 30))).all(), "requant: minimality witness range")
    K = a.shape[-1] >> cb
    return dict(q=q, e=e, s=s, f=f, sig=sig, wl=w & 32767, wh=w >> 15, asel=asel, jb=_jbits(js, cb, K), B=B,
                emin=emin, emax=emax)


def ns_pack(q, eps):
    """NormScale with a per-row epsilon (int64 (rows,))."""
    sig = (q * q).sum(dim=-1) + eps
    Eh = G.fdiv(G.bitlen(sig) - 15, 2)
    E = 2 * Eh
    Ep, En = E.clamp(min=0), (-E).clamp(min=0)
    delta = (sig >> Ep) << En
    rho = sig - ((sig >> Ep) << Ep)
    mu = G.rsqrt_table(q.device)[delta]
    qp = G.fdiv(q * mu.unsqueeze(-1) + (1 << 14), 1 << 15)
    return dict(qp=qp, Eh=Eh, Ep=Ep, pEp=mdl.pow2(Ep), pEn=mdl.pow2(En), pEh=tb.p2t(Eh).to(torch.int64),
                delta=delta, rho=rho, mu=mu, ng=(Eh < 0).to(torch.int64), eps=eps, sig=sig)


def satshift_pack(acc, k, bias, B):
    """(q, o, wh) of SatShift: k >= 1 elementwise."""
    mdl.check(((k >= 1).all()) & ((k <= 40).all()), "satshift: shift out of range")
    s = mdl.pow2(k)
    r = G.fdiv(acc + (s >> 1), s) + bias
    q = r.clamp(-B, B)
    o = torch.sign(r - q)
    w = torch.where(o != 0, o * (acc + s * bias) - (2 * B + 1) * (s >> 1) - (o == -1).to(torch.int64),
                    torch.zeros_like(acc))
    mdl.check(((w >= 0) & (w < (1 << 30))).all(), "satshift: saturation witness range")
    return dict(q=q, o=o, wh=w >> 15)


def div_pack(a, s, Fm):
    """Div: c = floor((2 F a + s) / (2 s))."""
    c = G.fdiv(2 * Fm * a + s, 2 * s)
    return c


def limbs(x):
    xh = G.fdiv(x, 1 << 12)
    return xh, x - (xh << 12)


# =================================================================== emitters
def star_tag(B):
    from . import gtables as gt
    return {127: tb.STAR8, 255: gt.STAR9W, 511: gt.STAR10, 2047: gt.STAR12, 8191: gt.STAR14, 16383: gt.STAR15}[B]


def rq_elem(db, a, q, e, s, B=127):
    """Elementwise Requant: Bnd(2a - 2sq + s, e + 1), q + B in [0, 2B + 1)."""
    d = db.dom
    d.lookup(e + 1, 2 * a - 2 * s * q + s)
    d.lookup(star_tag(B), q + B)


def rq_rows(ctx, db, pre, getr, Ktot, cb, asel_key, emin=0, emax=17, B=127, kb=1):
    """Per-row Requant minimality (row domain).  Ktot: blocks of the full row (index bits).
    kb > 1: the row domain has kb blocks (e.g. MoE slots); per-row values are (rows, kb) and
    their tensors have kb blocks (bit tensors: block i kb + b)."""
    # the minimality relation f (+-4 asel - (2B + 1) s ...) = 2^15 wh + wl < 2^30 holds over F_p: a forged
    # larger exponent would make it negative, and it must not wrap into [0, 2^30) (as for ShiftQ8 in llm.py)
    assert (2 * B + 1) << emax < P - (1 << 30), f"rq_rows {pre}: minimality relation may wrap mod p"
    tr = (lambda v: f32(v.T.contiguous())) if kb > 1 else f32
    c = {f: db.col(pre + f, (lambda f=f: tr(getr()[f])), R_blk(ctx, pre + f)) for f in RQ_F}
    nb = cb + max(0, (Ktot - 1).bit_length())
    bits = [db.col(pre + f"jb{i}", (lambda i=i: tr(getr()["jb"][i])), R_blk(ctx, pre + "jb", bmap=lambda b, i=i: i * kb + b))
            for i in range(nb)]
    asel = db.col(pre + "asel", lambda: tr(getr()["asel"]), R_virt(ctx, asel_key))
    d = db.dom
    e, s, f, sg, wl, wh = (c[x] for x in RQ_F)
    d.lookup(tb.POW, e + tb.POW_OFF, s)
    d.lookup(5, e - emin)
    d.lookup(5, emax - e)
    d.zero(f * (1 - f))
    d.zero((e - emin) * (1 - f))
    d.zero(sg * (1 - sg))
    W = 2 * B + 1
    d.zero(f * (sg * (4 * asel - W * s) + (1 - sg) * (-4 * asel - W * s - 1)) - (1 << 15) * wh - wl)
    d.lookup(15, wl)
    d.lookup(15, wh)
    for b in bits:
        d.zero(b * (1 - b))
    if Ktot & (Ktot - 1):
        js = bits[0]
        for i, b in enumerate(bits[1:], 1):
            js = js + (1 << i) * b
        d.lookup(24, (Ktot << cb) - 1 - js)
    return c


def ns_rows(ctx, db, pre, getn, sq_key, eps_tag, lu):
    """Per-row NormScale with a table epsilon: eps = EPS(lu); sq = sum q^2 is virtual (claim
    routed to sq_key, proved by the row-sum sumcheck)."""
    c = {f: db.col(pre + f, (lambda f=f: f32(getn()[f])), R_blk(ctx, pre + f)) for f in NS_F}
    sq = db.col(pre + "sq", lambda: f32(getn()["sig"] - getn()["eps"]), R_virt(ctx, sq_key))
    d = db.dom
    Eh, Ep, pEp, pEn, pEh, delta, rho, mu, ng, eps = (c[x] for x in NS_F)
    from . import gtables as gt
    sig = sq + eps
    d.lookup(eps_tag, lu + gt.EPS_LU, eps)
    d.lookup(tb.NPOW, 2 * Eh + 15, Ep, pEp, pEn, 1, ng)
    d.lookup(tb.POW, Eh + tb.POW_OFF, pEh)
    d.lookup(Ep, rho)
    d.lookup(16, ng * sig)
    d.lookup(tb.RSQ, delta - tb.RSQ_LO, mu)
    d.zero(pEn * sig - pEp * delta - rho)
    return c


def ns_elem(db, q, qp, mu):
    d = db.dom
    d.lookup(15, q * mu + (1 << 14) - (1 << 15) * qp)
    d.lookup(tb.STAR8, qp + 127)


def satshift_elem(db, acc, q, o, wh, k, pk, bias, B):
    """SatShift relation: k = shift (Poly, >= 1), pk = 2^k (Poly), bias (Poly)."""
    s = pk
    o2 = o * o
    u = acc + s * INV2 - s * (q - bias)
    w = o * (acc + s * bias) - (2 * B + 1) * s * INV2 - (o2 - o) * INV2 - (1 << 15) * wh
    d = db.dom
    d.lookup((1 - o2) * k + o2 * 15, (1 - o2) * u + o2 * w)
    d.lookup((1 - o2) * star_tag(B) + o2 * 15, (1 - o2) * (q + B) + o2 * wh)
    d.zero(o2 * o - o)
    d.zero(o2 * (q - B * o))


def sr_elem(db, acc, c, sr):
    """ShiftRound relation with per-row SR tuple columns sr (dict of Polys s, R, tR, tB, oB; with tA,
    oA, f for a shift that may be a left shift: the input bound |acc| < 2^(23+k) of tables.SRA)."""
    d = db.dom
    d.lookup(sr["tR"], acc + sr["R"] - sr["s"] * c)
    d.lookup(sr["tB"], c + sr["oB"])
    if "tA" in sr:
        d.lookup(sr["tA"], sr["f"] * acc + sr["oA"])


def sat_sr_pack(acc, k, kmax):
    """(y, o, wh) of y = clamp(ShiftRound(acc, k), AMIN, AMAX) for a per-row shift k (rows,) that may be a
    left shift; saturation only at k <= kmax.  The saturation witness o (acc + R) - 2^(23+k) - [o = -1]
    (R = 2^(k-1) for k >= 1, else 0) is >= 0 exactly when ShiftRound(acc, k) is beyond A on o's side."""
    c = G.gsr(acc, k.unsqueeze(1))
    y = G.moe_sat(c, k, kmax)
    o = torch.sign(c - y)
    kk = k.unsqueeze(1)
    Rr = torch.where(kk >= 1, 2 ** (kk - 1).clamp(min=0), torch.zeros_like(kk))
    w = torch.where(o != 0, o * (acc + Rr) - 2 ** (G.A_BITS + kk).clamp(min=0) - (o == -1).to(torch.int64),
                    torch.zeros_like(acc))
    mdl.check(((w >= 0) & (w < (1 << 30))).all(), "sat_sr: saturation witness range")
    return dict(y=y, o=o, wh=w >> 15)


def sat_sr_elem(db, acc, y, o, wh, sr, kmax):
    """y = clamp(ShiftRound(acc, k), AMIN, AMAX) with the per-row SR tuple sr (with the SRA fields).  o = 0:
    sr_elem's relations; o = +-1: y = AMAX or AMIN, the witness w = o (acc + R) - 2^23 s - [o = -1] in
    [0, 2^30) (15-bit wh and remainder), and tR <= kmax (wrap-free, glm_model.moe_sat_kmax)."""
    d = db.dom
    o2 = o * o
    w = o * (acc + sr["R"]) - (1 << G.A_BITS) * sr["s"] - (o2 - o) * INV2 - (1 << 15) * wh
    d.lookup((1 - o2) * sr["tR"] + o2 * 15, (1 - o2) * (acc + sr["R"] - sr["s"] * y) + o2 * w)
    d.lookup((1 - o2) * sr["tB"] + o2 * 15, (1 - o2) * (y + sr["oB"]) + o2 * wh)
    d.lookup(sr["tA"], (1 - o2) * (sr["f"] * acc + sr["oA"]))
    d.lookup(5, o2 * (kmax - sr["tR"]))
    d.zero(o2 * o - o)
    d.zero(o2 * (y - (1 << G.A_BITS) * o) + (o2 + o) * INV2)


def sr_tuple_rows(ctx, db, pre, getk, kexpr):
    """Per-row SR tuple of a dynamic shift k = kexpr, with the SRA input bound fields (k may be <= 0:
    the shift's element domain applies the bound, sr_elem)."""
    c = {f: db.col(pre + f, (lambda f=f: f32(sr_pack(getk())[f])), R_blk(ctx, pre + f)) for f in SRX_F}
    db.dom.lookup(tb.SR, *[c[f] for f in SR_F])
    db.dom.lookup(tb.SRA, c["k"], *[c[f] for f in SRA_F])
    db.dom.zero(c["k"] - (kexpr - tb.SR_KMIN))
    return c


def div_elem(db, a, s, c, Fm, cbits):
    """Div relation: rho = 2 F a + s - 2 s c in [0, 2 s), c in [0, 2^cbits)."""
    d = db.dom
    rho = 2 * Fm * a + s - 2 * s * c
    d.lookup(24, rho)
    d.lookup(24, 2 * s - 1 - rho)
    d.lookup(cbits, c)


def limb_elem(db, xh, xl):
    d = db.dom
    d.lookup(12, xh + (1 << 11))
    d.lookup(12, xl)


def satshift_elem_ext(db, acc, q, o, wh, k, pk, bias, B):
    """SatShift whose q range is enforced elsewhere (a table domain) or by two 16-bit bounds
    when B has no STAR table: only the saturation witness is range checked here."""
    s = pk
    o2 = o * o
    u = acc + s * INV2 - s * (q - bias)
    w = o * (acc + s * bias) - (2 * B + 1) * s * INV2 - (o2 - o) * INV2 - (1 << 15) * wh
    d = db.dom
    d.lookup((1 - o2) * k + o2 * 15, (1 - o2) * u + o2 * w)
    d.lookup(15, o2 * wh)
    d.zero(o2 * o - o)
    d.zero(o2 * (q - B * o))


def bound_elem(db, q, B, bits=16):
    """|q| <= B by two range lookups (B + q, B - q in [0, 2^bits))."""
    db.dom.lookup(bits, q + B)
    db.dom.lookup(bits, B - q)


def nu_rows(ctx, db, pre, getn, sq_key, eps_tag, lu, unit_tag, mb, s):
    """Per-row NormUnit: Sigma = sq + eps(lu) = 2^E delta + rho (E = 2 Eh), mu = UNIT(delta),
    the output shift k = mb + Eh - s with pk = 2^k (POW)."""
    F_ = ("Eh", "Ep", "pEp", "pEn", "delta", "rho", "mu", "ng", "eps", "k", "pk")
    c = {f: db.col(pre + f, (lambda f=f: f32(getn()[f])), R_blk(ctx, pre + f)) for f in F_}
    sq = db.col(pre + "sq", lambda: f32(getn()["sig"] - getn()["eps"]), R_virt(ctx, sq_key))
    from . import gtables as gt
    d = db.dom
    sig = sq + c["eps"]
    d.lookup(eps_tag, lu + gt.EPS_LU, c["eps"])
    d.lookup(tb.NPOW, 2 * c["Eh"] + 15, c["Ep"], c["pEp"], c["pEn"], 1, c["ng"])
    d.lookup(c["Ep"], c["rho"])
    d.lookup(16, c["ng"] * sig)
    d.lookup(unit_tag, c["delta"] - (1 << 14), c["mu"])
    d.zero(c["pEn"] * sig - c["pEp"] * c["delta"] - c["rho"])
    d.zero(c["k"] - (mb + c["Eh"] - s))
    d.lookup(tb.POW, c["k"] + tb.POW_OFF, c["pk"])
    return c


NU_F = ("Eh", "Ep", "pEp", "pEn", "delta", "rho", "mu", "ng", "eps", "k", "pk")


def sr_pub_cols(ctx, db, name, shifts, c):
    """Public per-column SR tuple (COL c) for a vector of shifts (k >= 0): dict of Polys."""
    from .llm import mle_host
    rows = torch.tensor([tb.sr_row(int(k)) for k in shifts.tolist()], dtype=torch.int64, device="cuda")
    out = {}
    K = rows.shape[0] >> c
    for i, f in enumerate(SR_F):
        v = rows[:, i]

        def fn(pt, v=v):
            Xr = v.reshape(K, -1)
            return np.stack([mle_host(ctx, Xr[b], pt) for b in range(K)], axis=1)
        out[f] = db.col(f"{name}.{f}", (lambda v=v: f32(v)), R_pub(ctx, fn), kind=COL, c=c)
    return out
