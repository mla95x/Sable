"""The integer function F_O for GLM-5.3-Flash (glm5_next), and the quantization program Q
that produces it from the checkpoint.

Every operation is an exact integer definition built from the gadgets of the spec
(Requant8, NormScale, ShiftRound, static saturating requantization, MulRound, SatAdd,
table lookups, Top-k, selection) plus two used only here:
  Div(a, s, F) = floor((2 F a + s) / (2 s))   exact rounded division, s >= 1 (Sinkhorn, pooling,
                                             router weights)
  NormUnit(y, c, s) = sat(ShiftRound(y mu, 20 + E/2 - s)), mu = floor(c 2^20 / sqrt(delta)) for
                                             Sum y^2 + 1 = 2^E delta + rho (L2Unit of the spec
                                             for c = 126.5, s = 0)
Tensors are int64 (any device); see glm_ref.py for the float model.

Formats (units: a value v "in units 2^e" stands for v 2^e):
  residual streams X (T, 4, d): units 2^-f_h, in A = [-2^23, 2^23)
  mHC logits: 12-bit static, units 2^-7; pre, post in units 2^-14, comb in units 2^-13
  matmul inputs: int8 rows from Requant8 + NormScale (exponent Eh enters the next shift)
  KDA: q^, k^ = NormUnit(., 64 sqrt 2) so that q^.k^ is in units 2^13; log-decay in units 2^-10
       nats; pseudo-values U 12-bit; state H in A, its 12-bit requantization per column
  MLA: absorbed into a latent MQA over the 512-dim normalized latent c^ (8-bit static);
       q~ = q W_kc (8-bit static, e_q + e_c = E_attn global); P = tau_exp in [0, 2^10]
  MoE: top-8 by 16-bit sigmoid scores + bias (ties to the smaller index); router weights in
       units 2^-11; the 9 active paths are summed in one accumulator per token
"""
import math
import os
import numpy as np
import weakref
import torch
import torch.nn.functional as F
from . import glm_ref as R
from .model import check as _check     # a device check: deferred inside model.deferred_checks()

A_BITS = 23
AMAX = (1 << A_BITS) - 1
AMIN = -(1 << A_BITS)
HC_E = 7                 # mHC logits in units 2^-7, 12-bit
HC_B = 8191              # mHC and pooling-gate logits: 14-bit (+-64), softmax inputs must not clip
KZ_B = 2047              # KDA decay / beta / gate logits: 12-bit (+-16), sigmoid inputs
KZ_ROW_MAX = -2          # KDA decay and gate logits: the row part Eh - e of their shift is at most this (honest
                         # <= -6), so their public column part is capped at kz_kmax - KZ_ROW_MAX (see kz_kmax)
# rows feeding the down / o_proj matmuls (int8 weights; |sum| <= B 127 K < p/2):
Y_B = 511                # 10-bit for K <= 12288 (dense down, KDA o_proj; MoE hidden, MLA numerators)
Y9_B = 255               # 9-bit for K <= 32768 (MoE merged down 9 x 2048, MLA absorbed o_proj 64 x 512)
KDA_C = 128              # chunk
KDA_SUB = 8              # sub-chunk
LAM_U = 10               # log-decay units 2^-10 nats
L2C = 128 * math.sqrt(2) # KDA q^, k^ scale: (q^ . k^) = 2^15 cos, |q^| <= 181
L2E = 15                 # log2(L2C^2)
# NormUnit factor precision mu = c 2^mb / sqrt(delta): its output shift k = mb + Eh - s with Eh <= 7 (NPOW)
# stays wrap-free, (2B + 1) 2^(k-1) + |y mu| < p - 2^30, i.e. k <= 22 (mu keeps 15 bits, delta has 14)
EH_MAX = 7               # NormScale / NormUnit row exponent: -15 <= 2 Eh <= 15 (NPOW)
EHQ_MAX = 5              # MLA q_resid NormScale exponent, proved per row (2048 int8 values: sum q^2 < 2^25)
X8 = 128                 # |x| of an int8 input (STAR8: [-127, 128])
QK_MB = 15               # KDA q^, k^ (c = L2C, s = 0, B = 181)
NU_MB = 16               # MLA latent and indexer key (c = 126.5, s = 1, B = 127)
QK_PRE = 2047            # KDA q, k: 12-bit per (token, head) before NormUnit
KX_B = 2047              # KDA conv inputs: 12-bit static per channel
KAP_SH = 4               # conv output kappa (|.| < 2^20) -> ShiftRound by 4 -> SiLU table (2^17 rows)
U_B = 16383              # pseudo-values U, 15-bit (units of v; v is 15-bit static)
P_FRAC = 2               # extra fractional bits of the prediction P over U
P_B = 1 << 19            # P in [-P_B, P_B) (the proof range-checks P + P_B in 20 bits)
H_B = 16383              # 15-bit requantization of the state, per column
EG = -9                  # SiLU gate input units (|c| <= 2^14: +-32)
EA = -11                 # SiLU output units (16-bit)
EUP = -11                # clamped up-projection units: |u| <= 10 * 2^11
R_E = 11                 # router logit units 2^-11 (+-16), 16-bit saturating
W_FRAC = 11              # router weights units 2^-11
KEYS_E = 0               # placeholder


# =================================================================== exact helpers
def fdiv(a, b):
    return torch.div(a, b, rounding_mode="floor")


def p2(e):
    if torch.is_tensor(e):
        return torch.ones_like(e, dtype=torch.int64) << e.to(torch.int64)
    return 1 << e


def gsr(x, k):
    """ShiftRound with a shift k in [-16, 24] (tensor or int): round(x / 2^k), exact left shift for k <= 0."""
    if not torch.is_tensor(k):
        k = torch.full_like(x, k)
    k = k.to(torch.int64)
    kp = k.clamp(min=0)
    return torch.where(k > 0, fdiv(x + (p2(kp) >> 1), p2(kp)), x * p2((-k).clamp(min=0)))


SATLOG = None          # dict: call site -> [saturated, total] when enabled (accuracy diagnostics)


def satshift(x, k, bias=0, B=127):
    """Static saturating requantization: clamp(ShiftRound(x, k) + bias, -B, B)."""
    r = gsr(x, k) + bias
    if SATLOG is not None:
        import inspect
        f = inspect.stack()[1]
        key = f"{f.function}:{f.lineno}"
        e = SATLOG.setdefault(key, [0, 0])
        e[0] += int((r.abs() > B).sum())
        e[1] += r.numel()
    return r.clamp(-B, B)


def div_round(a, s, Fm):
    """Div(a, s, F) = floor((2 F a + s) / (2 s)) for s >= 1."""
    _check((s >= 1).all(), "")
    return fdiv(2 * Fm * a + s, 2 * s)


def bitlen(x):
    e = torch.frexp(x.double()).exponent.to(torch.int64)
    return torch.where(x > 0, e, torch.zeros_like(e))


def requant(a, emin=0, emax=17, B=127):
    """least e in [emin, emax] with every a in [-(B + 1/2) 2^e, (B + 1/2) 2^e) over the last dim;
    q = round(a / 2^e).  (Requant8 for B = 127; 12-bit for B = 2047.)"""
    q, e, fits, inb = _requant(a, emin, emax, B)
    _check(fits, f"requant: exponent above {emax}")
    _check(inb, "")
    return q, e


def _requant(a, emin=0, emax=17, B=127):
    """requant without its host syncs: (q, e, fits, inb) with the two checks as device booleans."""
    m = torch.maximum(2 * a.max(dim=-1).values + 1, -2 * a.min(dim=-1).values)   # need m <= (2B+1) 2^e
    e = bitlen(fdiv(m + 2 * B, 2 * B + 1) - 1).clamp(emin, emax)      # least e: (2B+1) 2^e >= m
    fits = ((2 * B + 1) * p2(e) >= m).all()
    s = p2(e).unsqueeze(-1)
    q = fdiv(2 * a + s, 2 * s)
    return q, e, fits, (q.abs() <= B).all()


_TAB = {}


def _cached(key, dev, fn):
    k = (key, str(dev))
    if k not in _TAB:
        _TAB[k] = fn().to(dev)
    return _TAB[k]


def rsqrt_table(dev):
    def mk():
        out = torch.zeros(1 << 16, dtype=torch.int64)
        C2 = (127 << 15) ** 2
        for i in range(1, 1 << 16):
            out[i] = math.isqrt(C2 // i)
        return out
    return _cached("rsq", dev, mk)


EPS_CAP = 1 << 29


def eps_int(n, eps, lu):
    """The norm's epsilon in units of q^2 for rows whose q has real unit 2^lu (lu: int tensor):
    round(n eps 2^(-2 lu)), in [1, 2^29] (a public table indexed by lu)."""
    v = torch.round(n * eps * torch.pow(2.0, -2.0 * lu.double())).clamp(1, EPS_CAP)
    return v.to(torch.int64)


def normscale(q, eps=None):
    """Sigma = sum q^2 + eps = 2^E delta + rho, E = 2 Eh even, delta in [2^14, 2^16); q' = round(q mu / 2^15).
    eps: per-row integer epsilon (default 1)."""
    sig = (q * q).sum(dim=-1) + (1 if eps is None else eps)
    Eh = fdiv(bitlen(sig) - 15, 2)
    E = 2 * Eh
    Ep, En = E.clamp(min=0), (-E).clamp(min=0)
    delta = (sig >> Ep) << En
    _check(((delta >= 1 << 14) & (delta < 1 << 16)).all(), "")
    mu = rsqrt_table(q.device)[delta]
    qp = fdiv(q * mu.unsqueeze(-1) + (1 << 14), 1 << 15)
    _check((qp.abs() <= 127).all(), "")
    return qp, Eh


def unit_table(c, dev, mb=NU_MB):
    """mu(delta) = floor(c 2^mb / sqrt(delta)) for delta in [2^14, 2^16)."""
    def mk():
        d = torch.arange(1 << 16, dtype=torch.float64)
        out = torch.floor(c * (1 << mb) / torch.sqrt(d.clamp(min=1)))
        out[:1 << 14] = 0
        return out.to(torch.int64)
    return _cached(("unit", c, mb), dev, mk)


def normunit(y, c, s=0, B=127, eps=None, mb=NU_MB):
    """y * c / sqrt(||y||^2 + eps) (times 2^s), saturated to [-B, B]: exact NormUnit
    (mu has mb fractional bits: |y mu| < 2^29 needs mb = 16 for 12-bit y)."""
    sig = (y * y).sum(dim=-1) + (1 if eps is None else eps)
    Eh = fdiv(bitlen(sig) - 15, 2)
    E = 2 * Eh
    Ep, En = E.clamp(min=0), (-E).clamp(min=0)
    delta = (sig >> Ep) << En
    mu = unit_table(c, y.device, mb)[delta]
    return satshift(y * mu.unsqueeze(-1), (mb + Eh - s).unsqueeze(-1), 0, B)


def nu_wrap_free(c, mb, s, B, ymax):
    """NormUnit's SatShift relations stay below p - 2^30 for every proven row exponent Eh <= 7 (NPOW)."""
    from .field import P
    k = mb + 7 - s
    mu = int(torch.floor(torch.tensor(c * (1 << mb) / 2.0 ** 7, dtype=torch.float64)))     # delta >= 2^14
    return (2 * B + 1) * (1 << (k - 1)) + ymax * mu < P - (1 << 30) and mb - 7 - s >= 1


assert nu_wrap_free(L2C, QK_MB, 0, 181, QK_PRE + 1) and nu_wrap_free(126.5, NU_MB, 1, 127, 128)


F32_EXACT = 1 << 24      # float32 sums of integers are exact below this (TF32 off)


def _amax(x):
    return int(x.abs().max()) if x.numel() else 0


# Host bounds instead of device maxima in _exact / imm / ieinsum (ma, mb, bounds arguments: any host value
# >= max |x|, e.g. a Requant output's B, an int8 weight's 128, or the max of a whole tensor read once for its
# blocks).  Every path of _exact and _imm_i8 computes the same exact integers for any valid bound, so only the
# path taken may change.  ZK_EXACT_BOUNDS=0: the bounds are ignored (a device max per call).
EXACT_BOUNDS = os.environ.get("ZK_EXACT_BOUNDS", "1") != "0"
EXACT_CPU = False        # tests: imm / ieinsum take their GPU paths (_exact, int8) on the CPU as well
BOUND_CHECK = False      # tests: every host bound given to _exact / imm is checked against the device max


def amax_host(*xs):
    """max |x| of each tensor as host ints, with one synchronization for all (0 for an empty tensor)."""
    xs_ = [x for x in xs if x.numel()]
    if not xs_:
        return [0] * len(xs)
    v = iter(torch.stack([x.abs().max().to(torch.int64) for x in xs_]).tolist())
    return [next(v) if x.numel() else 0 for x in xs]


def _exact(fn, a, b, K, limbs=6, ma=None, mb=None):
    """fn(a, b) for integer tensors on the GPU with a bilinear fn contracting K terms, exactly: in float32
    when every partial sum is below 2^24 (|a| |b| K), else as float32 products over limbs of the operand
    with the larger entries (each limb's sums below 2^24, at most `limbs` of them), else in float64.
    ma, mb: optional host bounds on max |a|, max |b| (EXACT_BOUNDS), else read from the device."""
    if not EXACT_BOUNDS:
        ma = mb = None
    if BOUND_CHECK:
        assert (ma is None or _amax(a) <= ma) and (mb is None or _amax(b) <= mb), ("host bound", ma, mb)
    ma = _amax(a) if ma is None else int(ma)
    mb = _amax(b) if mb is None else int(mb)
    if torch.backends.cuda.matmul.allow_tf32 or ma * mb * K >= 1 << 53:
        return fn(a.double(), b.double()).round().to(torch.int64)
    if ma * mb * K < F32_EXACT:
        return fn(a.float(), b.float()).round().to(torch.int64)
    split_a = ma > mb
    mx, mo = (ma, mb) if split_a else (mb, ma)
    s_ = 23 - (mo * K).bit_length()                 # limb bits: mo 2^s K < 2^23
    if s_ >= 1:
        n = 1
        while (mx >> (s_ * (n - 1))) + 1 >= 1 << s_:   # the top limb (signed) stays below 2^s
            n += 1
        if n <= limbs:
            x = (a if split_a else b).to(torch.int64)
            o = (b if split_a else a).float()
            out = None
            for i in range(n):
                xi = x >> (s_ * i)
                if i < n - 1:
                    xi = xi & ((1 << s_) - 1)
                xi = xi.float()
                r = (fn(xi, o) if split_a else fn(o, xi)).round().to(torch.int64)
                out = r if out is None else out + (r << (s_ * i))
            return out
    return fn(a.double(), b.double()).round().to(torch.int64)


def ieinsum(eq, *ops, bounds=None):
    """Exact integer einsum (int64 operands, |partial sums| < 2^53): float32 on the GPU when exact (_exact),
    else float64.  bounds: optional host bounds (or None entries) on max |op| for _exact."""
    if ops[0].is_cuda or EXACT_CPU:
        if len(ops) == 2 and "." not in eq:
            ins, out = eq.split("->")
            sz = {}
            for term, o in zip(ins.split(","), ops):
                sz.update(zip(term, o.shape))
            K = 1
            for ch_ in set(ins.replace(",", "")) - set(out):
                K *= sz[ch_]
            ba, bb = bounds if bounds is not None else (None, None)
            return _exact(lambda x, y: torch.einsum(eq, x, y), ops[0], ops[1], K, ma=ba, mb=bb)
        return torch.einsum(eq, *[o.double() for o in ops]).round().to(torch.int64)
    return torch.einsum(eq, *ops)


def imm(a, W, ma=None):
    """Exact integer product of int tensors a (M, K) and W (K, N) (|sums| < 2^53).  ma: optional host bound
    on max |a| (EXACT_BOUNDS; read from the device at most once otherwise)."""
    if a.is_cuda or EXACT_CPU:
        if not EXACT_BOUNDS:
            ma = None
        if BOUND_CHECK and ma is not None:
            assert _amax(a) <= ma, ("host bound", ma)
        mw = 128 if EXACT_BOUNDS and W.dtype == torch.int8 else None      # int8 weights: |W| <= 128
        if a.shape[0] >= 32 and W.dtype == torch.int8 and W.shape[1] % 8 == 0 and a.shape[1] % 8 == 0:
            if ma is None:
                ma = int(a.abs().max())
            if ma <= 127 or _i8_limbs_ok(a, ma):
                return _imm_i8(a, W, ma)
        return _exact(lambda x, y: x @ y, a, W, a.shape[-1], ma=ma, mb=mw)
    return (a.double() @ W.double()).round().to(torch.int64)


def _i8_limbs_ok(a, ma):
    return ma < 1 << 20 and a.shape[1] * 128 * 128 < 1 << 31 and os.environ.get("ZK_IMM_LIMBS", "1") != "0"


def _imm_i8(a, W, ma):
    """a @ W by int8 products (int32 sums exact) for max |a| <= ma: one product for ma <= 127, else a in 7-bit
    int8 limbs (the top one signed), one product each: the same integers as _exact, which for wide a and long
    K falls back to float64 (MLA W_o: 9-bit a, K = 32768: ~3 s per 16K layer).  ma may exceed max |a|."""
    if ma <= 127:
        return torch._int_mm(a.to(torch.int8).contiguous(), W.T.contiguous().T).to(torch.int64)
    Wc = W.T.contiguous().T
    a = a.to(torch.int64)
    n = 1                                   # limbs: the top one (signed) within int8
    while (ma >> (7 * (n - 1))) > 127 or ((-ma) >> (7 * (n - 1))) < -128:
        n += 1
    out = None
    for i in range(n):
        li = a >> (7 * i)
        if i < n - 1:
            li = li & 127
        r = torch._int_mm(li.to(torch.int8).contiguous(), Wc).to(torch.int64)
        out = r if out is None else out + (r << (7 * i))
    return out


IMM_I8_CPU = False       # tests: run imm_b's int8 path (torch._int_mm) on the CPU as well


def imm_b(a, W, ma):
    """imm(a, W) given a host bound ma >= max |a|: the same exact integers without imm's host syncs (every path
    of imm is exact, so which one runs does not change the result).  Groups below 32 rows are padded with zero
    rows for torch._int_mm."""
    i8 = a.is_cuda or IMM_I8_CPU
    if i8 and W.dtype == torch.int8 and W.shape[1] % 8 == 0 and a.shape[1] % 8 == 0 \
            and (ma <= 127 or _i8_limbs_ok(a, ma)):
        n0 = a.shape[0]
        if n0 < 32:
            a = F.pad(a, (0, 0, 0, 32 - n0))
        return _imm_i8(a, W, ma)[:n0]
    return imm(a, W)


def moe_groups(ids, n):
    """The (token, slot) pairs of ids (T, K1) grouped by expert with one stable sort, row-major within an
    expert (the order of torch.where(ids == e)): (rows, slots, counts) with the per-expert counts on the host
    (the one host sync)."""
    K1 = ids.shape[1]
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=n).tolist()
    return order // K1, order % K1, counts


# =================================================================== tables
def tab_sig(dev, scale_bits, units=HC_E, B=None):
    """l in [-B, B] (units 2^-units) -> round(2^scale_bits sigmoid(l 2^-units)), indexed by l + B
    (B: HC_B for 14 bits (mHC), KZ_B for the KDA tables)."""
    B = (HC_B if scale_bits == 14 else KZ_B) if B is None else B

    def mk():
        l = torch.arange(-B, B + 1, dtype=torch.float64)
        return torch.round(torch.sigmoid(l / (1 << units)) * (1 << scale_bits)).to(torch.int64)
    return _cached(("sig", scale_bits, units, B), dev, mk)


def tab_cexp(dev, bits=13, units=HC_E, n=2 * HC_B + 1):
    """d in [0, n) -> round(2^bits exp(-d 2^-units))."""
    def mk():
        d = torch.arange(n, dtype=torch.float64)
        return torch.round(torch.exp(-d / (1 << units)) * (1 << bits)).to(torch.int64)
    return _cached(("cexp", bits, units, n), dev, mk)


HC_LB = round(128 * math.log(1e-6))      # HF's softmax floor 1e-6, units 2^-7 (-1768)
SP_LO = 1 << 14                           # SOFTP index offset: x in [-2^14, 2^11)


def tab_logs(dev):
    """S in [2^13, 2^15] -> round(128 ln(S 2^-13)), indexed by S - 2^13 (the log of a row-softmax normalizer)."""
    def mk():
        S = torch.arange(1 << 13, (1 << 15) + 1, dtype=torch.float64)
        return torch.round(128 * torch.log(S / (1 << 13))).to(torch.int64)
    return _cached("logs", dev, mk)


def tab_softp(dev):
    """x in [-2^14, 2^11) (units 2^-7) -> round(128 ln(1 + e^(x / 128))), indexed by x + 2^14."""
    def mk():
        x = torch.arange(-SP_LO, 1 << 11, dtype=torch.float64)
        return torch.round(128 * F.softplus(x / 128)).to(torch.int64)
    return _cached("softp", dev, mk)


def comb_first(L, dev):
    """Row softmax with HF's floor 1e-6, then the first column normalization, in the log domain
    (entries far below 2^-13 keep their relative precision: a column of tiny entries is renormalized
    as in float).  L (T, n, n) logits in units 2^-7.  Returns (Mx, E, lse, g, Mc, Fm, Fv, C0)."""
    Mx = L.max(dim=-1, keepdim=True).values
    E = tab_cexp(dev)[Mx - L]                                                 # row softmax numerators
    lse = Mx + tab_logs(dev)[E.sum(dim=-1, keepdim=True) - (1 << 13)]        # (T, n, 1)
    xg = L - lse - HC_LB
    _check(((xg >= -SP_LO).all()) & ((xg < 1 << 11).all()), "")
    g = tab_softp(dev)[xg + SP_LO]                                            # log(softmax + 1e-6) - HC_LB >= 0
    Mc = g.max(dim=-2, keepdim=True).values                                   # column max (T, 1, n)
    Fm = tab_cexp(dev)[Mc - g]
    Fv = tab_cexp(dev)[Mc]                                                    # the floor's share of the column eps
    C0 = div_round(Fm, Fm.sum(dim=-2, keepdim=True) + Fv, 1 << 13)
    return Mx, E, lse, g, Mc, Fm, Fv, C0


def tab_lam(dev, lb=-5.0):
    """z in [-2047, 2047] (units 2^-7) -> round(2^10 lb sigmoid(z / 128)) (log-decay, <= 0)."""
    def mk():
        z = torch.arange(-KZ_B, KZ_B + 1, dtype=torch.float64)
        return torch.round(lb * torch.sigmoid(z / (1 << HC_E)) * (1 << LAM_U)).to(torch.int64)
    return _cached(("lam", lb), dev, mk)


def tab_silu16(dev, eK, eY, n=1 << 16, B=32767):
    """kappa in [-n, n] (units 2^eK) -> clamp(round(SiLU(kappa 2^eK) 2^-eY), +-B), index kappa + n."""
    def mk():
        k = torch.arange(-n, n + 1, dtype=torch.float64) * 2.0 ** eK
        return torch.round(F.silu(k) * 2.0 ** -eY).clamp(-B, B).to(torch.int64)
    return _cached(("silu16", eK, eY, B), dev, mk)


def tab_silu_gate(dev, eG=EG, eA=EA, lim=10.0, n=1 << 14):
    """c in [-2^14, 2^14] (units 2^eG) -> round(SiLU(min(c 2^eG, lim)) 2^-eA) (16-bit)."""
    def mk():
        c = torch.arange(-n, n + 1, dtype=torch.float64) * 2.0 ** eG
        return torch.round(F.silu(c.clamp(max=lim)) * 2.0 ** -eA).to(torch.int64)
    return _cached(("silug", eG, eA, lim), dev, mk)


QD_D = KDA_SUB * 5 * (1 << LAM_U)     # |Delta| over a sub-chunk: 8 steps of at most 5 nats
QD_X = 181


def tab_qd(dev):
    """(Delta in [-QD_D, 0], x in [-181, 181]) -> round(x e^(Delta 2^-10)): a (QD_D + 1) x 363 grid
    (14.9M rows)."""
    def mk():
        dl = torch.arange(-QD_D, 1, dtype=torch.float64)
        x = torch.arange(-QD_X, QD_X + 1, dtype=torch.float64)
        return torch.round(x.unsqueeze(0) * torch.exp(dl / (1 << LAM_U)).unsqueeze(1)).to(torch.int64)
    return _cached("qd", dev, mk)


def qd(Delta, x):
    t = tab_qd(x.device)
    _check(((Delta <= 0) & (Delta >= -QD_D)).all(), "tau_qd: Delta out of range")
    return t[(Delta + QD_D), x + QD_X]


def tab_dec(dev):
    """Delta in [-2^20, 0] -> round(2^13 e^(Delta 2^-10)), indexed by -Delta."""
    def mk():
        dl = torch.arange(0, (1 << 20) + 1, dtype=torch.float64)
        return torch.round(torch.exp(-dl / (1 << LAM_U)) * (1 << 13)).to(torch.int64)
    return _cached("dec", dev, mk)


def dec(Delta):
    _check(((Delta <= 0) & (Delta >= -(1 << 20))).all(), "tau_dec: Delta out of range")
    return tab_dec(Delta.device)[-Delta]


def mul8(g, x):
    """tau_mul8(g, x) = round(x g / 2^13) for g in [0, 2^13], x in [-127, 127]."""
    return fdiv(2 * x * g + (1 << 13), 1 << 14)


def tab_exp(dev, E_attn, scale, n=1 << 24, bits=10):
    """x in [0, 2^24) -> round(2^bits exp(-x 2^E_attn scale)) (softmax; scale = 1/sqrt(d_qk))."""
    def mk():
        x = torch.arange(n, dtype=torch.float64)
        return torch.round(torch.exp(-x * (2.0 ** E_attn) * scale) * (1 << bits)).to(torch.int64)
    return _cached(("exp", E_attn, scale, n), dev, mk)


def tab_rsig(dev):
    """z in [-2^15, 2^15] (units 2^-11) -> (round(2^16 sigmoid), round(2^12 sigmoid)), index z + 2^15."""
    def mk():
        z = torch.arange(-(1 << 15), (1 << 15) + 1, dtype=torch.float64) / (1 << R_E)
        s = torch.sigmoid(z)
        return torch.stack([torch.round(s * (1 << 16)), torch.round(s * (1 << 12))], dim=1).to(torch.int64)
    return _cached("rsig", dev, mk)


# =================================================================== quantization helpers
def e_fit(v, B=127):
    """least e with max |v| <= B 2^e (v: a float max)."""
    return int(math.ceil(math.log2(max(float(v), 1e-30) / B)))


def _cap_cols(Wf, Wq, eW, e_min):
    """Columns of the float weight Wf whose exponent is below e_min requantized at e_min (int8, exponents)."""
    over = eW < e_min
    if not bool(over.any()):
        return Wq, eW
    e_new = torch.where(over, torch.full_like(eW, e_min), eW)
    return torch.round(Wf / torch.pow(2.0, e_new.to(Wf.dtype))).clamp(-127, 127).to(torch.int8), e_new


def ss_kfree(B, acc_max, bias_max=0):
    """The largest shift k of z = SatShift(acc, k, bias, B) whose relations stay below p - 2^30 (no wrap
    mod p, so a saturation or rounding claim cannot be forged): (2B + 1) 2^(k-1) + |acc| + 2^k |bias| <
    p - 2^30."""
    from .field import P
    k = 1
    while (2 * B + 1) * (1 << k) + acc_max + (1 << (k + 1)) * bias_max < P - (1 << 30):
        k += 1
    return k


def kz_kmax(bias_max, acc_bits=21, B=KZ_B):
    """The KDA decay / gate logits' wrap-free shift, |acc| < 2^acc_bits (int8 x int8 over 128 terms)."""
    return ss_kfree(B, 1 << acc_bits, bias_max)


def shift_sites(M, Ly):
    """The dynamic SatShift sites of layer Ly from its public fields: (name, public column part kc,
    proven maximum of the row part, B, |acc| bound, |bias| bound).  The row part is a NormScale / NormUnit
    exponent Eh <= EH_MAX (NPOW), the MLA q_resid's Ehq <= EHQ_MAX or the KDA logits' Eh - e <= KZ_ROW_MAX
    (per-row lookups); |acc| <= X8 x 127 x K (int8 inputs and weights over K terms)."""
    cfg = M.cfg
    d, A8 = cfg.d, X8 * 127
    out = [(f"hc.{s_}", hw["kc"], EH_MAX, HC_B, A8 * cfg.hc * d, int(hw["bias"].abs().max()))
           for s_, hw in zip("af", Ly.hc)]
    if Ly.moe:
        out += [("router", -R_E - Ly.eWr, EH_MAX, 1 << 15, A8 * d, 0),
                ("exp.g", EG - Ly.eWge, EH_MAX, 1 << 14, A8 * d, 0),
                ("exp.u", EUP - Ly.eWue, EH_MAX, 10 << -EUP, A8 * d, 0)]
    else:
        out += [("mlp.g", EG - Ly.eWg, EH_MAX, 1 << 14, A8 * d, 0),
                ("mlp.u", EUP - Ly.eWu, EH_MAX, 10 << -EUP, A8 * d, 0)]
    if Ly.mla:
        qr, kvr, ih, ihd, l = cfg.q_lora, cfg.kv_lora, cfg.ih, cfg.ihd, Ly.l
        o_iw = qr + kvr + ihd
        ape = torch.round(Ly.ape * (1 << HC_E)).to(torch.int64)
        out += [("mla.qt", M.E_attn - Ly.eWqk, EHQ_MAX, 127, A8 * qr, 0),
                ("mla.iq", M.cal.e[(l, "eiq")] - Ly.eWiq, EHQ_MAX, 127, A8 * qr, 0),
                ("mla.iw", M.cal.e[(l, "eiw")] - Ly.eWin[o_iw:o_iw + ih], EH_MAX, 127, A8 * d, 0),
                ("mla.ig", -HC_E - Ly.eWin[o_iw + ih:o_iw + ih + ihd], EH_MAX, HC_B, A8 * d, int(ape.abs().max()))]
    else:
        H, D = cfg.kh, cfg.kd
        w = H * D
        ob, og = 3 * w + D, 3 * w + D + H
        out += [(f"kda.x{nm}", Ly.conv[i][1] - Ly.eWin[i * w:(i + 1) * w], EH_MAX, KX_B, A8 * d, 0)
                for i, nm in enumerate("qkv")]
        out += [("kda.z", -HC_E - Ly.eWfb - int(Ly.eWin[3 * w:3 * w + D].max()), KZ_ROW_MAX, KZ_B, A8 * D,
                 int(torch.round(Ly.dt * (1 << HC_E)).abs().max())),
                ("kda.b", -HC_E - Ly.eWin[ob:ob + H], EH_MAX, KZ_B, A8 * d, 0),
                ("kda.g", -HC_E - Ly.eWgb - int(Ly.eWin[og:og + D].max()), KZ_ROW_MAX, KZ_B, A8 * D, 0)]
    return out


def check_shifts(M, Ly):
    """Every dynamic SatShift of layer Ly is wrap-free: max kc + row maximum <= ss_kfree (a verifier check
    on public values; the NormUnit sites are fixed, see nu_wrap_free)."""
    for name, kc, rmax, B, acc, bias in shift_sites(M, Ly):
        k, free = int(torch.as_tensor(kc).max()) + rmax, ss_kfree(B, acc, bias)
        if k > free:
            raise ValueError(f"layer {Ly.l} {name}: shift up to {k} beyond its wrap-free {free}")


def qcols(W, per_tensor=False, B=127):
    """W (K, N) float -> (int8 W, per-column exponent (N,) int64)."""
    m = W.abs().amax(dim=0) if not per_tensor else W.abs().max().expand(W.shape[1])
    e = torch.ceil(torch.log2(m.clamp(min=1e-30) / B)).to(torch.int64)
    Wq = torch.round(W / torch.pow(2.0, e.to(W.dtype))).clamp(-B, B)
    return Wq.to(torch.int8 if B <= 127 else torch.int32), e


def rot(d, seed=1234, dev="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, Rr = torch.linalg.qr(A)
    return (Q * torch.sign(torch.diagonal(Rr)).unsqueeze(0)).to(torch.float32).to(dev)


class Cal:
    """Static exponents: fixed on the calibration pass (max over the calibration data, plus a
    margin), read afterwards."""

    def __init__(self):
        self.e = {}
        self.on = False
        self.margin = 1.25

    def exp(self, key, real_absmax, B=127):
        if self.on:
            v = float(real_absmax) * self.margin
            e = e_fit(v, B)
            self.e[key] = max(self.e.get(key, -10**9), e)
        return self.e[key]

    def expv(self, key, real_absmax_vec, B=127):
        """Per-element exponents (tensor)."""
        if self.on:
            v = real_absmax_vec.double().clamp(min=1e-30) * self.margin
            e = torch.ceil(torch.log2(v / B)).to(torch.int64)
            old = self.e.get(key)
            self.e[key] = e if old is None else torch.maximum(old, e.to(old.device))
        return self.e[key]


# =================================================================== the model
class GLayer:
    pass


def _unregister(ptr):
    torch.cuda.cudart().cudaHostUnregister(ptr)


def pinned_empty(shape, dtype):
    """A page-locked host tensor of exactly its size: torch's pinned allocator rounds a block up to a
    power of two (a 2.26 GiB expert stack takes 4 GiB), so large ones are pageable memory registered
    with CUDA (unregistered when the tensor is collected)."""
    t = torch.empty(shape, dtype=dtype)
    nb = t.numel() * t.element_size()
    if nb < 1 << 26:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    t.view(-1).view(torch.uint8).zero_()          # faulting the pages in with parallel stores first halves the registration
    err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nb, 0)
    assert int(err) == 0, err
    weakref.finalize(t, _unregister, t.data_ptr())
    return t


def _to(x, dev, pin):
    if torch.is_tensor(x) and x.device.type == "meta":           # a light layer's matrix: shape only
        return x
    if torch.is_tensor(x):
        if dev == "cpu":
            if not pin or x.device.type == "cpu" and x.is_pinned():
                return x.cpu()
            h = pinned_empty(x.shape, x.dtype)                            # straight into pinned memory
            h.copy_(x)
            return h
        return x.to(dev, non_blocking=True)
    if isinstance(x, (list, tuple)):
        return type(x)(_to(v, dev, pin) for v in x)
    if isinstance(x, dict):
        return {k: _to(v, dev, pin) for k, v in x.items()}
    return x


def layer_to(Ly, dev, pin=True):
    """A copy of layer Ly with every tensor on dev (host copies pinned)."""
    out = GLayer()
    for k, v in vars(Ly).items():
        setattr(out, k, _to(v, dev, pin))
    return out


def update_small(dst, Ly):
    """dst (a host layer) takes Ly's fields other than its large matrices (BIG: kept, not re-copied)."""
    for k, v in vars(Ly).items():
        if k not in BIG or not torch.is_tensor(v):
            setattr(dst, k, _to(v, "cpu", True))


def on_host(Ly):
    return getattr(Ly, "Win", None) is not None and Ly.Win.device.type == "cpu"


# the large weight matrices of a layer; a light layer (light_layer) keeps everything else: the
# public parameters a verifier and the other ranks of a distributed prover need
BIG = ("Win", "Wo", "Wqk", "Wiq", "Wr", "Wge", "Wue", "Wde", "Wg", "Wu", "Wd")


def light_layer(Ly):
    """Ly with its large matrices as meta tensors (shape and dtype only)."""
    out = GLayer()
    for k, v in vars(Ly).items():
        if k in BIG and torch.is_tensor(v):
            v = torch.empty(v.shape, dtype=v.dtype, device="meta")
        setattr(out, k, _to(v, "cpu", False))
    out.light = True
    return out


class GModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.layers = []
        self.cal = Cal()


def _hc_weights(cfg, get, p, sub, Qr, dev):
    """mHC projection (n d, 24) int8 with column exponents; scales folded; bias in units 2^-7."""
    n, d = cfg.hc, cfg.d
    fn = get(p + f"hc_{sub}_fn").float().to(dev)                 # (24, n d)
    base = get(p + f"hc_{sub}_base").float().to(dev)
    sc = get(p + f"hc_{sub}_scale").float().to(dev)
    fnr = (fn.view(-1, n, d) @ Qr).reshape(fn.shape[0], n * d)    # read the rotated streams
    colscale = torch.cat([sc[0].expand(n), sc[1].expand(n), sc[2].expand(n * n)])
    W = fnr.T * colscale.unsqueeze(0) * (math.sqrt(n * d) / 127.0)
    Wq, eW = qcols(W)
    bias = torch.round(base * (1 << HC_E)).to(torch.int64)
    # the logits' shift k = kc + Eh <= wrap-free k (shift_sites): columns above it coarser
    Wq, eW = _cap_cols(W, Wq, eW, -HC_E - (ss_kfree(HC_B, X8 * 127 * n * d, int(bias.abs().max())) - EH_MAX))
    return dict(W=Wq, eW=eW, kc=-eW - HC_E, bias=bias)


def _lin(get, name, Qr, g, dev, sq):
    """Weight (out, in) reading the rotated, gain-fused, normalized residual: (in, out) float."""
    W = get(name).float().to(dev).T                                # (d, out)
    return sq * (Qr.T @ (g.unsqueeze(1) * W))


def quantize(cfg, get, calib_tokens, dev="cpu", f_h=None, seed=1234, verbose=False, layers=None,
             ref_check=False, host=False):
    """Q: checkpoint -> GModel, calibrating static exponents on calib_tokens (S,) layer by layer.
    host: keep each calibrated layer in pinned host memory (the full model does not fit a GPU)."""
    M = GModel(cfg)
    d = cfg.d
    Qr = rot(d, seed, dev)
    M.Qr_seed = seed
    emb = get("embed_tokens.weight").float().to(dev)
    if f_h is None:
        f_h = 20
    M.f_h = f_h
    M.emb = torch.round((emb @ Qr) * (1 << f_h)).clamp(AMIN, AMAX).to(torch.int32)
    del emb
    sq = math.sqrt(d) / 127.0
    M.cal.on = True
    X = embed(M, calib_tokens)
    for l in (range(cfg.L) if layers is None else layers):
        Ly = build_layer(M, get, l, Qr, dev, sq)
        X = layer_forward(M, Ly, X)
        M.layers.append(layer_to(Ly, "cpu") if host else Ly)
        del Ly
        if verbose:
            print(f"[Q] layer {l} max|X| {int(X.abs().max())} ({X.abs().max().item() / 2**f_h:.3f})", flush=True)
    gF = get("norm.weight").float().to(dev)
    Wlm = _lin(get, "lm_head.weight", Qr, gF, dev, sq)
    M.Wlm, e_ = qcols(Wlm, per_tensor=True)
    M.eWlm = int(e_[0])
    M.Kz = -8 - M.eWlm
    M.cal.on = False
    return M


def build_layer(M, get, l, Qr, dev, sq):
    cfg = M.cfg
    p = f"layers.{l}."
    Ly = GLayer()
    Ly.l = l
    Ly.mla = cfg.is_mla(l)
    Ly.moe = cfg.is_moe(l)
    Ly.hc = [_hc_weights(cfg, get, p, s_, Qr, dev) for s_ in ("attn", "ffn")]
    g1 = get(p + "input_layernorm.weight").float().to(dev)
    g2 = get(p + "post_attention_layernorm.weight").float().to(dev)
    a = p + "self_attn."
    if Ly.mla:
        _build_mla(M, Ly, get, a, Qr, g1, dev, sq)
    else:
        _build_kda(M, Ly, get, a, Qr, g1, dev, sq)
    if Ly.moe:
        _build_moe(M, Ly, get, p + "mlp.", Qr, g2, dev, sq)
    else:
        m = p + "mlp."
        # gate / up logits: k = (E - eW) + Eh <= wrap-free k (shift_sites); columns above it coarser
        for nm, E_, B in (("g", EG, 1 << 14), ("u", EUP, 10 << -EUP)):
            Wf = _lin(get, m + ("gate" if nm == "g" else "up") + "_proj.weight", Qr, g2, dev, sq)
            Wq, eW = qcols(Wf)
            Wq, eW = _cap_cols(Wf, Wq, eW, E_ - (ss_kfree(B, X8 * 127 * cfg.d) - EH_MAX))
            setattr(Ly, "W" + nm, Wq)
            setattr(Ly, "eW" + nm, eW)
        Ly.Wd, e_ = qcols(get(m + "down_proj.weight").float().to(dev).T @ Qr, per_tensor=True)
        Ly.eWd = int(e_[0])
    return Ly


# ------------------------------------------------------------------- embedding / head
def embed(M, tokens):
    h = M.emb[tokens.reshape(-1).to(M.emb.device)].to(torch.int64)
    return h.unsqueeze(1).expand(-1, M.cfg.hc, -1).contiguous()


def head(M, X, wit=None):
    """x = round(mean of the streams); RMSNorm; lm_head; logits in units 2^-8."""
    x = fdiv(X.sum(dim=1) + 2, 4)
    q, e = requant(x, 0, 19)
    qp, Eh = normscale(q, eps_int(M.cfg.d, M.cfg.eps, e - M.f_h))
    acc = imm(qp, M.Wlm)
    z = gsr(acc, (M.Kz + Eh).unsqueeze(-1))
    _check((z.abs() <= AMAX).all(), "")
    return z


# ------------------------------------------------------------------- mHC
def hc_pre(M, hw, X, wit=None):
    """(post (T, n) units 2^-14, comb (T, n, n) units 2^-13 [i source, j target], x (T, d))."""
    T, n, d = X.shape
    q, e = requant(X.reshape(T, n * d))
    qp, Eh = normscale(q, eps_int(n * d, M.cfg.eps, e - M.f_h))
    acc = imm(qp, hw["W"])
    l = satshift(acc, hw["kc"].unsqueeze(0) + Eh.unsqueeze(1), hw["bias"].unsqueeze(0), HC_B)
    ts = tab_sig(X.device, 14)
    pre = ts[l[:, :n] + HC_B]
    post = 2 * ts[l[:, n:2 * n] + HC_B]
    L = l[:, 2 * n:].reshape(T, n, n)
    Mx, E, lse, g, Mc, Fm, Fv, C = comb_first(L, X.device)
    for _ in range(M.cfg.sinkhorn - 1):
        C = div_round(C, C.sum(dim=-1, keepdim=True) + 1, 1 << 13)
        C = div_round(C, C.sum(dim=-2, keepdim=True) + 1, 1 << 13)
    x = fdiv((pre.unsqueeze(-1) * X).sum(dim=1) + (1 << 13), 1 << 14)
    if wit is not None:
        wit.update(hc_q=q, hc_e=e, hc_qp=qp, hc_Eh=Eh, hc_l=l, hc_E=E, hc_C=C, pre=pre, post=post)
    return post, C, x


def hc_post(post, C, X, y):
    s = (2 * C.unsqueeze(-1) * X.unsqueeze(2)).sum(dim=1) + post.unsqueeze(-1) * y.unsqueeze(1)
    return fdiv(s + (1 << 13), 1 << 14).clamp(AMIN, AMAX)


def rmsnorm_in(M, x):
    """x = sum_i pre_i X_i may exceed A (|x| < 2^25): exponents up to 19."""
    q, e = requant(x, 0, 19)
    qp, Eh = normscale(q, eps_int(M.cfg.d, M.cfg.eps, e - M.f_h))
    return qp, Eh


# ------------------------------------------------------------------- dense MLP
def mlp(M, Ly, qp, Eh):
    cal = M.cal
    accg = imm(qp, Ly.Wg)
    c = satshift(accg, (EG - Ly.eWg).unsqueeze(0) + Eh.unsqueeze(1), 0, 1 << 14)
    a = tab_silu_gate(qp.device)[c + (1 << 14)]
    accu = imm(qp, Ly.Wu)
    u1 = satshift(accu, (EUP - Ly.eWu).unsqueeze(0) + Eh.unsqueeze(1), 0, 10 << -EUP)
    qu, eu = requant(u1)
    m = a * qu
    qm, em = requant(m, B=Y_B)
    accd = imm(qm, Ly.Wd)
    # real y = accd 2^(eWd + em + eu + EUP + EA); in units 2^-f_h
    k = -(Ly.eWd + (em + eu) + EUP + EA + M.f_h)
    y = gsr(accd, k.unsqueeze(1))
    _check((y.abs() <= AMAX).all(), "MLP output outside A")
    return y


# ------------------------------------------------------------------- MoE
def _build_moe(M, Ly, get, m, Qr, g2, dev, sq):
    cfg = M.cfg
    Wr = _lin(get, m + "gate.weight", Qr, g2, dev, sq)
    Ly.Wr, Ly.eWr = qcols(Wr)
    Ly.rbias = torch.round(get(m + "gate.e_score_correction_bias").float().to(dev) * (1 << 16)).to(torch.int64)
    names = [f"experts.{e}." for e in range(cfg.E)] + ["shared_experts."]
    Wg, Wu, Wd, eg, eu, ed = [], [], [], [], [], []
    downs = []
    for nm in names:
        g_ = _lin(get, m + nm + "gate_proj.weight", Qr, g2, dev, sq)
        u_ = _lin(get, m + nm + "up_proj.weight", Qr, g2, dev, sq)
        a, ea = qcols(g_, per_tensor=True)
        b, eb = qcols(u_, per_tensor=True)
        Wg.append(a)
        Wu.append(b)
        eg.append(int(ea[0]))
        eu.append(int(eb[0]))
        downs.append(get(m + nm + "down_proj.weight").float().to(dev).T @ Qr)     # (de, d)
    # down: one exponent per expert (the per-slot scale omega absorbs it)
    for D in downs:
        ee = e_fit(float(D.abs().max()))
        Wd.append(torch.round(D / 2.0 ** ee).clamp(-127, 127).to(torch.int8))
        ed.append(ee)
    Ly.Wge = torch.stack(Wg)        # (E + 1, d, de)
    Ly.Wue = torch.stack(Wu)
    Ly.Wde = torch.stack(Wd)        # (E + 1, de, d)
    Ly.eWge = torch.tensor(eg, device=dev)
    Ly.eWue = torch.tensor(eu, device=dev)
    Ly.eWde = torch.tensor(ed, device=dev)
    Ly.eWdc = 0


def moe_sat_kmax(cfg):
    """The largest down shift at which the MoE output's saturation claim is wrap-free: its witness
    o (accd + R) - 2^(23+k) - [o = -1] stays above -(p - 2^30) for |accd| <= Y9_B x 127 x (topk_e + n_shared) de."""
    from .field import P
    acc = Y9_B * 127 * (cfg.topk_e + cfg.n_shared) * cfg.de
    k = -1
    while (1 << (A_BITS + k + 1)) + (1 << max(k, 0)) + 1 + acc < P - (1 << 30):
        k += 1
    assert k >= 0, "MoE output: no wrap-free saturation"
    return k


def moe_sat(c, k, kmax):
    """The MoE output saturates to A = [AMIN, AMAX], as the residual does (hc_post): a sink token's MoE
    output can exceed it.  Provable at shifts k <= kmax (gadgets.sat_sr_elem)."""
    sat = (c > AMAX) | (c < AMIN)
    assert not bool((sat.any(dim=1) & (k > kmax)).any()), f"MoE output saturates at a shift beyond {kmax}: not provable"
    return c.clamp(AMIN, AMAX)


def moe(M, Ly, qp, Eh, wit=None):
    """The MoE (ZK_MOE_OLD=1: the per-expert reference loop _moe_old, the same integers).  The (token, slot)
    pairs are grouped by expert with one sort and the bounds the products need are known on the host, so the
    layer syncs with the host a constant number of times instead of ~6 times per expert."""
    if os.environ.get("ZK_MOE_OLD", "0") != "0":
        return _moe_old(M, Ly, qp, Eh, wit)
    cfg = M.cfg
    T = qp.shape[0]
    dev = qp.device
    acc_r = imm(qp, Ly.Wr)
    z = satshift(acc_r, (-R_E - Ly.eWr).unsqueeze(0) + Eh.unsqueeze(1), 0, 1 << 15)
    rs = tab_rsig(dev)[z + (1 << 15)]
    s16, s12 = rs[..., 0], rs[..., 1]
    choice = s16 + Ly.rbias.unsqueeze(0)
    # top-k, ties to the smaller index: sort by (value desc, index asc)
    key = choice * (cfg.E + 1) + (cfg.E - torch.arange(cfg.E, device=dev)).unsqueeze(0)
    idx = torch.topk(key, cfg.topk_e, dim=-1).indices                       # (T, k)
    sw = s12.gather(1, idx)
    Ssum = sw.sum(dim=-1, keepdim=True)
    w = div_round(sw * int(round(cfg.rscale * 4)), Ssum + 1, 1 << (W_FRAC - 2))  # units 2^-11, rscale*4 integer
    # slots: k routed + shared (index E, weight 1.0)
    ids = torch.cat([idx, torch.full((T, 1), cfg.E, device=dev, dtype=torch.int64)], dim=1)   # (T, k+1)
    ww = torch.cat([w, torch.full((T, 1), 1 << W_FRAC, device=dev, dtype=torch.int64)], dim=1)
    K1 = ids.shape[1]
    de = cfg.de
    a_all = torch.empty((T, K1, de), dtype=torch.int64, device=dev)
    qu_all = torch.empty_like(a_all)
    eu_all = torch.empty((T, K1), dtype=torch.int64, device=dev)
    grows, gslot, cnt = moe_groups(ids, cfg.E + 1)
    ma = _amax(qp) if (qp.is_cuda or IMM_I8_CPU) else 0                     # one sync for every expert
    ok = torch.ones(2, dtype=torch.bool, device=dev)                         # requant's two checks
    # the (token, slot) pairs in expert order, in chunks of R pairs: per expert only the two products, the
    # elementwise and row-wise steps once per chunk (R bounds the chunk's temporaries)
    R = max(1, int(os.environ.get("ZK_MOE_CHUNK", 1 << 24)) // de)
    offs = [0]
    for n in cnt:
        offs.append(offs[-1] + n)
    e0 = 0
    for s0 in range(0, offs[-1], R):
        s1 = min(offs[-1], s0 + R)
        rows, slot = grows[s0:s1], gslot[s0:s1]
        accg = torch.empty((s1 - s0, de), dtype=torch.int64, device=dev)
        accu = torch.empty_like(accg)
        while offs[e0 + 1] <= s0:
            e0 += 1
        e = e0
        while e < len(cnt) and offs[e] < s1:
            a_, b_ = max(offs[e], s0), min(offs[e + 1], s1)
            if b_ > a_:
                x = qp[grows[a_:b_]]
                accg[a_ - s0:b_ - s0] = imm_b(x, Ly.Wge[e], ma)
                accu[a_ - s0:b_ - s0] = imm_b(x, Ly.Wue[e], ma)
            e += 1
        ide = ids[rows, slot]
        Er = Eh[rows]
        c = satshift(accg, ((EG - Ly.eWge[ide]) + Er).unsqueeze(1), 0, 1 << 14)
        a_all[rows, slot] = tab_silu_gate(dev)[c + (1 << 14)]
        u1 = satshift(accu, ((EUP - Ly.eWue[ide]) + Er).unsqueeze(1), 0, 10 << -EUP)
        qu, eu, fits, inb = _requant(u1)
        ok = ok & torch.stack([fits, inb])
        qu_all[rows, slot] = qu
        eu_all[rows, slot] = eu
        del accg, accu, c, u1, qu
    ok = ok.tolist()
    assert ok[0], "requant: exponent above 17"
    assert ok[1]
    m = a_all * qu_all
    qm, em = requant(m, B=Y_B)                                               # per (t, slot)
    # per-slot scale: real path output = sum_f qm Wd 2^(em + eu + EUP + EA + eWde(e) + eWdc) w 2^-11
    es = em + eu_all + Ly.eWde[ids]
    Et = es.max(dim=-1, keepdim=True).values
    om = gsr(ww, (Et - es).clamp(max=24))                                    # omega in units 2^-11 2^(es - Et)
    r = qm * om.unsqueeze(-1)                                                # (T, K1, de)
    q2, e2 = requant(r.reshape(T, K1 * de), B=Y9_B)                          # |q2| <= Y9_B (asserted)
    q2 = q2.reshape(T, K1, de)
    accd = torch.zeros((T, cfg.d), dtype=torch.int64, device=dev)
    o = 0
    for e, n in enumerate(cnt):
        if n == 0:
            continue
        rows, slot = grows[o:o + n], gslot[o:o + n]
        o += n
        accd.index_add_(0, rows, imm_b(q2[rows, slot], Ly.Wde[e], Y9_B))
    # real y = accd 2^(e2 + Et + EUP + EA - 11 + eWdc); units 2^-f_h
    k = -(Ly.eWdc + e2 + Et.squeeze(1) + EUP + EA - W_FRAC + M.f_h)
    y = moe_sat(gsr(accd, k.unsqueeze(1)), k, moe_sat_kmax(cfg))
    if wit is not None:
        wit.update(moe_idx=idx, moe_w=w)
    return y


def moe_expert_mm(qp, ids, W, out=None):
    """Per (token, slot): qp[t] @ W[ids[t, slot]], (T, K1, N) (or added over the slots into out (T, N) with
    index_add_ when out is given), grouped by expert with one host sync for the counts and one for max |qp|."""
    T, K1 = ids.shape
    grows, gslot, cnt = moe_groups(ids, W.shape[0])
    ma = _amax(qp) if (qp.is_cuda or IMM_I8_CPU) else 0
    res = torch.empty((T, K1, W.shape[2]), dtype=torch.int64, device=qp.device) if out is None else out
    o = 0
    for e, n in enumerate(cnt):
        if n == 0:
            continue
        rows, slot = grows[o:o + n], gslot[o:o + n]
        o += n
        if out is None:
            res[rows, slot] = imm_b(qp[rows], W[e], ma)
        else:
            res.index_add_(0, rows, imm_b(qp[rows, slot], W[e], ma))
    return res


def _moe_old(M, Ly, qp, Eh, wit=None):
    """The per-expert reference loop of moe (kept for A/B tests: ZK_MOE_OLD=1)."""
    cfg = M.cfg
    T = qp.shape[0]
    dev = qp.device
    acc_r = imm(qp, Ly.Wr)
    z = satshift(acc_r, (-R_E - Ly.eWr).unsqueeze(0) + Eh.unsqueeze(1), 0, 1 << 15)
    rs = tab_rsig(dev)[z + (1 << 15)]
    s16, s12 = rs[..., 0], rs[..., 1]
    choice = s16 + Ly.rbias.unsqueeze(0)
    # top-k, ties to the smaller index: sort by (value desc, index asc)
    key = choice * (cfg.E + 1) + (cfg.E - torch.arange(cfg.E, device=dev)).unsqueeze(0)
    idx = torch.topk(key, cfg.topk_e, dim=-1).indices                       # (T, k)
    sw = s12.gather(1, idx)
    Ssum = sw.sum(dim=-1, keepdim=True)
    w = div_round(sw * int(round(cfg.rscale * 4)), Ssum + 1, 1 << (W_FRAC - 2))  # units 2^-11, rscale*4 integer
    # slots: k routed + shared (index E, weight 1.0)
    ids = torch.cat([idx, torch.full((T, 1), cfg.E, device=dev, dtype=torch.int64)], dim=1)   # (T, k+1)
    ww = torch.cat([w, torch.full((T, 1), 1 << W_FRAC, device=dev, dtype=torch.int64)], dim=1)
    K1 = ids.shape[1]
    de = cfg.de
    a_all = torch.empty((T, K1, de), dtype=torch.int64, device=dev)
    qu_all = torch.empty_like(a_all)
    eu_all = torch.empty((T, K1), dtype=torch.int64, device=dev)
    for e in torch.unique(ids).tolist():
        rows, slot = torch.where(ids == e)
        accg = imm(qp[rows], Ly.Wge[e])
        c = satshift(accg, (EG - Ly.eWge[e]) + Eh[rows].unsqueeze(1), 0, 1 << 14)
        a_all[rows, slot] = tab_silu_gate(dev)[c + (1 << 14)]
        accu = imm(qp[rows], Ly.Wue[e])
        u1 = satshift(accu, (EUP - Ly.eWue[e]) + Eh[rows].unsqueeze(1), 0, 10 << -EUP)
        qu, eu = requant(u1)
        qu_all[rows, slot] = qu
        eu_all[rows, slot] = eu
    m = a_all * qu_all
    qm, em = requant(m, B=Y_B)                                               # per (t, slot)
    # per-slot scale: real path output = sum_f qm Wd 2^(em + eu + EUP + EA + eWde(e) + eWdc) w 2^-11
    es = em + eu_all + Ly.eWde[ids]
    Et = es.max(dim=-1, keepdim=True).values
    om = gsr(ww, (Et - es).clamp(max=24))                                    # omega in units 2^-11 2^(es - Et)
    r = qm * om.unsqueeze(-1)                                                # (T, K1, de)
    q2, e2 = requant(r.reshape(T, K1 * de), B=Y9_B)
    q2 = q2.reshape(T, K1, de)
    accd = torch.zeros((T, cfg.d), dtype=torch.int64, device=dev)
    for e in torch.unique(ids).tolist():
        rows, slot = torch.where(ids == e)
        accd.index_add_(0, rows, imm(q2[rows, slot], Ly.Wde[e]))
    # real y = accd 2^(e2 + Et + EUP + EA - 11 + eWdc); units 2^-f_h
    k = -(Ly.eWdc + e2 + Et.squeeze(1) + EUP + EA - W_FRAC + M.f_h)
    y = moe_sat(gsr(accd, k.unsqueeze(1)), k, moe_sat_kmax(cfg))
    if wit is not None:
        wit.update(moe_idx=idx, moe_w=w)
    return y


# ------------------------------------------------------------------- KDA
def _build_kda(M, Ly, get, a, Qr, g1, dev, sq):
    cfg = M.cfg
    H, D = cfg.kh, cfg.kd
    w = H * D
    Wq = _lin(get, a + "q_proj.weight", Qr, g1, dev, sq)
    Wk = _lin(get, a + "k_proj.weight", Qr, g1, dev, sq)
    Wv = _lin(get, a + "v_proj.weight", Qr, g1, dev, sq)
    Wfa = _lin(get, a + "f_a_proj.weight", Qr, g1, dev, sq)
    Wb = _lin(get, a + "b_proj.weight", Qr, g1, dev, sq)
    Wga = _lin(get, a + "g_a_proj.weight", Qr, g1, dev, sq)
    Ly.kin = torch.cat([Wq, Wk, Wv, Wfa, Wb, Wga], dim=1)
    Ly.Win, Ly.eWin = qcols(Ly.kin)
    del Ly.kin
    # conv weights (w, 1, 4): per-channel int8
    Ly.convf = [get(a + f"{nm}_conv1d.weight").float().to(dev).reshape(w, cfg.conv).T for nm in "qkv"]   # (4, w)
    Ly.conv = [None] * 3
    A = torch.exp(get(a + "A_log").float().to(dev))          # (H,)
    Wfb = get(a + "f_b_proj.weight").float().to(dev).T * A.repeat_interleave(D).unsqueeze(0)   # (D, w)
    Ly.Wfb, Ly.eWfb = qcols(Wfb)
    Ly.dt = get(a + "dt_bias").float().to(dev) * A.repeat_interleave(D)                       # z units real
    # the decay logit's shift k = kc + (Eh - efa), kc = -HC_E - eWfb - m_u per column: kc is capped at
    # kz_kmax - KZ_ROW_MAX by coarser exponents for the columns above it (heads with tiny A: their
    # weights' low bits fall below z's resolution), so that k <= kz_kmax (wrap-free) for every row
    Ly.kz_kmax = kz_kmax(int(torch.round(Ly.dt * (1 << HC_E)).abs().max()))
    m_u = int(Ly.eWin[3 * w:3 * w + D].max())
    Ly.Wfb, Ly.eWfb = _cap_cols(Wfb, Ly.Wfb, Ly.eWfb, -HC_E - m_u - (Ly.kz_kmax - KZ_ROW_MAX))
    # the output gate logit zg (no bias) the same way: k = kc + (Eh - ega) <= kz_kmax(0)
    Wgb = get(a + "g_b_proj.weight").float().to(dev).T
    Ly.Wgb, Ly.eWgb = qcols(Wgb)
    mg = int(Ly.eWin[3 * w + D + H:3 * w + 2 * D + H].max())
    Ly.Wgb, Ly.eWgb = _cap_cols(Wgb, Ly.Wgb, Ly.eWgb, -HC_E - mg - (kz_kmax(0) - KZ_ROW_MAX))
    gO = get(a + "o_norm.weight").float().to(dev)            # (D,)
    # o_proj reads sigma * RMSNorm(o) = qm 2^(em + Xt - 13) sqrt(D) / 127 (see kda)
    Wo = get(a + "o_proj.weight").float().to(dev).T          # (w, d)
    Wo = Wo * gO.repeat(H).unsqueeze(1) * (math.sqrt(D) / 127.0)
    Ly.Wo, e_ = qcols(Wo @ Qr, per_tensor=True)
    Ly.eWo = int(e_[0])


def kda(M, Ly, qp, Eh, wit=None, cache=None):
    """The KDA mixer on rows qp of one sequence.  cache (a dict; empty for the sequence's first rows): the rows
    are the next chunk of a sequence whose earlier rows went through this call with the same cache (the conv
    tail and the recurrence state are kept there); the same integers as one call on the whole sequence, since
    F_O is causal.  A chunk boundary must lie on the recurrence's KDA_C-row grid (asserted)."""
    cfg = M.cfg
    cal = M.cal
    if cache is not None:
        assert not cal.on and wit is None, "chunked KDA: calibration and witness runs take the whole sequence"
    T = qp.shape[0]
    H, D = cfg.kh, cfg.kd
    w = H * D
    dev = qp.device
    acc = imm(qp, Ly.Win)
    uacc = Ly.eWin.unsqueeze(0) - Eh.unsqueeze(1)            # acc units exponent (T, N)
    real = lambda x, u: x.double() * torch.pow(2.0, u.double())
    l = Ly.l
    ys = []
    for i, nm in enumerate("qkv"):
        cols = slice(i * w, (i + 1) * w)
        xa = acc[:, cols]
        if cal.on:
            # x^ exponent ex(c) >= needed, conv weight exponent ew(c) >= needed, ex + ew = eK common
            need = real(xa, uacc[:, cols]).abs().amax(dim=0)                  # (w,)
            exn = torch.ceil(torch.log2(need.clamp(min=1e-30) * cal.margin / KX_B)).to(torch.int64)
            ewn = torch.ceil(torch.log2(Ly.convf[i].abs().amax(dim=0).clamp(min=1e-30) / 127)).to(torch.int64)
            exn = torch.maximum(exn, exn.max() - 12)                          # dead channels
            ewn = torch.maximum(ewn, ewn.max() - 12)
            eK = int((exn + ewn).max())
            ex = torch.minimum(exn + (eK - exn - ewn) // 2, exn + 4)
            ew = eK - ex
            Wc = torch.round(Ly.convf[i] / torch.pow(2.0, ew.double()).float().unsqueeze(0)).clamp(-127, 127)
            Ly.conv[i] = (Wc.to(torch.int64), ex)
            cal.e[(l, nm, "eK")] = eK
        Wc, ex = Ly.conv[i]
        eK = cal.e[(l, nm, "eK")]
        xh = satshift(xa, (ex - Ly.eWin[cols]).unsqueeze(0) + Eh.unsqueeze(1), 0, KX_B)
        # causal depthwise conv: kappa[t] = sum_j W[j] x^[t - 3 + j] (within each sequence); a chunk reads
        # the last conv - 1 rows of x^ before it from the cache
        tail = None if cache is None else cache.get(("xh", i))
        xf = xh if tail is None else torch.cat([tail, xh])
        if cache is not None:
            cache[("xh", i)] = xf[-(cfg.conv - 1):].clone()
        kap = torch.zeros_like(xf)
        for j in range(cfg.conv):
            sh = cfg.conv - 1 - j
            if sh == 0:
                kap += Wc[j].unsqueeze(0) * xf
            else:
                kap[sh:] += Wc[j].unsqueeze(0) * xf[:-sh]
        kap = gsr(kap[xf.shape[0] - T:], KAP_SH)                                # units 2^(eK + KAP_SH)
        del xf
        if cal.on:
            sr = F.silu(kap.double() * 2.0 ** (eK + KAP_SH)).abs().max().item()
            cal.e[(l, nm, "eY")] = e_fit(sr * cal.margin, U_B)
        eY = cal.e[(l, nm, "eY")]
        _check((kap.abs() <= 1 << 16).all(), "")
        ys.append(tab_silu16(dev, eK + KAP_SH, eY, B=U_B)[kap + (1 << 16)])
    yq, yk, yv = (y.reshape(T, H, D) for y in ys)
    # q, k: 8-bit per (token, head), then unit vectors (the exponent cancels; HF's eps is 1e-6)
    q8, eq8 = requant(yq, 0, 17, QK_PRE)
    k8, ek8 = requant(yk, 0, 17, QK_PRE)
    qh = normunit(q8, L2C, 0, 181, eps=eps_int(1, 1e-6, eq8 + cal.e[(l, "q", "eY")]), mb=QK_MB)   # |.| <= 181
    kh = normunit(k8, L2C, 0, 181, eps=eps_int(1, 1e-6, ek8 + cal.e[(l, "k", "eY")]), mb=QK_MB)
    vh = yv                                                                       # 16-bit static
    # decay: f_a -> Requant8 -> f_b -> z (12-bit, units 2^-7) -> lambda
    o0 = 3 * w
    # f_a columns have their own exponents: aligned to the largest before Requant8
    fa_u = Ly.eWin[o0:o0 + D]
    # to keep one scale per row, f_a values are requantized after aligning columns to max exponent
    m_u = int(fa_u.max())
    fa_al = gsr(acc[:, o0:o0 + D], (m_u - fa_u).unsqueeze(0))
    qfa, efa = requant(fa_al)                                # units 2^(efa + m_u - Eh)
    accf = imm(qfa, Ly.Wfb)                                  # units 2^(eWfb + efa + m_u - Eh)
    bias_z = torch.round(Ly.dt * (1 << HC_E)).to(torch.int64)
    kz = (-HC_E - Ly.eWfb - m_u).unsqueeze(0) - (efa - Eh).unsqueeze(1)
    assert int(kz.max()) <= Ly.kz_kmax, "KDA decay logit shift beyond its wrap-free bound"
    z = satshift(accf, kz, bias_z.unsqueeze(0), KZ_B)
    lam = tab_lam(dev, cfg.gate_lb)[z + KZ_B].reshape(T, H, D)                # <= 0
    # beta
    ob = o0 + D
    zb = satshift(acc[:, ob:ob + H], (-HC_E - Ly.eWin[ob:ob + H]).unsqueeze(0) + Eh.unsqueeze(1), 0, KZ_B)
    beta = tab_sig(dev, 8)[zb + KZ_B]                                          # (T, H) in [0, 256]
    # output gate
    og = ob + H
    ga_u = Ly.eWin[og:og + D]
    mg = int(ga_u.max())
    ga_al = gsr(acc[:, og:og + D], (mg - ga_u).unsqueeze(0))
    qga, ega = requant(ga_al)
    accg = imm(qga, Ly.Wgb)
    kg = (-HC_E - Ly.eWgb - mg).unsqueeze(0) - (ega - Eh).unsqueeze(1)
    assert int(kg.max()) <= kz_kmax(0), "KDA gate logit shift beyond its wrap-free bound"
    zg = satshift(accg, kg, 0, KZ_B)
    sg = tab_sig(dev, 13)[zg + KZ_B].reshape(T, H, D)                          # [0, 2^13]
    # recurrence
    if cal.on:
        cal.e[(l, "eYv")] = cal.e[(l, "v", "eY")]
    z_o, st, ft = kda_chunks(qh, kh, vh, lam, beta, wit, cache)
    # output: Requant8 per head, NormUnit (126.5, with o_norm's epsilon), gate.
    # real o = z 2^(ft - L2E) (units of U = units of v: 2^eYv) / sqrt(D)
    qo, eo = requant(z_o)                                                      # (T, H, D)
    eYv = cal.e[(l, "v", "eY")]
    # o_norm: NormScale with the epsilon (|o| is mostly far below sqrt(eps): a scaling, not a
    # normalization), so the result keeps a per-(token, head) exponent: RMSNorm(o) = qn sqrt(D) 2^-Ehn / 127
    qn, Ehn = normscale(qo, eps_int(D * D, cfg.eps, eo + ft - L2E + eYv))
    g = sg * qn                                                                # units 2^-13
    Xt = (-Ehn).max(dim=1, keepdim=True).values                                # align heads
    wv = gsr(g, (Xt + Ehn).unsqueeze(-1))                                      # units 2^(Xt - 13) sqrt(D)/127
    qm, em = requant(wv.reshape(T, w), B=Y_B)
    acco = imm(qm, Ly.Wo)
    y = gsr(acco, -(Ly.eWo + em + Xt.squeeze(1) - 13 + M.f_h).unsqueeze(1))
    _check((y.abs() <= AMAX).all(), "KDA output outside A")
    if wit is not None:
        wit.update(kda_state=st)
    return y


def kda_chunk_step(q, k, v, lm, b, Hs, Hq, f):
    """One chunk of kda_chunks (n <= KDA_C rows: (n, H, D) q, k, v, lm; (n, H) b) from the state after the
    earlier chunks (Hs, its requantization Hq and exponents f): returns its outputs z and exponents ft and
    the state, advanced when the chunk is complete (a decoder resumes a partial chunk from the same state)."""
    n, H, D = q.shape
    dev = q.device
    C, SB = KDA_C, KDA_SUB
    Lam = torch.cumsum(lm, dim=0)                                  # Lambda_t (within chunk)
    pos = torch.arange(n, device=dev)
    sub = pos // SB
    Bm1 = sub * SB - 1                                             # B_t - 1 (local; -1 = before chunk)
    Es = torch.clamp(sub * SB + SB - 1, max=n - 1)                 # E_s
    zero = torch.zeros((1, H, D), dtype=torch.int64, device=dev)
    LamP = torch.cat([zero, Lam])                                  # LamP[i + 1] = Lambda_i, LamP[0] = 0
    LB = LamP[Bm1 + 1]                                             # Lambda_{B_t - 1}
    LE = Lam[Es]                                                   # Lambda_{E_s}
    qt = qd(Lam - LB, q)                                           # q~
    kq = qd(Lam - LB, k)                                           # k~ (query side)
    kt = qd(LE - Lam, k)                                           # k~ (key side)
    # decays between sub-chunks: G[b', b] = dec(Lambda_{B_b' - 1} - Lambda_{E_b}), b < b'
    nb = (n + SB - 1) // SB
    LBb = LamP[torch.arange(nb, device=dev) * SB]                  # Lambda at end of sub-chunk b'-1
    LEb = Lam[torch.clamp(torch.arange(nb, device=dev) * SB + SB - 1, max=n - 1)]
    Gd = LBb.unsqueeze(1) - LEb.unsqueeze(0)                       # (nb', nb, H, D)
    tri = (torch.arange(nb, device=dev).unsqueeze(1) > torch.arange(nb, device=dev).unsqueeze(0))
    G = torch.where(tri[..., None, None], dec(torch.where(tri[..., None, None], Gd, torch.zeros_like(Gd))),
                    torch.zeros_like(Gd))
    # scores A_ts
    Gt = G[sub]                                                    # (n, nb, H, D): G[b(t), b]
    qv = mul8(Gt, qt.unsqueeze(1))                                 # q^(b)_t
    kv = mul8(Gt, kq.unsqueeze(1))
    ktb = kt.reshape(nb, -1, H, D) if n % SB == 0 else None
    Aq = torch.zeros((H, n, n), dtype=torch.int64, device=dev)
    Ak = torch.zeros((H, n, n), dtype=torch.int64, device=dev)
    for bb in range(nb):
        s0, s1 = bb * SB, min(n, bb * SB + SB)
        ks = kt[s0:s1]                                             # (m, H, D)
        # cross sub-chunk: t in later sub-chunks
        t0 = s1
        if t0 < n:
            Aq[:, t0:, s0:s1] = ieinsum("thc,shc->hts", qv[t0:, bb], ks)
            Ak[:, t0:, s0:s1] = ieinsum("thc,shc->hts", kv[t0:, bb], ks)
        # same sub-chunk pairs
        ts_ = torch.arange(s0, s1, device=dev)
        dl = Lam[s0:s1].unsqueeze(1) - Lam[s0:s1].unsqueeze(0)     # (t, s, H, D)
        ok = ts_.unsqueeze(1) >= ts_.unsqueeze(0)
        dl = torch.where(ok[..., None, None], dl, torch.zeros_like(dl))
        xq = qd(dl, q[s0:s1].unsqueeze(1).expand_as(dl))
        xk = qd(dl, k[s0:s1].unsqueeze(1).expand_as(dl))
        kk = k[s0:s1].unsqueeze(0)
        Aq[:, s0:s1, s0:s1] = torch.where(ok.unsqueeze(0), ieinsum("tshc,tshc->hts", xq, kk.expand_as(xq)), 0)
        Ak[:, s0:s1, s0:s1] = torch.where((ts_.unsqueeze(1) > ts_.unsqueeze(0)).unsqueeze(0),
                                          ieinsum("tshc,tshc->hts", xk, kk.expand_as(xk)), 0)
    # row requantization over the causal part
    cq = pos.unsqueeze(1) >= pos.unsqueeze(0)
    ck = pos.unsqueeze(1) > pos.unsqueeze(0)
    Aqh, eq = requant(Aq.masked_fill(~cq, 0))                      # (H, n, n), (H, n)
    Akh, ek = requant(Ak.masked_fill(~ck, 0))
    # state side
    d0 = dec(LB)                                                   # decay chunk start -> B_t - 1
    q0 = mul8(d0, qt)
    k0 = mul8(d0, kq)
    SQ = ieinsum("thc,hcj->thj", q0, Hq)                      # (n, H, D)
    SK = ieinsum("thc,hcj->thj", k0, Hq)
    fmax = f.max(dim=1).values                                     # (H,)
    U = kda_pseudo(Akh.permute(1, 0, 2), SK, v, b, ek.T, f)
    # outputs: z = SR(SQ, f_t - 7 - f_j) + SR(INq, f_t - eq_t), f_t = max(7 + fmax, eq_t)
    INq = ieinsum("hts,shj->thj", Aqh, U)
    ft = torch.maximum(7 + fmax.unsqueeze(0), eq.T)               # (n, H)
    z = gsr(SQ, (ft.unsqueeze(-1) - 7 - f.unsqueeze(0))) + gsr(INq, (ft - eq.T).unsqueeze(-1))
    # state update at the end of a complete chunk
    if n == C:
        kend = mul8(dec(Lam[n - 1].unsqueeze(0) - LE), kt)           # (n, H, D)
        KV = ieinsum("shc,shj->hcj", kend, U)
        d1 = dec(Lam[n - 1])                                       # (H, D) per channel c
        Hs = mulround(Hs, d1.unsqueeze(-1), 13) + gsr(KV, 7)
        _check((Hs.abs() <= AMAX).all(), "KDA state outside A")
        Hq_f, fh = requant(Hs.reshape(H, D * D), 0, 17, H_B)      # one exponent per (chunk, head)
        Hq, f = Hq_f.reshape(H, D, D), fh.unsqueeze(1)
    return z, ft, Hs, Hq, f


def kda_state_in(st, H, D, dev):
    """The recurrence state (Hs, Hq, f) a chunk starts from: zero for a sequence's first rows, else the state
    the cache st kept after the earlier rows (which must have ended on the KDA_C-row grid)."""
    if st is not None:
        assert not st.get("kda_open"), "KDA: a chunk boundary off the 128-row recurrence grid"
        if "kda_rec" in st:
            return st["kda_rec"]
    Hs = torch.zeros((H, D, D), dtype=torch.int64, device=dev)       # state H[c, j]
    return Hs, torch.zeros_like(Hs), torch.zeros((H, 1), dtype=torch.int64, device=dev)


def kda_chunks(qh, kh, vh, lam, beta, wit=None, st=None):
    """Chunked gated delta rule in integers.  qh, kh (T, H, D) in [-181, 181] with q^.k^ in
    units 2^15; vh (T, H, D) 15-bit; lam (T, H, D) <= 0 (units 2^-10 nats); beta (T, H) in
    [0, 256].  Returns z (T, H, D) (aligned outputs; one exponent per row) and the last state.
    st (a cache dict, kda): the rows continue a sequence from the state kept there, which is updated."""
    T, H, D = qh.shape
    dev = qh.device
    C, SB = KDA_C, KDA_SUB
    if T % C == 0 and qh.is_cuda:
        return kda_vec(qh, kh, vh, lam, beta, st)
    z = torch.zeros((T, H, D), dtype=torch.int64, device=dev)
    fts = torch.zeros((T, H), dtype=torch.int64, device=dev)
    Hs, Hq, f = kda_state_in(st, H, D, dev)                           # state H[c, j], its 12-bit requant, exponents
    for c0 in range(0, T, C):
        c1 = min(T, c0 + C)
        z[c0:c1], fts[c0:c1], Hs, Hq, f = kda_chunk_step(qh[c0:c1], kh[c0:c1], vh[c0:c1], lam[c0:c1], beta[c0:c1],
                                                         Hs, Hq, f)
    if st is not None:
        st["kda_rec"] = (Hs, Hq, f)                  # after the last complete chunk
        st["kda_open"] = T % C != 0                  # a partial chunk: no later rows can follow
    return z, Hs, fts


def kda_vec(qh, kh, vh, lam, beta, st=None):
    """kda_chunks for T a multiple of KDA_C, vectorized over chunks (glm.kda_wit's computation without
    its witness): the scores of every chunk by blocks of chunks, then only the state recurrence
    (requant, SQ / SK, kda_pseudo, state update) chunk by chunk.  Same integers as kda_chunks.
    st: as kda_chunks (the state a later chunk starts from: Hs and its requantization, as kda_chunk_step)."""
    T, H, D = qh.shape
    dev = qh.device
    C, SB = KDA_C, KDA_SUB
    nch, NJ = T // C, T // SB
    X = lambda A: A.reshape(nch, C, H, D)
    lc = torch.cumsum(lam.reshape(NJ, SB, H, D), dim=1)                # Lambda' within the sub-chunk
    S = lc[:, -1]                                                       # (NJ, H, D) sub-chunk totals
    S16 = S.reshape(nch, 16, H, D)
    Pj = torch.cumsum(S16, dim=1) - S16                                 # prefix before sub-chunk j
    Ptot = S16.sum(dim=1)                                               # (nch, H, D)
    lcf = lc.reshape(T, H, D)
    qt = qd(lcf, qh)
    kq = qd(lcf, kh)
    kt = qd(S.repeat_interleave(SB, dim=0) - lcf, kh)
    d0 = dec(Pj.reshape(NJ, H, D)).repeat_interleave(SB, dim=0)
    de = dec((Ptot.unsqueeze(1) - Pj - S16).reshape(NJ, H, D)).repeat_interleave(SB, dim=0)
    d1 = dec(Ptot)
    jj = torch.arange(16, device=dev)
    tri = (jj.unsqueeze(1) > jj.unsqueeze(0))[None, :, :, None, None]   # (j, b): b < j
    Gd = Pj.unsqueeze(2) - (Pj + S16).unsqueeze(1)                      # (nch, j, b, H, D)
    Gm = torch.where(tri, dec(torch.where(tri, Gd, torch.zeros_like(Gd))), torch.zeros_like(Gd))
    del Gd
    q0, k0, kend = mul8(d0, qt), mul8(d0, kq), mul8(de, kt)
    ii = torch.arange(SB, device=dev)
    le = (ii.unsqueeze(1) >= ii.unsqueeze(0))[None, :, :, None, None]
    lt = (ii.unsqueeze(1) > ii.unsqueeze(0))[None, :, :, None, None]
    Aq = torch.empty((nch, H, C, C), dtype=torch.int64, device=dev)
    Ak = torch.empty_like(Aq)
    khJ = kh.reshape(NJ, SB, H, D)
    nb = max(1, 1024 // C)                                              # chunks per block
    for c0 in range(0, nch, nb):
        c1 = min(nch, c0 + nb)
        t0, t1, j0, j1 = c0 * C, c1 * C, c0 * C // SB, c1 * C // SB
        tt = torch.arange(t0, t1, device=dev)
        jt_ = (tt >> 3) & 15
        Gt = Gm[tt >> 7, jt_]                                           # (tb, b, H, D)
        vmask = (jj.unsqueeze(0) < jt_.unsqueeze(1))[:, :, None, None]
        QVb = torch.where(vmask, mul8(Gt, qt[t0:t1].unsqueeze(1)), torch.zeros_like(Gt))
        KVb = torch.where(vmask, mul8(Gt, kq[t0:t1].unsqueeze(1)), torch.zeros_like(Gt))
        del Gt
        ktb = X(kt)[c0:c1].reshape(c1 - c0, 16, SB, H, D)
        Aq[c0:c1] = ieinsum("ctbhd,cbihd->chtbi", QVb.reshape(c1 - c0, C, 16, H, D), ktb).reshape(c1 - c0, H, C, C)
        Ak[c0:c1] = ieinsum("ctbhd,cbihd->chtbi", KVb.reshape(c1 - c0, C, 16, H, D), ktb).reshape(c1 - c0, H, C, C)
        del QVb, KVb, ktb
        lcJ = lc[j0:j1]
        dl = lcJ.unsqueeze(2) - lcJ.unsqueeze(1)                        # Lambda'_i - Lambda'_i'
        z0 = torch.zeros_like(dl)
        qJ = qh.reshape(NJ, SB, 1, H, D)[j0:j1].expand_as(dl)
        kJ = kh.reshape(NJ, SB, 1, H, D)[j0:j1].expand_as(dl)
        XQb = torch.where(le, qd(torch.where(le, dl, z0), qJ), z0)
        XKb = torch.where(lt, qd(torch.where(lt, dl, z0), kJ), z0)
        del dl, z0
        sq = ieinsum("jabhd,jbhd->jhab", XQb, khJ[j0:j1]).reshape(c1 - c0, 16, H, SB, SB)
        sk = ieinsum("jabhd,jbhd->jhab", XKb, khJ[j0:j1]).reshape(c1 - c0, 16, H, SB, SB)
        for j in range(16):                                             # same-sub-chunk blocks
            sl_ = slice(SB * j, SB * j + SB)
            Aq[c0:c1, :, sl_, sl_] += sq[:, j]
            Ak[c0:c1, :, sl_, sl_] += sk[:, j]
        del XQb, XKb
    Aqh, eq = requant(Aq.permute(0, 2, 1, 3).reshape(T, H, C))         # rows (t, h)
    Akh, ek = requant(Ak.permute(0, 2, 1, 3).reshape(T, H, C))
    del Aq, Ak
    Aqh, Akh = Aqh.reshape(nch, C, H, C), Akh.reshape(nch, C, H, C)     # [ch][t][h][s]
    eq, ek = eq.reshape(nch, C, H), ek.reshape(nch, C, H)
    U = torch.empty((nch, C, H, D), dtype=torch.int64, device=dev)
    SQ = torch.empty_like(U)
    fexp = torch.zeros((nch, H), dtype=torch.int64, device=dev)
    Hs, Hq, f0 = kda_state_in(st, H, D, dev)
    fexp[0] = f0.reshape(H)
    hmax = torch.zeros((), dtype=torch.int64, device=dev)
    vX, bX = X(vh), beta.reshape(nch, C, H)
    for ch in range(nch):
        if ch:
            Hq_f, fe = requant(Hs.reshape(H, D * D), 0, 17, H_B)
            Hq, fexp[ch] = Hq_f.reshape(H, D, D), fe
        SQ[ch] = ieinsum("thc,hcj->thj", X(q0)[ch], Hq)
        SK = ieinsum("thc,hcj->thj", X(k0)[ch], Hq)
        U[ch] = kda_pseudo(Akh[ch], SK, vX[ch], bX[ch], ek[ch], fexp[ch].unsqueeze(1))
        KVs = ieinsum("shc,shj->hcj", X(kend)[ch], U[ch])
        Hs = mulround(Hs, d1[ch].unsqueeze(-1), 13) + gsr(KVs, 7)
        hmax = torch.maximum(hmax, Hs.abs().max())
    assert int(hmax) <= AMAX, "KDA state outside A"
    if st is not None:
        Hq_f, fe = requant(Hs.reshape(H, D * D), 0, 17, H_B)
        st["kda_rec"] = (Hs, Hq_f.reshape(H, D, D), fe.unsqueeze(1))
        st["kda_open"] = False
    INq = ieinsum("cths,cshj->cthj", Aqh, U)
    ft = torch.maximum(7 + fexp.unsqueeze(1), eq)                        # (nch, C, H)
    z = gsr(SQ, (ft - 7 - fexp.unsqueeze(1)).unsqueeze(-1)) + gsr(INq, (ft - eq).unsqueeze(-1))
    return z.reshape(T, H, D), Hs, ft.reshape(T, H)


_KDA_U = {}


def kda_pseudo(A, SK, v, b, ek, f, aux=False):
    """The pseudo-values U (n, H, D) of one chunk, sequentially over t: A (n, H, n) [t][h][s] the requantized
    key scores, SK (n, H, D), v (n, H, D), b (n, H), ek (n, H) the score row exponents, f (H, 1) the state
    exponent.  P = pred in units U 2^-P_FRAC: SK 2^(f + 7 - 13) + INk 2^(ek - 13).  aux: also INk and P.
    On the GPU one kernel per chunk (cuda/kda_u.cu); a token-by-token loop elsewhere."""
    n, H, D = SK.shape
    if SK.is_cuda:
        from . import kern
        if not _KDA_U:
            _KDA_U["f"] = kern.file_module("kda_u.cu", 4).get_function("kda_u")
        assert n <= KDA_C and A.dtype == torch.int64
        SK, v, b, f = (x.to(torch.int64).contiguous() for x in (SK, v, b, f.reshape(H)))
        U = torch.empty((n, H, D), dtype=torch.int64, device=SK.device)
        INk = torch.empty_like(U) if aux else None
        Pp = torch.empty_like(U) if aux else None
        ek = ek.to(torch.int64)
        err = torch.zeros(1, dtype=torch.int32, device=SK.device)
        z = np.int64(0)
        kern.launch(_KDA_U["f"], H, D, [
            kern.ptr(A), np.int64(A.stride(0)), np.int64(A.stride(1)), np.int64(A.stride(2)),
            kern.ptr(SK), kern.ptr(v), np.int64(H * D), np.int64(D),
            kern.ptr(b), np.int64(b.stride(0)), np.int64(b.stride(1)),
            kern.ptr(ek), np.int64(ek.stride(0)), np.int64(ek.stride(1)), kern.ptr(f),
            kern.ptr(U), kern.ptr(INk) if aux else z, kern.ptr(Pp) if aux else z,
            np.int32(n), np.int32(L2E), np.int32(P_FRAC), np.int64(P_B), np.int64(U_B), kern.ptr(err)])
        assert int(err) == 0, "KDA prediction out of range"
        return (U, INk, Pp) if aux else U
    U = torch.zeros((n, H, D), dtype=torch.int64, device=SK.device)
    INk, Pp = torch.zeros_like(U), torch.zeros_like(U)
    for t in range(n):
        ink = ieinsum("hs,shj->hj", A[t, :, :t], U[:t]) if t else torch.zeros((H, D), dtype=torch.int64, device=SK.device)
        Pt = gsr(SK[t], (L2E - 7 - P_FRAC) - f) + gsr(ink, (L2E - P_FRAC - ek[t]).unsqueeze(1))
        _check(((Pt >= -P_B) & (Pt < P_B)).all(), "KDA prediction out of range")
        U[t] = satshift(b[t].unsqueeze(1) * ((v[t] << P_FRAC) - Pt), 8 + P_FRAC, 0, U_B)
        INk[t], Pp[t] = ink, Pt
    return (U, INk, Pp) if aux else U


def mulround(x, y, k):
    """round(x y / 2^k) without forming x y: x = 2^12 xh + xl."""
    xh = fdiv(x, 1 << 12)
    xl = x - (xh << 12)
    t = fdiv(xl * y, 1 << 12)
    Hh = xh * y + t
    return gsr(Hh, k - 12)


# ------------------------------------------------------------------- MLA
def _build_mla(M, Ly, get, a, Qr, g1, dev, sq):
    cfg = M.cfg
    nh, qk, vd, kvr, qr = cfg.nh, cfg.qk, cfg.vd, cfg.kv_lora, cfg.q_lora
    Wqa = _lin(get, a + "q_a_proj.weight", Qr, g1, dev, sq)               # (d, 1536)
    Wkva = _lin(get, a + "kv_a_proj_with_mqa.weight", Qr, g1, dev, sq)    # (d, 512)
    x = a + "indexer."
    Wik = _lin(get, x + "wk.weight", Qr, g1, dev, sq)                     # (d, 128)
    Wiw = _lin(get, x + "weights_proj.weight", Qr, g1, dev, sq) * cfg.ih ** -0.5   # (d, 32)
    Wig = _lin(get, x + "index_kpool_compress_gate", Qr, g1, dev, sq)     # (d, 128)
    Ly.Win, Ly.eWin = qcols(torch.cat([Wqa, Wkva, Wik, Wiw, Wig], dim=1))
    gq = get(a + "q_a_layernorm.weight").float().to(dev)
    gkv = get(a + "kv_a_layernorm.weight").float().to(dev)
    sqq = math.sqrt(qr) / 127.0
    Wqb = get(a + "q_b_proj.weight").float().to(dev).view(nh, qk, qr)     # (nh, qk, qr)
    Wkvb = get(a + "kv_b_proj.weight").float().to(dev).view(nh, qk + vd, kvr)
    Wkc, Wvc = Wkvb[:, :qk], Wkvb[:, qk:]                                  # (nh, qk, kvr), (nh, vd, kvr)
    # q~_h = c-space query: (qr) -> (kvr) per head, times the latent gain
    Wqk = torch.einsum("hkr,hkc->hrc", Wqb, Wkc) * gkv.view(1, 1, kvr)    # (nh, qr, kvr)
    Wqk = sqq * gq.view(1, qr, 1) * Wqk
    Ly.Wqk, Ly.eWqk = qcols(Wqk.permute(1, 0, 2).reshape(qr, nh * kvr))
    Wiq = get(x + "wq_b.weight").float().to(dev).T                         # (qr, ih ihd)
    Ly.Wiq, Ly.eWiq = qcols(sqq * gq.unsqueeze(1) * Wiq)
    # absorbed output: n_h (normalized latent average, kvr) -> d
    Wo = get(a + "o_proj.weight").float().to(dev).view(cfg.d, nh, vd)     # (d, nh, vd)
    Woa = torch.einsum("dhv,hvc->hcd", Wo, Wvc) * gkv.view(1, kvr, 1)     # (nh, kvr, d)
    Woa = Woa * (math.sqrt(kvr) / (126.5 * 2 ** LAT_S))                   # reads c^ (not c_norm)
    Ly.Wo, e_ = qcols(Woa.reshape(nh * kvr, cfg.d) @ Qr, per_tensor=True)
    Ly.eWo = int(e_[0])
    Ly.knw = get(x + "k_norm.weight").float().to(dev)
    Ly.knb = get(x + "k_norm.bias").float().to(dev)
    Ly.ape = get(x + "index_kpool_compress_ape").float().to(dev)          # (kpool, ihd)


LAT_S = 1       # c^ = NormUnit(latent, 126.5, 1): about 11 RMS units, saturating at 127 (11 RMS)
IK_S = 1        # k^ = NormUnit(LayerNorm key, 126.5, 1): about 5.7 sigma before saturating at 127


# diagnostics: a list collects each MLA call's selected pools (T, npool) bool when set
SEL_LOG = None


def _mlat():
    """ZK_MLAT=1: MLA forward section times (GPU-synchronized), printed per layer."""
    if os.environ.get("ZK_MLAT") != "1":
        return None
    import time
    t = [time.time()]

    def mark(what, out=[]):
        torch.cuda.synchronize()
        now = time.time()
        out.append(f"{what} {now - t[0]:.2f}")
        t[0] = now
        return out
    return mark


def _mla_sparse(qt, ch, top, valid, P_, texp, p0=0):
    """mla's attention (Dd, N) over each row's selected keys only: its kk top pools (valid ones) and the tail of its
    own partial pool, gathered, instead of all T keys under the mask.  The masked entries add 0 to D and N and
    never reach the row maximum, so the integers are the same (ZK_MLA_CHECK=1 asserts it against the dense form).
    16K: 2051 keys per row instead of 16384.  p0: the position of the first query row (a chunk; ch: every key)."""
    T, nh, kvr = qt.shape
    dev = qt.device
    kk = top.shape[1]
    tq = p0 + torch.arange(T, device=dev)
    keys_p = (top.unsqueeze(-1) * P_ + torch.arange(P_, device=dev)).reshape(T, kk * P_)
    vm_p = torch.gather(valid, 1, top).repeat_interleave(P_, dim=1)
    j = torch.arange(P_ - 1, device=dev)
    keys_t = (tq.unsqueeze(1) - j).clamp(min=0)
    vm_t = j.unsqueeze(0) < ((tq + 1) % P_).unsqueeze(1)
    vm = torch.cat([vm_p, vm_t], 1)
    idx = torch.where(vm, torch.cat([keys_p, keys_t], 1), torch.zeros((), dtype=torch.int64, device=dev))
    K = idx.shape[1]
    Dd = torch.empty((nh, T), dtype=torch.int64, device=dev)
    N = torch.empty((T, nh, kvr), dtype=torch.int64, device=dev)
    tb = max(1, (1 << 26) // (K * kvr))                                       # rows per block (gather ~0.5 GiB)
    neg = torch.full((), -(1 << 40), dtype=torch.int64, device=dev)
    zero = torch.zeros((), dtype=torch.int64, device=dev)
    for t0 in range(0, T, tb):
        rs = slice(t0, min(T, t0 + tb))
        g = ch[idx[rs]]                                                       # (b, K, kvr)
        a_ = _exact(lambda x, y: torch.bmm(x, y.transpose(1, 2)), qt[rs], g, kvr)   # (b, nh, K)
        m = vm[rs].unsqueeze(1)
        mh = torch.where(m, a_, neg).max(dim=-1, keepdim=True).values
        xd = (mh - a_).clamp(0, (1 << 24) - 1)
        p_ = torch.where(m, texp[xd], zero)
        Dd[:, rs] = p_.sum(dim=-1).T
        N[rs] = _exact(torch.bmm, p_, g, K)
        del g, a_, m, mh, xd, p_
    return Dd, N


def mla(M, Ly, qp, Eh, wit=None, cache=None):
    """The MLA mixer on rows qp of one sequence.  cache (a dict; empty for the sequence's first rows): the rows
    are the next chunk of a sequence whose earlier rows went through this call with the same cache (every
    row's latent and the complete pools' keys are kept there); the same integers as one call on the whole
    sequence (F_O is causal; the top-k order does not depend on the number of pools).  A chunk boundary must
    lie on the pool grid (asserted)."""
    tm = _mlat()
    cfg = M.cfg
    cal = M.cal
    l = Ly.l
    T = qp.shape[0]
    dev = qp.device
    nh, kvr, qr, ih, ihd, P_ = cfg.nh, cfg.kv_lora, cfg.q_lora, cfg.ih, cfg.ihd, cfg.kpool
    p0 = 0                                       # the first row's position in its sequence
    if cache is not None:
        assert not cal.on and wit is None, "chunked MLA: calibration and witness runs take the whole sequence"
        p0 = cache.get("mla_n", 0)
        assert p0 % P_ == 0, "MLA: a chunk boundary inside an index pool"
    acc = imm(qp, Ly.Win)
    u = Ly.eWin.unsqueeze(0) - Eh.unsqueeze(1)
    o = 0

    def cols(n_):
        nonlocal o
        s_ = slice(o, o + n_)
        o += n_
        return s_
    cq, ckv, cik, ciw, cig = cols(qr), cols(kvr), cols(ihd), cols(ih), cols(ihd)

    def aligned(s_):
        """columns of acc in one exponent per row (max column exponent)."""
        mu_ = int(Ly.eWin[s_].max())
        return gsr(acc[:, s_], (mu_ - Ly.eWin[s_]).unsqueeze(0)), mu_
    # q_resid: RMSNorm (gain fused into W_qk, W_iq)
    xa, mu_ = aligned(cq)
    qq, eqq = requant(xa)
    qr8, Ehq = normscale(qq, eps_int(qr, cfg.eps, eqq + mu_ - Eh))
    assert int(Ehq.max()) <= EHQ_MAX, "MLA q_resid norm exponent beyond EHQ_MAX"
    # latent c^: RMSNorm at a static scale
    xa, mu_c = aligned(ckv)
    qc, ec_ = requant(xa)
    ch = normunit(qc, 126.5, LAT_S, eps=eps_int(kvr, cfg.eps, ec_ + mu_c - Eh), mb=NU_MB)                                     # (T, kvr), ~ 22.4 c_norm
    # q~ per head (static, e_q(h) + e_c = E_attn)
    accq = imm(qr8, Ly.Wqk)                                             # units 2^(eWqk - Ehq)
    e_c = math.log2(math.sqrt(kvr) / (126.5 * 2 ** LAT_S))             # c_norm = c^ 2^e_c (not integral)
    if cal.on:
        rq = accq.double() * torch.pow(2.0, (Ly.eWqk.unsqueeze(0) - Ehq.unsqueeze(1)).double())
        cal.e[(l, "eq")] = torch.tensor([e_fit(rq[:, h * kvr:(h + 1) * kvr].abs().max().item() * cal.margin)
                                         for h in range(nh)], device=dev)
    eqh = cal.e[(l, "eq")]
    if not hasattr(M, "E_attn") or cal.on:
        M.E_attn = int(eqh.max()) if not hasattr(M, "E_attn") else max(M.E_attn, int(eqh.max()))
    eqo = (M.E_attn + torch.zeros(nh, dtype=torch.int64, device=dev)).repeat_interleave(kvr)
    qt = satshift(accq, (eqo - Ly.eWqk).unsqueeze(0) + Ehq.unsqueeze(1), 0, 127).view(T, nh, kvr)
    # ---- indexer
    acci = imm(qr8, Ly.Wiq)
    if cal.on:
        ri = acci.double() * torch.pow(2.0, (Ly.eWiq.unsqueeze(0) - Ehq.unsqueeze(1)).double())
        cal.e[(l, "eiq")] = e_fit(ri.abs().max().item() * cal.margin)
    eiq = cal.e[(l, "eiq")]
    iq = satshift(acci, (eiq - Ly.eWiq).unsqueeze(0) + Ehq.unsqueeze(1), 0, 127).view(T, ih, ihd)
    # key: LayerNorm(wk x) with weight and bias, static 8-bit
    xa, mu_k = aligned(cik)
    q8, e8 = requant(xa)
    cen = ihd * q8 - q8.sum(dim=1, keepdim=True)                        # 128 (k - mean), |.| < 2^15
    qk8, e2k = requant(cen)
    nk = normunit(qk8, 126.5, IK_S, eps=eps_int(ihd, 1e-6, e2k + e8 + mu_k - Eh - 7), mb=NU_MB)                                     # ~ 22.4 (k - mean) / std
    kreal_scale = math.sqrt(ihd) / (126.5 * 2 ** IK_S)
    if cal.on:
        kr = nk.double() * kreal_scale * Ly.knw.double() + Ly.knb.double()
        cal.e[(l, "eik")] = e_fit(kr.abs().max().item() * cal.margin)
    eik = cal.e[(l, "eik")]
    # k^ = round(nk w' + b') with w' = w kreal_scale 2^-eik as an integer multiplier 2^12
    if cal.on:
        Ly.ikw = torch.round(Ly.knw * kreal_scale * 2.0 ** (-eik + 12)).to(torch.int64)
        Ly.ikb = torch.round(Ly.knb * 2.0 ** -eik).to(torch.int64)
    ik = satshift(nk * Ly.ikw.unsqueeze(0), 12, Ly.ikb.unsqueeze(0), 127)              # (T, ihd)
    # head weights (static, 8-bit), straight from the accumulator (per-column shift)
    if cal.on:
        cal.e[(l, "eiw")] = e_fit((acc[:, ciw].double() * torch.pow(2.0, u[:, ciw].double())).abs().max().item()
                                  * cal.margin)
    eiw = cal.e[(l, "eiw")]
    iw = satshift(acc[:, ciw], (eiw - Ly.eWin[ciw]).unsqueeze(0) + Eh.unsqueeze(1), 0, 127)   # (T, ih)
    # pooling gate logits (14-bit, units 2^-7), ape as a bias per position in pool
    ape = torch.round(Ly.ape * (1 << HC_E)).to(torch.int64)                            # (P, ihd)
    pos = (p0 + torch.arange(T, device=dev)) % P_
    gl = satshift(acc[:, cig], (-HC_E - Ly.eWin[cig]).unsqueeze(0) + Eh.unsqueeze(1), ape[pos], HC_B)   # (T, ihd)
    npool = T // P_
    glp = gl[:npool * P_].view(npool, P_, ihd)
    Mx = glp.max(dim=1, keepdim=True).values
    Ep = tab_cexp(dev)[Mx - glp]                                                        # (npool, P, ihd)
    Kp = div_round((Ep * ik[:npool * P_].view(npool, P_, ihd)).sum(dim=1), Ep.sum(dim=1), 1)   # pooled key
    Tk = p0 + T                                  # keys: every row up to the chunk's last
    if cache is not None:                        # the earlier rows' latents and pools, then the chunk's
        if p0:
            ch = torch.cat([cache["mla_ch"], ch])
            Kp = torch.cat([cache["mla_Kp"], Kp])
        cache["mla_ch"], cache["mla_Kp"], cache["mla_n"] = ch, Kp, Tk
        npool = Kp.shape[0]
    if tm:
        tm("proj")
    # scores: c = SR(q . K, 10), relu, I = sum_h w r  (|I| < 2^23)
    I = torch.empty((T, npool), dtype=torch.int64, device=dev)
    tb = max(1, (1 << 26) // max(1, iq.shape[1] * npool))                  # query rows per block
    for t0 in range(0, T, tb):
        rs = slice(t0, min(T, t0 + tb))
        cs = gsr(ieinsum("thc,pc->thp", iq[rs], Kp), 10)
        I[rs] = ieinsum("th,thp->tp", iw[rs], cs.clamp(min=0))
        del cs
    if tm:
        tm("index")
    tq = p0 + torch.arange(T, device=dev)       # the query rows' positions
    nvis = (tq + 1) // P_
    valid = torch.arange(npool, device=dev).unsqueeze(0) < nvis.unsqueeze(1)
    kp = cfg.topk // P_
    key = torch.where(valid, I * (npool + 1) + (npool - torch.arange(npool, device=dev)).unsqueeze(0),
                      torch.full_like(I, -(1 << 62)))
    kk = min(kp, npool)
    sel = torch.zeros((T, npool), dtype=torch.bool, device=dev)
    if kk:
        top = torch.topk(key, kk, dim=-1).indices
        sel.scatter_(1, top, True)
        sel &= valid
    if SEL_LOG is not None:
        SEL_LOG.append(sel.cpu())
    # the attention over the selected keys only (_mla_sparse) when they are at most half of T and no witness
    # needs the mask; ZK_MLA_SPARSE=0: always dense; ZK_MLA_CHECK=1: both, asserted equal
    chk = os.environ.get("ZK_MLA_CHECK") == "1"
    sparse = bool(kk) and wit is None and 2 * kk * P_ <= Tk and os.environ.get("ZK_MLA_SPARSE", "1") != "0"
    if not sparse or chk:
        mask = sel.repeat_interleave(P_, dim=1)
        if mask.shape[1] < Tk:
            mask = torch.cat([mask, torch.zeros((T, Tk - mask.shape[1]), dtype=torch.bool, device=dev)], dim=1)
        tail = (tq + 1) % P_
        rq = tq - p0                                                          # rows of the chunk
        for j in range(P_ - 1):
            ok = j < tail
            mask[rq[ok], tq[ok] - j] = True
    if tm:
        tm("topk+mask")
    # ---- attention over the selected latents (latent MQA)
    M.attn_scale = 2.0 ** e_c / math.sqrt(cfg.qk)
    texp = tab_exp(dev, M.E_attn, M.attn_scale)
    assert int(texp[(1 << 24) - 1]) == 0, "tau_exp of the masked input must be 0"
    nh_, kvr_ = qt.shape[1], ch.shape[1]
    if sparse:
        Dd_s, N_s = _mla_sparse(qt, ch, top, valid, P_, texp, p0)
        if not chk:
            Dd, N = Dd_s, N_s
    Dd = torch.empty((nh_, T), dtype=torch.int64, device=dev) if not sparse or chk else Dd     # (nh, T)
    N = torch.empty((T, nh_, kvr_), dtype=torch.int64, device=dev) if not sparse or chk else N  # (T, nh, kvr)
    tb = max(1, (1 << 26) // (nh_ * Tk))                                      # query rows per block
    for t0 in (range(0, T, tb) if not sparse or chk else ()):
        rs = slice(t0, min(T, t0 + tb))
        a_ = ieinsum("thc,jc->htj", qt[rs], ch)                                   # (nh, tb, T)
        mk = mask[rs].unsqueeze(0)
        mh = torch.where(mk, a_, torch.full_like(a_, -(1 << 40))).max(dim=-1, keepdim=True).values
        xd = (mh - a_).clamp(0, (1 << 24) - 1)
        p_ = torch.where(mk, texp[xd], torch.zeros_like(a_))
        Dd[:, rs] = p_.sum(dim=-1)
        N[rs] = ieinsum("htj,jc->thc", p_, ch)
        del a_, mk, mh, xd, p_
    if sparse and chk:
        assert torch.equal(Dd, Dd_s) and torch.equal(N, N_s), f"MLA sparse attention differs (layer {l})"
        print(f"[mla] layer {l}: sparse attention equal to dense", flush=True)
    if tm:
        tm("attn" + (" (sparse)" if sparse else ""))
    _check((N.abs() < 1 << 29).all(), "")
    nq, en = requant(N, B=Y_B)                                                # (T, nh, kvr), (T, nh)
    # omega_th = recip(delta) 2^(en - E_D - G_t): D = 2^E_D delta + rho, delta in [2^15, 2^16)
    E_D = bitlen(Dd).T - 16                                                   # (T, nh)
    delta = (Dd.T >> E_D.clamp(min=0)) << (-E_D).clamp(min=0)
    recip = fdiv(torch.full_like(delta, 1 << 32), delta)                      # 17-bit
    ex = en - E_D
    Gt = ex.max(dim=1, keepdim=True).values
    om = gsr(recip, 2 + (Gt - ex))                                            # <= 2^15
    r = nq * om.unsqueeze(-1)
    q2, e2 = requant(r.reshape(T, nh * kvr), B=Y9_B)
    acco = imm(q2, Ly.Wo)
    # o_h = N_h / D_h (units of c^; the factor to c_norm is in W_o): N = nq 2^en,
    # 1/D = recip 2^-(32 + E_D), om = recip 2^(ex - Gt - 2) -> o_h = r 2^(Gt - 30) = q2 2^(e2 + Gt - 30)
    y = gsr(acco, -(M.f_h + Ly.eWo + e2 + Gt.squeeze(1) - 30).unsqueeze(1))
    _check((y.abs() <= AMAX).all(), "MLA output outside A")
    if tm:
        print(f"[mla] layer {l} T={T} npool={npool} kk={kk} nh={nh_} kvr={kvr_}: " + ", ".join(tm("out")) + " s",
              flush=True)
    if wit is not None:
        wit.update(mla_mask=mask, mla_I=I)
    return y


# ------------------------------------------------------------------- layer
def layer_forward(M, Ly, X, wit=None, cache=None):
    """Layer Ly on the rows X of one sequence; cache: X is a chunk of it (mla, kda), else the whole sequence."""
    post, C, x = hc_pre(M, Ly.hc[0], X, wit)
    qp, Eh = rmsnorm_in(M, x)
    y = mla(M, Ly, qp, Eh, wit, cache) if Ly.mla else kda(M, Ly, qp, Eh, wit, cache)
    X = hc_post(post, C, X, y)
    post, C, x = hc_pre(M, Ly.hc[1], X)
    qp, Eh = rmsnorm_in(M, x)
    y = moe(M, Ly, qp, Eh, wit) if Ly.moe else mlp(M, Ly, qp, Eh)
    return hc_post(post, C, X, y)


def layer_forward_seqs(M, Ly, Xs, caches=None):
    """layer_forward of several sequences at once (evaluation): the row-wise parts (mHC, norms, MLP /
    MoE) on all their rows together, the mixer per sequence; the same values as one call per sequence.
    caches: one per sequence (layer_forward's cache): Xs are chunks of the sequences."""
    lens = [X.shape[0] for X in Xs]
    X = torch.cat(Xs)
    post, C, x = hc_pre(M, Ly.hc[0], X)
    qp, Eh = rmsnorm_in(M, x)
    ys, s = [], 0
    for k, n in enumerate(lens):
        c_ = None if caches is None else caches[k]
        ys.append(mla(M, Ly, qp[s:s + n], Eh[s:s + n], None, c_) if Ly.mla
                  else kda(M, Ly, qp[s:s + n], Eh[s:s + n], None, c_))
        s += n
    X = hc_post(post, C, X, torch.cat(ys))
    post, C, x = hc_pre(M, Ly.hc[1], X)
    qp, Eh = rmsnorm_in(M, x)
    y = moe(M, Ly, qp, Eh) if Ly.moe else mlp(M, Ly, qp, Eh)
    return list(hc_post(post, C, X, y).split(lens))


def layer_forward_b(M, Ly, X, S, caches=None):
    """layer_forward of B sequences of S rows each (b-major): the mixer per sequence (S = rows: one call).
    caches: one per sequence: X holds the next S-row chunk of each (layer_forward's cache)."""
    if S >= X.shape[0]:
        return layer_forward(M, Ly, X, cache=None if caches is None else caches[0])
    return torch.cat(layer_forward_seqs(M, Ly, list(X.split(S)), caches))


def forward(M, tokens, layers=None):
    X = embed(M, tokens)
    for Ly in (M.layers if layers is None else layers):
        X = layer_forward(M, layer_to(Ly, X.device.type) if on_host(Ly) and X.is_cuda else Ly, X)
    return head(M, X)
