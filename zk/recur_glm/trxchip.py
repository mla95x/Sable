"""The transcript chip of the recursive verifier (layer 1): proves that the challenges of a main proof
are the outputs of the sequential-mode BLAKE3 transcript (zk/cuda/b3s.h) over its message stream.

Domains, joined by LogUp memory sets (tuples written with numerator -mult, read with +1):
  G rows      one per G call of every compression (b3dom.exprs), state words (MEMC, c, local, bytes)
  IN rows     32 per compression: chaining value (read from the previous absorbing compression's
              output words, or the IV), constants (IV, counter, block length, flags), block words
              (read byte by byte from the stream; padding bytes are zero)
  OUT rows    16 per compression: output word i = final[i] ^ final[i+8] (i < 8), final[i] ^ cv[i-8]
  stream      (STREAM, pos, byte), written by: constants (public), message elements (4 bytes of a
              canonical field value), raw byte messages, relays of re-absorbed output words
  draws       one row per output word a challenge draw reads: 31-bit value, accept flag (value < p),
              a running count of accepted words chained through (CNT, draw, i, count), and the first
              k accepted values written as (CHAL, draw, m, value)
  table       ranges 7 and 8, the XOR tables of b3dom
Every id and multiplicity is a constant of the layout (trx.Layout); byte values are the witness.
Query-position draws and proof-of-work digests are not covered here."""
import numpy as np
import torch
from ..field import P
from .. import domain as dm
from ..sumcheck import FULL, ROW, COL
from . import b3dom as B
from . import b3ref as R
from .trx import _words

MEMC_TAG, OUTW_TAG, STREAM_TAG, CNT_TAG, CHAL_TAG = 70, 71, 72, 73, 74
MVAL_TAG = 83                         # (msg, k, value) of message elements, read by the algebra chip
RANGES = (7, 8)
OUT_FLAGS = R.CHUNK_END | R.ROOT


HOST = [False]          # True: column data stays in host memory (the layer prover streams it, layer.py)
STORE = [None]          # with HOST: a directory; column data is written there and memory-mapped
_NSTORE = [0]


def _narrow(a):
    """a (integers, values in [0, p)) in the narrowest type that holds its values: host columns are
    mostly bytes and bits, so this keeps them in host memory (layer._gpu widens on upload)."""
    m = int(a.max()) if a.size else 0
    return a.astype(np.uint8) if m < 1 << 8 else a.astype(np.uint16) if m < 1 << 16 else a.astype(np.int32)


class Reduced(np.ndarray):
    """A column already reduced below p and narrowed (algchip's GPU witness): _dev keeps it as is."""

    def __reduce_ex__(self, protocol):       # pickled as the plain array (out of band with protocol 5)
        return (_reduced, (self.view(np.ndarray),))


def _reduced(a):
    return a.view(Reduced)


_GPU_NARROW = 1 << 20


def _narrow_gpu(a):
    """_dev's host result for a large int64 / int32 array a, (a mod p) in _narrow's type, with the range check,
    reduction and narrowing done on the GPU (one upload and one download of the narrow result)."""
    t = torch.from_numpy(np.ascontiguousarray(a)).cuda()
    mn, mx = (int(x) for x in torch.aminmax(t))
    if mn < 0 or mx >= P:
        t = torch.remainder(t.to(torch.int64), P)
        mx = int(t.max())
    from ..d2h import to_numpy                # through a pinned buffer (a plain .cpu() is pageable)
    if mx < 1 << 8:
        return to_numpy(t.to(torch.uint8))
    if mx < 1 << 16:
        return to_numpy(t.to(torch.int32).to(torch.int16)).view(np.uint16)
    return to_numpy(t.to(torch.int32))


CAPTURE = [False]                           # l1prep.capture: _dev passes arrays through


def _dev(a):
    from .lazycol import LazyCol
    if isinstance(a, LazyCol) or CAPTURE[0]:  # generated on the GPU when the prover reads it (ZK_L1GPU); the
        return a                            # per-shape capture (l1prep) sees the builders' own arrays
    if HOST[0] and isinstance(a, Reduced):    # already reduced and narrowed (algchip's GPU witness)
        a = a.view(np.ndarray)
        if STORE[0] is None:
            return a
    a = np.asarray(a)
    if HOST[0] and a.dtype in (np.int64, np.int32) and a.size >= _GPU_NARROW and torch.cuda.is_available():
        a = _narrow_gpu(a)                  # the same narrow host array, its passes on the device
    elif HOST[0] and a.dtype in (np.uint8, np.uint16):
        pass                                # already narrow (b3gpu.to_host): values below p
    elif HOST[0] and a.dtype.kind in "iub" and (a.size == 0 or (int(a.min()) >= 0 and int(a.max()) < P)):
        a = _narrow(a)                      # already reduced: no modular pass
    else:
        a = (np.asarray(a, dtype=np.int64) % P).astype(np.int32)
        if HOST[0]:
            a = _narrow(a)
    if HOST[0] and STORE[0] is not None:
        import os
        _NSTORE[0] += 1
        path = os.path.join(STORE[0], f"c{_NSTORE[0]}.npy")
        np.save(path, a)
        return np.load(path, mmap_mode="r")
    return a if HOST[0] else torch.from_numpy(a).cuda()


def _nb(n):
    return max(1, (max(n, 1) - 1).bit_length())


def _inv(v):
    """Elementwise inverse mod p (0 for 0), vectorized: v^(p-2) by square and multiply."""
    b = np.asarray(v, dtype=np.int64) % P
    r = np.ones_like(b)
    e = P - 2
    while e:
        if e & 1:
            r = r * b % P
        b = b * b % P
        e >>= 1
    return r


def _bytes(w):
    w = np.asarray(w, dtype=np.int64)
    return [(w >> (8 * j)) & 255 for j in range(4)]


# ------------------------------------------------------------------ plan (layout -> compressions)
def out_comps(lay):
    """Per output digest d: the indices of its output compressions in Plan's order."""
    c = max((T for T, _, _ in lay.outs), default=0)
    out = []
    for _, _, nb in lay.outs:
        out.append(list(range(c, c + (nb + 63) // 64)))
        c += (nb + 63) // 64
    return out


class Plan:
    """Compressions of a transcript layout and the multiplicity of every memory tuple.
    comps: arrays over compressions: kind (0 absorb, 1 output), cv source (-1: IV, else the absorbing
    compression whose words 0..7 are the chaining value), block start in the stream, valid length,
    counter, block length, flags."""

    def __init__(self, lay, extra_out=(), extra_stream=()):
        """extra_out: (digest, word) and extra_stream: positions read by other chips (Merkle)."""
        self.lay = lay
        n_abs = max((T for T, _, _ in lay.outs), default=0)     # blocks compressed before the last output
        kind, cvs, st, ln, ctr, blen, flg = [], [], [], [], [], [], []
        for t in range(n_abs):
            kind.append(0); cvs.append(t - 1); st.append(64 * t); ln.append(64); ctr.append(t)
            blen.append(64); flg.append(0)
        self.dig = []                      # digest d -> list of compression indices (output blocks)
        for T, (a, b), nb in lay.outs:
            cs = []
            for j in range((nb + 63) // 64):
                cs.append(len(kind))
                kind.append(1); cvs.append(T - 1); st.append(a); ln.append(b - a); ctr.append(j)
                blen.append(b - a); flg.append(OUT_FLAGS)
            self.dig.append(cs)
        assert self.dig == out_comps(lay)
        self.kind, self.cvs = np.array(kind), np.array(cvs)
        self.st, self.ln, self.ctr = np.array(st), np.array(ln), np.array(ctr)
        self.blen, self.flg = np.array(blen), np.array(flg)
        self.N = len(kind)
        # draws: per draw, the output words read (compression, word index), in order
        self.dwords = []
        for ds, k, _ in lay.draws:
            words = []
            for d in ds:
                nb = lay.outs[d][2]
                for w in range(nb // 4):
                    words.append((self.dig[d][w // 16], w % 16))
            self.dwords.append((k, words))
        # stream byte origins split by writer
        self.const_pos, self.const_val = [], []
        self.pub_pos, self.pub_idx = [], []      # statement bytes (the transcript label)
        self.msg_bytes = {}                 # message index -> list of (byte j, pos)
        self.relay = {}                     # (compression, word) -> list of (byte j, pos)
        for pos, o in enumerate(lay.stream):
            if o[0] == "c":
                self.const_pos.append(pos); self.const_val.append(o[1])
            elif o[0] == "p":
                self.pub_pos.append(pos); self.pub_idx.append(o[1])
            elif o[0] == "m":
                self.msg_bytes.setdefault(o[1], []).append((o[2], pos))
            else:
                d, j = o[1], o[2]
                c = self.dig[d][j // 64]
                self.relay.setdefault((c, (j % 64) // 4), []).append((j % 4, pos))
        # multiplicities: stream positions (block reads), output words (chaining, relays, draws)
        L = len(lay.stream)
        self.smult = np.zeros(L, dtype=np.int64)
        for c in range(self.N):
            self.smult[self.st[c]:self.st[c] + self.ln[c]] += 1
        self.omult = np.zeros((self.N, 16), dtype=np.int64)
        for c in range(self.N):
            if self.cvs[c] >= 0:
                self.omult[self.cvs[c], :8] += 1
        for (c, w) in self.relay:
            self.omult[c, w] += 1
        for k, words in self.dwords:
            for c, w in words:
                self.omult[c, w] += 1
        for d, w in extra_out:
            self.omult[self.dig[d][w // 16], w % 16] += 1
        np.add.at(self.smult, np.asarray(extra_stream, dtype=np.int64), 1)


# ------------------------------------------------------------------ witness (compressions)
def compress_all(plan, vals, cin, ocv, with_trace=True):
    """The G trace of every compression at once.  vals: stream byte values (relays filled); cin, ocv:
    the chaining values of the absorbing blocks and of the outputs (trx.replay_fast).
    Returns (cv (N, 8), block (N, 16), trace, final (N, 16), out (N, 16))."""
    N = plan.N
    j = np.arange(64)
    pos = plan.st[:, None] + j[None, :]
    ok = j[None, :] < plan.ln[:, None]
    by = np.where(ok, np.asarray(vals, dtype=np.int64)[np.minimum(pos, len(vals) - 1)], 0).reshape(N, 16, 4)
    blocks = by[:, :, 0] | (by[:, :, 1] << 8) | (by[:, :, 2] << 16) | (by[:, :, 3] << 24)
    cv = np.zeros((N, 8), dtype=np.int64)
    na = int((plan.kind == 0).sum())
    cv[:na] = cin[:na]
    for d, cs in enumerate(plan.dig):
        cv[cs] = ocv[d]
    trace = [] if with_trace else None
    out = R.compress(cv, blocks, plan.ctr, plan.blen, plan.flg, trace)
    # final state words: out[i] = v[i] ^ v[i+8] (i < 8), out[i+8] = v[i+8] ^ cv[i]
    v8 = out[:, 8:] ^ cv
    final = np.concatenate([out[:, :8] ^ v8, v8], axis=1)
    return cv, blocks, trace, final, out


# ------------------------------------------------------------------ domains
def _pub(d, on):
    return lambda nm, a, kind=FULL, c=0: d.col(nm, _dev(a) if on else None, kind, c,
                                                 shared=kind == COL, role="public")


def g_domain(N, data=None, name="trxg", mem=MEMC_TAG, c0=0):
    """G rows of N compressions (64 per compression, 56 active); c0: the first compression's id (a
    chunk of a larger set)."""
    LG = B.LOG_GPC
    n = LG + _nb(N)
    Np = 1 << _nb(N)
    d = dm.Domain(name, n, 1)
    on = data is not None
    V = {c: d.col(c, _dev(data[c]) if on else None) for c in B.COLS}
    cons, lks = B.exprs(V, inputs_checked=False)
    for cp in cons:
        d.zero(cp)
    for tag, vals in lks:
        d.lookup(tag, *vals)
    sel, rd, wr = B.g_ids()
    act = (np.arange(Np) < N).astype(np.int64)
    pub = _pub(d, on)
    cid = pub("cid", c0 + np.arange(Np), ROW, LG)
    ca = pub("cact", act, ROW, LG)
    sl = pub("sel", sel, COL, LG)
    rid = [pub(f"rid{w}", rd[w], COL, LG) for w in range(6)]
    wid = [pub(f"wid{w}", wr[w], COL, LG) for w in range(4)]
    # the last half round's writes of slots 8..15 are read twice (OUT rows i and i + 8)
    wm = np.where((wr % 16 == B.VFIN) & (wr // 16 >= 8), 2, 1) * sel
    wmu = [pub(f"wm{w}", wm[w], COL, LG) for w in range(4)]
    for w, nm in enumerate(B.WORDS):
        d.lookup(mem, cid, rid[w], *[V[f"{nm}{j}"] for j in range(4)], num=sl * ca, dynamic=True)
    for w, bs in enumerate(B.outputs(V)):
        d.lookup(mem, cid, wid[w], *bs, num=-wmu[w] * ca)
    return d


def g_witness(trace, N):
    W = B.witness(trace, max(2, (N * 56 - 1).bit_length()))
    Np = 1 << _nb(N)
    out = {}
    for c in B.COLS:
        a = np.zeros((Np, 64), dtype=np.int64)
        a[:N, :56] = W[c][:N * 56].reshape(N, 56)
        out[c] = a.reshape(-1)
    return out


def in_layout(plan):
    """Per IN row (c, k): public columns and expected bytes."""
    N, Np = plan.N, 1 << _nb(plan.N)
    k = np.arange(32)
    kind = np.zeros((Np, 32), dtype=np.int64)        # 0 cv-chain, 1 cv-IV / constant, 2 block word
    src = np.zeros((Np, 32), dtype=np.int64)         # chain: source compression
    pb = np.zeros((Np, 32, 4), dtype=np.int64)       # constant bytes
    pos = np.zeros((Np, 32, 4), dtype=np.int64)      # block: stream positions
    val = np.zeros((Np, 32, 4), dtype=np.int64)      # block: byte valid
    wmul = np.zeros((Np, 32), dtype=np.int64)
    ch = plan.cvs >= 0
    wmul[:N, :8] = 2                                 # read by G and by OUT row k + 8
    kind[:N, :8] = np.where(ch, 0, 1)[:, None]
    src[:N, :8] = np.where(ch, plan.cvs, 0)[:, None]
    pb[:N, :8] = np.where(ch[:, None, None], 0, np.stack(_bytes(R.IV), axis=1)[None])
    kind[:N, 8:16], wmul[:N, 8:16] = 1, 1
    w8 = np.zeros((N, 8), dtype=np.int64)
    w8[:, :4] = R.IV[:4]
    w8[:, 4], w8[:, 5], w8[:, 6], w8[:, 7] = plan.ctr & R.M32, plan.ctr >> 32, plan.blen, plan.flg
    pb[:N, 8:16] = np.stack(_bytes(w8), axis=2)
    kind[:N, 16:], wmul[:N, 16:] = 2, 7
    off = np.arange(64).reshape(16, 4)
    pos[:N, 16:] = plan.st[:, None, None] + off[None]
    val[:N, 16:] = off[None] < plan.ln[:, None, None]
    return kind, src, pb, pos, val, wmul


def in_domain(plan, data=None, name="trxin", c0=0):
    N, Np = plan.N, 1 << _nb(plan.N)
    LI = 5
    d = dm.Domain(name, LI + _nb(N), 1)
    on = data is not None
    pub = _pub(d, on)
    kind, src, pb, pos, val, wmul = in_layout(plan) if on else (None,) * 6
    act = (np.arange(Np) < N).astype(np.int64)
    ca = pub("cact", act, ROW, LI)
    cid = pub("cid", c0 + np.arange(Np), ROW, LI)
    kk = pub("k", np.arange(32), COL, LI)
    isch = pub("ischain", (kind == 0).reshape(-1) if on else None)
    isfix = pub("isfix", (kind == 1).reshape(-1) if on else None)
    isblk = pub("isblk", (kind == 2).reshape(-1) if on else None)
    srcc = pub("src", src.reshape(-1) if on else None)
    pbc = [pub(f"pb{j}", pb[:, :, j].reshape(-1) if on else None) for j in range(4)]
    posc = [pub(f"pos{j}", pos[:, :, j].reshape(-1) if on else None) for j in range(4)]
    valc = [pub(f"val{j}", val[:, :, j].reshape(-1) if on else None) for j in range(4)]
    wm = pub("wmul", wmul.reshape(-1) if on else None)
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    for j in range(4):
        d.zero(isfix * (bs[j] - pbc[j]))                 # constants and the IV
        d.zero(isblk * (1 - valc[j]) * bs[j])            # zero padding
        d.lookup(STREAM_TAG, posc[j], bs[j], num=isblk * valc[j] * ca, dynamic=True)
    d.lookup(OUTW_TAG, srcc, kk, *bs, num=isch * ca, dynamic=True)
    # local id: slot k version 0, or message word k - 16
    local = isblk * (256 + kk - 16) + (1 - isblk) * 16 * kk
    d.lookup(MEMC_TAG, cid, local, *bs, num=-wm * ca)
    return d


def in_witness(plan, cv, blocks):
    N, Np = plan.N, 1 << _nb(plan.N)
    words = np.zeros((Np, 32), dtype=np.int64)
    words[:N] = B.in_words(cv, blocks, plan.ctr, plan.blen, plan.flg)
    return {f"b{j}": b for j, b in enumerate(_bytes(words.reshape(-1)))}


def out_domain(plan, data=None, name="trxout", mem=MEMC_TAG, out=OUTW_TAG, c0=0):
    N, Np = plan.N, 1 << _nb(plan.N)
    LO = 4
    d = dm.Domain(name, LO + _nb(N), 1)
    on = data is not None
    pub = _pub(d, on)
    act = (np.arange(Np) < N).astype(np.int64)
    ca = pub("cact", act, ROW, LO)
    cid = pub("cid", c0 + np.arange(Np), ROW, LO)
    i = np.arange(16)
    ii = pub("i", i, COL, LO)
    # u: slot i at the final version; v: slot i + 8 at the final version (i < 8), slot i - 8 at version 0
    uid = pub("uid", 16 * i + B.VFIN, COL, LO)
    vid = pub("vid", np.where(i < 8, 16 * (i + 8) + B.VFIN, 16 * (i - 8)), COL, LO)
    omult = np.zeros((Np, 16), dtype=np.int64)
    if on:
        omult[:N] = plan.omult
    om = pub("omult", omult.reshape(-1))
    V = {f"{nm}{j}": d.col(f"{nm}{j}", _dev(data[f"{nm}{j}"]) if on else None) for nm in "uvo" for j in range(4)}
    d.lookup(mem, cid, uid, *[V[f"u{j}"] for j in range(4)], num=ca, dynamic=True)
    d.lookup(mem, cid, vid, *[V[f"v{j}"] for j in range(4)], num=ca, dynamic=True)
    for j in range(4):
        d.lookup(B.XOR_TAG, V[f"u{j}"], V[f"v{j}"], V[f"o{j}"])
    d.lookup(out, cid, ii, *[V[f"o{j}"] for j in range(4)], num=-om * ca)
    return d


def out_witness(plan, cv, final):
    """final: (N, 16) final state words (v of b3ref)."""
    N, Np = plan.N, 1 << _nb(plan.N)
    u = np.zeros((Np, 16), dtype=np.int64)
    v = np.zeros((Np, 16), dtype=np.int64)
    u[:N, :8], v[:N, :8] = final[:, :8], final[:, 8:]
    u[:N, 8:], v[:N, 8:] = final[:, 8:], cv
    W = {}
    for nm, a in (("u", u), ("v", v), ("o", u ^ v)):
        for j, b in enumerate(_bytes(a.reshape(-1))):
            W[f"{nm}{j}"] = b
    return W


def const_domain(plan, on=True, name="trxconst"):
    """Constant stream bytes, written with their read multiplicities (public)."""
    n = max(1, len(plan.const_pos))
    lg = _nb(n)
    d = dm.Domain(name, max(2, lg), 1)
    size = 1 << max(2, lg)
    pos = np.zeros(size, dtype=np.int64)
    val = np.zeros(size, dtype=np.int64)
    mul = np.zeros(size, dtype=np.int64)
    if on:
        cp = np.array(plan.const_pos, dtype=np.int64)
        pos[:len(cp)], val[:len(cp)] = cp, plan.const_val
        mul[:len(cp)] = plan.smult[cp]
    pub = _pub(d, on)
    d.lookup(STREAM_TAG, pub("pos", pos), pub("val", val), num=-pub("mul", mul))
    return d


def pub_domain(plan, label=None, on=True, name="trxpub"):
    """The statement's bytes in the stream (the transcript label), written with their read
    multiplicities; every column is statement data (layer.STATEMENT_DOMAINS)."""
    label = plan.lay.label if label is None else label
    size = 1 << max(2, _nb(max(1, len(plan.pub_pos))))
    d = dm.Domain(name, _nb(size), 1)
    pos = np.zeros(size, dtype=np.int64)
    val = np.zeros(size, dtype=np.int64)
    mul = np.zeros(size, dtype=np.int64)
    if on and plan.pub_pos:
        pp = np.array(plan.pub_pos, dtype=np.int64)
        pos[:len(pp)], mul[:len(pp)] = pp, plan.smult[pp]
        val[:len(pp)] = np.frombuffer(label, dtype=np.uint8)[np.array(plan.pub_idx)]
    pub = _pub(d, on)
    d.lookup(STREAM_TAG, pub("pos", pos), pub("val", val), num=-pub("mul", mul))
    return d


def msg_layout(plan, msgs):
    """Message bytes in the stream: field messages as elements (4 bytes each), byte messages as
    single bytes.  Returns (element rows: [(pos[4], mult[4])], byte rows: [(pos, mult)]); cached on the
    plan (it depends on the circuit only)."""
    if getattr(plan, "_ml", None) is None:
        plan._ml = _msg_layout(plan, msgs)
    return plan._ml


def _msg_layout(plan, msgs):
    el, raw = [], []
    for i, lst in sorted(plan.msg_bytes.items()):
        m = msgs[i]
        bypos = dict(lst)
        if isinstance(m, (bytes, bytearray)):
            for j in sorted(bypos):
                raw.append((i, j, bypos[j], plan.smult[bypos[j]]))
        else:
            for e in range(np.asarray(m).size):
                ps = [bypos[4 * e + j] for j in range(4)]
                el.append((i, e, ps, [plan.smult[p] for p in ps]))
    return el, raw


def elem_domain(el, data=None, name="trxelem", mval=None):
    """Field message elements: value v = sum b_j 256^j with bytes < 256 and v < p (canonical: the top
    byte is below 127, or it is 127 and the other bytes are 0); each byte written to the stream."""
    size = 1 << max(2, _nb(len(el)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    pos = np.zeros((size, 4), dtype=np.int64)
    mul = np.zeros((size, 4), dtype=np.int64)
    if on:
        for r, (_, _, ps, ms) in enumerate(el):
            pos[r], mul[r] = ps, ms
    bs = canon_cols(d, data)
    for j in range(4):
        d.lookup(STREAM_TAG, pub(f"pos{j}", pos[:, j]), bs[j], num=-pub(f"mul{j}", mul[:, j]))
    if mval is not None:
        mv = np.zeros((size, 3), dtype=np.int64)
        if on:
            if hasattr(mval, "get_many") and len(el):
                ea = np.array([(i, e) for i, e, _, _ in el], dtype=np.int64).reshape(-1, 2)
                mv[:len(el), 0], mv[:len(el), 1] = ea[:, 0], ea[:, 1]
                mv[:len(el), 2] = mval.get_many(ea[:, 0], ea[:, 1])
            else:
                mv[:len(el)] = [(i, e, mval.get((i, e), 0)) for i, e, _, _ in el]
        d.lookup(MVAL_TAG, pub("msg", mv[:, 0]), pub("k", mv[:, 1]), value(bs), num=-pub("mv", mv[:, 2]))
    return d


def value(bs):
    """The field value of 4 little-endian byte columns."""
    return bs[0] + 256 * bs[1] + 65536 * bs[2] + (1 << 24) * bs[3]


def canon_cols(d, data):
    """Bytes b0..b3 of a canonical field value (below p) with their checks; returns the byte columns."""
    on = data is not None
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    e = d.col("e", _dev(data["e"]) if on else None)         # [b3 == 127]
    iv = d.col("iv", _dev(data["iv"]) if on else None)      # 1 / (b3 - 127) when b3 != 127
    for j in range(4):
        d.lookup(8, bs[j])
    d.lookup(7, bs[3] - 127 * e)                            # b3 < 128, and b3 = 127 only with e
    d.zero(e * (1 - e))
    d.zero(e * (bs[3] - 127))
    d.zero((1 - e) * ((bs[3] - 127) * iv - 1))
    d.zero(e * (bs[0] + bs[1] + bs[2]))                      # v = 127 * 2^24 = p - 1 at most
    return bs


def canon_lookups(W):
    return [(8, [W[f"b{j}"]]) for j in range(4)] + [(7, [W["b3"] - 127 * W["e"]])]


def elem_witness(el, msgs):
    size = 1 << max(2, _nb(len(el)))
    v = np.zeros(size, dtype=np.int64)
    for r, (i, e, _, _) in enumerate(el):
        v[r] = int(np.asarray(msgs[i]).reshape(-1)[e]) % P
    return canon_witness(v)


_INV127 = np.array([0 if x == 127 else pow((x - 127) % P, P - 2, P) for x in range(256)], dtype=np.int64)


def canon_witness(v):
    bs = _bytes(v)
    e = (bs[3] == 127).astype(np.int64)
    iv = _INV127[bs[3]]
    W = {f"b{j}": b for j, b in enumerate(bs)}
    W["e"], W["iv"] = e, iv
    return W


def raw_domain(raw, data=None, name="trxraw"):
    size = 1 << max(2, _nb(len(raw)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    pos = np.zeros(size, dtype=np.int64)
    mul = np.zeros(size, dtype=np.int64)
    if on:
        for r, (_, _, p_, m_) in enumerate(raw):
            pos[r], mul[r] = p_, m_
    b = d.col("b", _dev(data["b"]) if on else None)
    d.lookup(8, b)
    d.lookup(STREAM_TAG, pub("pos", pos), b, num=-pub("mul", mul))
    return d


def raw_witness(raw, msgs):
    size = 1 << max(2, _nb(len(raw)))
    b = np.zeros(size, dtype=np.int64)
    for r, (i, j, _, _) in enumerate(raw):
        b[r] = bytes(msgs[i])[j]
    return {"b": b}


def relay_domain(plan, data=None, name="trxrelay"):
    """Re-absorbed output words: read (OUTW, c, w) and write its bytes to the stream."""
    items = sorted(plan.relay.items())
    size = 1 << max(2, _nb(len(items)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    cid = np.zeros(size, dtype=np.int64)
    wi = np.zeros(size, dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    pos = np.zeros((size, 4), dtype=np.int64)
    mul = np.zeros((size, 4), dtype=np.int64)
    if on:
        for r, ((c, w), lst) in enumerate(items):
            cid[r], wi[r], act[r] = c, w, 1
            for j, p_ in lst:
                pos[r, j], mul[r, j] = p_, plan.smult[p_]
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    d.lookup(OUTW_TAG, pub("cid", cid), pub("w", wi), *bs, num=pub("act", act), dynamic=True)
    for j in range(4):
        d.lookup(STREAM_TAG, pub(f"pos{j}", pos[:, j]), bs[j], num=-pub(f"mul{j}", mul[:, j]))
    return d


def relay_witness(plan, outw):
    items = sorted(plan.relay.items())
    size = 1 << max(2, _nb(len(items)))
    w = np.zeros(size, dtype=np.int64)
    for r, ((c, wi), _) in enumerate(items):
        w[r] = outw[c, wi]
    return {f"b{j}": b for j, b in enumerate(_bytes(w))}


def draw_rows(plan):
    """One row per (draw, word read): (draw, index, k, compression, word), an (n, 5) array; cached on
    the plan (it depends on the circuit only)."""
    if getattr(plan, "_dr", None) is None:
        rows = [(di, i, k, c, w) for di, (k, words) in enumerate(plan.dwords) for i, (c, w) in enumerate(words)]
        plan._dr = np.array(rows, dtype=np.int64).reshape(-1, 5)
    return plan._dr


def draw_domain(plan, data=None, name="trxdraw"):
    """Per word of a draw: bytes b0..b3 (read from the output word), t = top bit of b3, x = low 7 bits;
    value = b0 + 2^8 b1 + 2^16 b2 + 2^24 x; accept a = 1 - e z with e = [x == 127], z = [low 24 bits
    != 0] (value >= p exactly when both); running count r (CNT chain); s = written (one of the first k
    accepted words): s a = s; writes (CHAL, draw, r, value).  The consumers read (CHAL, draw, m) for
    m < k, and the only accepted row with count m is the m-th accepted word, so s is forced there; a
    write with r >= k has no reader and unbalances the sets."""
    rows = draw_rows(plan)
    size = 1 << max(2, _nb(len(rows)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 5), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        A[:len(rows)] = rows
        act[:len(rows)] = 1
    dr, ix, cc, ww = (pub(nm, A[:, i]) for i, nm in ((0, "draw"), (1, "ix"), (3, "c"), (4, "w")))
    ac = pub("act", act)
    col = lambda nm: d.col(nm, _dev(data[nm]) if on else None)
    bs = [col(f"b{j}") for j in range(4)]
    t, x, e, z, ive, ivz, r, s = (col(nm) for nm in ("t", "x", "e", "z", "ive", "ivz", "r", "s"))
    d.lookup(OUTW_TAG, cc, ww, *bs, num=ac, dynamic=True)
    d.zero(t * (1 - t))
    d.zero(bs[3] - 128 * t - x)
    d.lookup(7, x)
    low = bs[0] + 256 * bs[1] + 65536 * bs[2]
    d.zero(e * (1 - e))
    d.zero(e * (x - 127))
    d.zero((1 - e) * ((x - 127) * ive - 1))
    d.zero(z * (1 - z))
    d.zero((1 - z) * low)
    d.zero(z * (low * ivz - 1))
    a = 1 - e * z
    d.zero(s * (1 - s))
    d.zero(s * (1 - a))
    value = low + (1 << 24) * x
    d.lookup(CNT_TAG, dr, ix, r, num=ac, dynamic=True)
    d.lookup(CNT_TAG, dr, ix + 1, r + a, num=-ac)
    d.lookup(CHAL_TAG, dr, r, value, num=-s)
    return d


def draw_witness(plan, outw):
    rows = draw_rows(plan)
    size = 1 << max(2, _nb(len(rows)))
    n = len(rows)
    w = np.zeros(size, dtype=np.int64)
    w[:n] = np.asarray(outw)[rows[:, 3], rows[:, 4]]
    bs = _bytes(w)
    t, x = bs[3] >> 7, bs[3] & 127
    low = bs[0] + 256 * bs[1] + 65536 * bs[2]
    e = (x == 127).astype(np.int64)
    z = (low != 0).astype(np.int64)
    a = 1 - e * z
    # r: accepted words before this one in its draw (rows are grouped by draw); s: accepted and among
    # the draw's first k
    r = np.zeros(size, dtype=np.int64)
    s = np.zeros(size, dtype=np.int64)
    if n:
        di, k, an = rows[:, 0], rows[:, 2], a[:n]
        ex = np.cumsum(an) - an
        first = np.flatnonzero(np.r_[True, di[1:] != di[:-1]])
        r[:n] = ex - np.repeat(ex[first], np.diff(np.r_[first, n]))
        s[:n] = (an == 1) & (r[:n] < k)
    W = {f"b{j}": b for j, b in enumerate(bs)}
    W.update(t=t, x=x, e=e, z=z, ive=_inv(x - 127), ivz=_inv(low), r=r, s=s)
    return W


def ends_domain(plan, data=None, name="trxends"):
    """Per draw: write the count chain's start (CNT, draw, 0, 0) and read its end (CNT, draw, W, r)."""
    nd = len(plan.dwords)
    size = 1 << max(2, _nb(nd))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    dr = np.arange(size)
    W = np.zeros(size, dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        for i, (_, words) in enumerate(plan.dwords):
            W[i], act[i] = len(words), 1
    drc, ac = pub("draw", dr), pub("act", act)
    rend = d.col("rend", _dev(data["rend"]) if on else None)
    d.lookup(CNT_TAG, drc, 0 * drc, 0 * drc, num=-ac)
    d.lookup(CNT_TAG, drc, pub("W", W), rend, num=ac, dynamic=True)
    return d


def ends_witness(plan, dw):
    nd = len(plan.dwords)
    size = 1 << max(2, _nb(nd))
    rows = draw_rows(plan)
    a = 1 - dw["e"][:len(rows)] * dw["z"][:len(rows)]
    rend = np.bincount(rows[:, 0], weights=a, minlength=size).astype(np.int64)
    return {"rend": rend}


def chal_domain(plan, chals, on=True, name="trxchal"):
    """Reads every challenge coordinate (CHAL, draw, m, value) with public values (stand-in for the
    verifier gadgets that consume them)."""
    rows = [(di, m, v) for di, vals in enumerate(chals) for m, v in enumerate(vals)]
    size = 1 << max(2, _nb(len(rows)))
    d = dm.Domain(name, _nb(size), 1)
    A = np.zeros((size, 3), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        A[:len(rows)] = rows
        act[:len(rows)] = 1
    pub = _pub(d, on)
    d.lookup(CHAL_TAG, pub("draw", A[:, 0]), pub("m", A[:, 1]), pub("v", A[:, 2]), num=pub("act", act),
             dynamic=True)
    return d


# ------------------------------------------------------------------ table
def table_rows():
    rows, off = [], {}
    for k in RANGES:
        off[k] = len(rows)
        rows += [(k, v, 0, 0, 0) for v in range(1 << k)]
    arr = [np.array(rows, dtype=np.int64).reshape(-1, 5)]
    u = np.repeat(np.arange(256), 256)
    v = np.tile(np.arange(256), 256)
    x = u ^ v
    n0 = len(rows)
    for tag, a, b in ((B.XOR_TAG, x, 0 * x), (B.XORN_TAG, x >> 4, x & 15), (B.XOR7_TAG, x >> 7, x & 127)):
        off[tag] = n0
        arr.append(np.stack([np.full(65536, tag), u, v, a, b], axis=1))
        n0 += 65536
    return np.concatenate(arr), off


def table_domain(nT, mult=None):
    arr, off = table_rows()
    full = np.zeros((1 << nT, 5), dtype=np.int64)
    full[:len(arr)] = arr
    full[len(arr):] = arr[0]
    d = dm.Domain("trxtable", nT, 1)
    on = mult is not None
    cols = [d.col(f"t{i}", _dev(full[:, i]) if on else None, role="public") for i in range(5)]
    m = d.col("m", _dev(mult) if on else None)
    d.lookup(cols[0], cols[1], cols[2], cols[3], cols[4], num=-m)
    return d


def table_mult(lks, nT):
    _, off = table_rows()
    m = np.zeros(1 << nT, dtype=np.int64)
    for tag, vals in lks:
        vals = [np.asarray(v, dtype=np.int64) % P for v in vals]
        if tag in (B.XOR_TAG, B.XORN_TAG, B.XOR7_TAG):
            idx = off[tag] + vals[0] * 256 + vals[1]
        else:
            idx = off[tag] + vals[0]
        m += np.bincount(idx, minlength=1 << nT)
    return m


# ------------------------------------------------------------------ the chip
NT = 18


def witness(plan, msgs, compressions=True):
    """Every domain's witness for the transcript of a proof with messages msgs: the stream bytes
    and all compressions are recomputed from the messages.  compressions=False: no G/IN/OUT witness
    (a chunked prover builds them per range from W["cv"], W["blocks"], W["final"]) and no table."""
    from .trx import byte_values, replay_fast
    lay = plan.lay
    vals = byte_values(lay, msgs, [bytes(nb) for _, _, nb in lay.outs])
    _, cin, ocv = replay_fast(lay, vals)
    cv, blocks, trace, final, outw = compress_all(plan, vals, cin, ocv, with_trace=compressions)
    el, raw = msg_layout(plan, msgs)
    W = dict(elem=elem_witness(el, msgs), raw=raw_witness(raw, msgs), relay=relay_witness(plan, outw),
             draw=draw_witness(plan, outw))
    W["ends"] = ends_witness(plan, W["draw"])
    if compressions:
        W.update(g=g_witness(trace, plan.N), inp=in_witness(plan, cv, blocks), out=out_witness(plan, cv, final))
        W["table"] = table_mult(table_lookups(W), NT)
    else:
        W.update(cv=cv, blocks=blocks, final=final, outw=outw)
    return W


def table_lookups(W):
    """Global-table lookups of the witness (numpy), matching the domains' static lookups."""
    lks = B.exprs(W["g"], inputs_checked=False)[1]
    o = W["out"]
    lks += [(B.XOR_TAG, [o[f"u{j}"], o[f"v{j}"], o[f"o{j}"]]) for j in range(4)]
    lks += canon_lookups(W["elem"])
    lks += [(8, [W["raw"]["b"]]), (7, [W["draw"]["x"]])]
    return lks


def domains(plan, msgs, chals, W=None, mval=None):
    """The chip's domains (W None: the verifier's, without witness columns).  chals: the expected
    challenges per draw (public; stand-in for the verifier gadgets that consume them), or None when
    the algebra chip reads them; mval: algebra reads of message elements {(msg, k): count}."""
    on = W is not None
    g = lambda k: W[k] if on else None
    el, raw = msg_layout(plan, msgs)
    return [g_domain(plan.N, g("g")), in_domain(plan, g("inp")), out_domain(plan, g("out")),
            const_domain(plan), pub_domain(plan, on=on), elem_domain(el, g("elem"), mval=mval), raw_domain(raw, g("raw")),
            relay_domain(plan, g("relay")), draw_domain(plan, g("draw")), ends_domain(plan, g("ends"))] + \
        ([chal_domain(plan, chals)] if chals is not None else []) + [table_domain(NT, g("table"))]


def host_check(doms):
    """Host check of prover domains built with numpy columns (trxchip._dev patched to numpy, see
    python -m scripts.trxcheck_glm): (failing constraints [(domain, index)], unbalanced memory/table tuples)."""
    fails, acc = [], {}
    for dmn in doms:
        size = 1 << dmn.n
        vals = {}
        for i, c in enumerate(dmn.cols):
            a = np.asarray(c.data, dtype=np.int64) % P
            if c.kind == ROW:
                a = np.repeat(a, 1 << c.c)
            elif c.kind == COL:
                a = np.tile(a, size >> c.c)
            vals[i] = a
        ev = lambda p_: np.broadcast_to(np.asarray(p_.eval(vals), dtype=np.int64) % P, (size,))
        for k, cp in enumerate(dmn.constraints):
            if np.any(ev(cp)):
                fails.append((dmn.name, k))
        for tag, vs, num in dmn.lookups:
            key = np.stack([ev(tag)] + [ev(v) for v in vs] + [np.zeros(size, dtype=np.int64)] * (7 - len(vs)), 1)
            nm = ev(num) if num is not None else np.ones(size, dtype=np.int64)
            u, inv = np.unique(key, axis=0, return_inverse=True)
            s = np.zeros(len(u), dtype=np.int64)
            np.add.at(s, inv.reshape(-1), nm)
            for row, c in zip(map(tuple, u.tolist()), s.tolist()):
                acc[row] = (acc.get(row, 0) + c) % P
    return fails, {k: v for k, v in acc.items() if v}
