"""The Poseidon2 hash chip of the recursive verifier (layer 1) for a main proof built with
ZK_HASH=poseidon2: proves that the challenges, the query positions and the proof-of-work checks are
those of the Poseidon2 transcript over the proof's messages, and that every Merkle query check holds,
from the permutation list of p2rec.py.  It writes the same (CHAL, draw, m, value) and (MVAL, msg, k,
value) tuples as trxchip, so the algebra chip (algchip.py) joins it unchanged.

Every value a permutation reads lives in one LogUp memory (P2VAL, id, value): written once by its
producer with the number of reads as multiplicity, read by each consumer.  Compact ids: output j of
permutation t is 16 t + j; the other values follow (constants, statement elements, message elements,
message words).  Domains:
  perm0..  one row per permutation in each segment (p2dom), joined by (MID, t, 16 k + j, value);
           segment 0 reads the 16 inputs (a path node reads its order bit (QBIT, qi, b, bit), and slot
           j reads ins[j] with numerator 1 - bit and alt[j] with numerator bit), the last segment
           writes the 16 outputs
  const    public constants; pub: the transcript's first message (protocol prefix and statement),
           statement data; elem: message elements (any field value), also written as MVAL for the
           algebra chip; words: 32-bit words of byte messages (caps, siblings, nonces) as elements,
           cap words also written as (CAPW, msg, j, value) with a committed multiplicity
  chal     one row per challenge coordinate: (CHAL, draw, m, value) from the squeezed element
  dec      query positions and proof-of-work checks: each squeezed element e = sum_b bit_b 2^b +
           2^24 h with h in [0, 126] (so the 24 low bits are e's own), the bits of a query written as
           (QBIT, qi, b, bit) and its shifts as (QSH, qi, s, q >> s); a proof of work's required bits
           are zero
  root     per root check and query: the digest equals cap entry q >> shift, read as (CAPW, msg, 8 e + j)
  limbs    16-bit limbs of byte messages that are not field words (two range-checked bytes each)
  table    7- and 8-bit ranges"""
import os
import numpy as np
from ..field import P
from .. import domain as dm
from .. import poseidon2 as P2
from ..sumcheck import FULL, ROW, COL
from . import p2dom as PD
from . import p2rec as R
from .trxchip import _dev, _nb, _pub, CHAL_TAG, MVAL_TAG

from .mrkchip import QBIT_TAG               # shared with the algebra chip's query-bit reads

VAL_TAG, QSH_TAG, CAPW_TAG, MID_TAG = 90, 92, 93, 94
RANGE, RANGE8 = 7, 8
CH = R.CH


def _size(n):
    return 1 << max(2, _nb(n))


class Plan:
    """The circuit structure of a recorded Poseidon2 main-proof verification (rt: p2rec.P2RecTranscript)."""

    def __init__(self, rt, mval=None, qbit=None, coverage_check=True):
        """mval {(msg, k): count}, qbit {(qi, b): count}: the algebra chip's reads (APlan)."""
        self.label = rt.label
        ins, alt, sel = rt.perms.arrays()
        self.N = N = ins.shape[0]
        self.ins, self.alt, self.sel = ins, alt, sel
        self.draws = [(np.asarray(ids, dtype=np.int64), k) for ids, k, _ in rt.draws]
        self.nbits, self.qids, _ = rt.bits[-1] if rt.bits else (0, np.zeros((0, 1), dtype=np.int64), None)
        self.Q = self.qids.shape[0]
        self.grinds = [(np.asarray(ids, dtype=np.int64), b) for ids, b in rt.grinds]
        self.roots = [(np.asarray(h, dtype=np.int64), m, s) for h, m, s in rt.roots]
        self.pinned = dict(getattr(rt, "pinned", None) or {})    # msg -> words (layer._pin_vk)
        self.pinned_h = dict(getattr(rt, "pinned_h", None) or {})    # msg -> 16-bit halves (llm._pin_assign)
        from .countmap import CountMap
        # the algebra chip's count maps are kept as they are (arrays; a dict of them held ~17 GiB at 4x4K)
        self.mval = mval if isinstance(mval, CountMap) else dict(mval or {})
        self.qbit = qbit if isinstance(qbit, CountMap) else dict(qbit or {})
        # every value read, by kind
        reads = [ins.reshape(-1), alt[alt >= 0]] + [ids for ids, _ in self.draws] + \
            [self.qids.reshape(-1)] + [ids for ids, _ in self.grinds] + [h.reshape(-1) for h, _, _ in self.roots]
        reads = np.concatenate(reads + [np.array([R.ZERO], dtype=np.int64)])
        kd = R.kind_of(reads)
        other = np.unique(reads[kd != R.O])
        # elements the algebra chip reads, and every word of the cap messages (root reads land on any)
        extra = R.vid(R.M, self.mval.packed) if isinstance(self.mval, CountMap) else \
            np.array([int(R.vid(R.M, (i << 32) | k)) for i, k in self.mval], dtype=np.int64)
        self.cap_msgs = sorted({m for _, m, _ in self.roots})
        self.other = np.unique(np.concatenate([other, extra])) if len(extra) else other
        self.base = 16 * N
        _id_bounds(self)
        # read multiplicities: perm inputs (ins always, alt for the selected slots: each node reads
        # its current and sibling digests once in total), and the other readers
        reads = [ins.reshape(-1)] + [ids for ids, _ in self.draws]
        dec = _dec_rows(self)                   # query and proof-of-work elements, padded with zeros
        if dec:
            reads.append(np.array([r[0] for r in dec], dtype=np.int64).reshape(-1))
        reads += [h.reshape(-1) for h, _, _ in self.roots]
        self.cnt = np.bincount(self.cid(np.concatenate(reads)), minlength=self.base + len(self.other))
        # a recording: the coverage check runs unless the caller opts out by name (hash-chip unit tests of
        # protocols without an algebra chip)
        if coverage_check and isinstance(rt, R.P2RecTranscript):
            if mval is None or getattr(rt, "absorbed", None) is None:
                raise ValueError("layer recording: Plan needs the algebra chip's reads (mval) and the absorbed set")
            coverage(self, rt)

    def cid(self, ids):
        """Compact ids."""
        ids = np.asarray(ids, dtype=np.int64)
        out = np.empty(ids.shape, dtype=np.int64)
        o = R.kind_of(ids) == R.O
        out[o] = R.payload(ids[o])
        if (~o).any():
            j = np.searchsorted(self.other, ids[~o])
            assert np.all(self.other[j] == ids[~o])
            out[~o] = self.base + j
        return out

    def mult(self, ids):
        return self.cnt[self.cid(ids)]

    def of_kind(self, k):
        return self.other[R.kind_of(self.other) == k]


def _id_bounds(plan):
    """No-wrap bounds of every identifier this chip writes or reads (docs/spec-2026-11-29-k8-qwen.md section 5): the
    LogUp memories hold identifiers as field elements, so each component must be an integer below p, or two
    identifiers alias (GLM finding F3).  VAL: compact ids 16 t + j (t < 2^n of the permutation domain, padding rows
    included) and base + i; MID: (t, 16 k + j); CAPW / MVAL: (message, index) of a word or element; CHAL / CHALV:
    (draw, coordinate); QBIT / QSH: (query, bit or shift)."""
    n = _nb(plan.N) if plan.N > 4 else 2                    # p2perm's rows (perm_domains: _perm_n)
    kd = R.kind_of(plan.other)
    pl = R.payload(plan.other[(kd == R.M) | (kd == R.W) | (kd == R.H)])
    bad = []
    if 16 << n >= P:
        bad.append(f"permutation-output ids 16 t + j reach {16 << n}")
    if plan.base + len(plan.other) >= P:
        bad.append(f"{plan.base + len(plan.other)} compact ids")
    if len(pl) and (int((pl >> 32).max()) >= P or int((pl & 0xFFFFFFFF).max()) >= P):
        bad.append("message ids")
    if len(plan.draws) >= P or any(k >= P for _, k in plan.draws):
        bad.append("draw ids")
    if plan.Q >= P or plan.nbits >= P:
        bad.append("query ids")
    if bad:                                 # raised, not asserted (python -O would drop an assert)
        raise ValueError(f"p2chip: identifiers reach p = {P}: {', '.join(bad)} (docs/spec-2026-11-29-k8-qwen.md, 5)")


def coverage(plan, rt):
    """Fail-closed check of the recording (docs/spec-2026-11-27-assign-pin.md, 3.2): every element of every message of
    the recorded proof is read by a check, i.e. by something other than the transcript's sponge (whose reads absorb it):
    the algebra chip, a Merkle or other non-sponge permutation, a draw, the query / proof-of-work decomposition or a root
    check. Exempt: commitment caps (read by the Merkle root checks through the words domain), proof-of-work nonces
    (the check constrains their hash, the value is free by design) and pinned messages. Every absorbed byte message in
    the half-word form must be pinned (its header fixes the form, but a witness could choose halves the native encoder
    would absorb as words, and padding halves are otherwise free). A message whose content steers the recorded
    structure and is otherwise unread (the LogUp chunk assignment before its pin, harness 2026-11-27) stops the record
    here. Necessary, not sufficient: a read by the algebra chip need not reach an assertion."""
    msgs = rt.msgs
    kd, pl = R.kind_of(plan.other), R.payload(plan.other)
    sel = np.flatnonzero((kd == R.M) | (kd == R.W) | (kd == R.H))
    ids = plan.other[sel]
    other = plan.cnt[plan.base + sel].astype(np.int64)
    sm = rt.perms.sponge_mask()
    for a in range(0, plan.N, 1 << 20):                    # minus the sponge's reads (in chunks: 16K shapes)
        x = plan.ins[a:a + (1 << 20)][sm[a:a + (1 << 20)]].reshape(-1)
        x = x[R.kind_of(x) != R.O]
        if len(x):
            j = np.searchsorted(ids, x)
            ok = j < len(ids)
            ok[ok] = ids[j[ok]] == x[ok]
            np.subtract.at(other, j[ok], 1)
    if plan.mval:                                          # plus the algebra chip's reads of field elements
        from .countmap import CountMap
        ma = R.vid(R.M, plan.mval.packed) if isinstance(plan.mval, CountMap) else \
            np.fromiter((int(R.vid(R.M, (i << 32) | k)) for i, k in plan.mval), dtype=np.int64, count=len(plan.mval))
        other[np.isin(ids, ma)] += 1
    mi = R.payload(ids) >> 32
    o = np.argsort(mi, kind="stable")
    mi, oth = mi[o], other[o]
    starts = np.flatnonzero(np.r_[True, mi[1:] != mi[:-1]]) if len(mi) else np.zeros(0, dtype=np.int64)
    info = {}
    if len(mi):
        omin = np.minimum.reduceat(oth, starts)
        info = {int(m): (int(n), int(c)) for m, n, c in zip(mi[starts], np.diff(np.r_[starts, len(mi)]), omin)}
    exempt = set(plan.cap_msgs) | set(rt.grind_msgs) | set(plan.pinned) | set(plan.pinned_h)
    bad = []
    for i, m in enumerate(msgs):
        isb = isinstance(m, (bytes, bytearray))
        n_el = len(R.encode(m)) - 1 if isb else int(np.asarray(m).size)
        if n_el == 0:
            continue                                       # no content; its length is the layout's
        n, c = info.get(i, (0, 0))
        if isb and i in rt.absorbed and R.encode(m)[0] % 2 and i not in plan.pinned_h:
            bad.append((i, "half-word byte message not pinned", n_el, n, c))
        elif i not in exempt and (n < n_el or c < 1):
            here = np.flatnonzero(R.payload(ids) >> 32 == i)
            k_all = R.payload(ids[here]) & 0xFFFFFFFF
            unread = np.setdiff1d(np.arange(n_el), k_all[other[here] >= 1])
            bad.append((i, ("byte" if isb else "field") + (" message absorbed" if i in rt.absorbed else " message") +
                        ", elements read by no check", n_el, n, c, unread[:8].tolist()))
    if bad:
        raise ValueError(f"layer recording: {len(bad)} message(s) read by no check (first: "
                         f"{bad[:3]}; (index, what, elements, elements present, min reads by checks)); pin or check them")


# ------------------------------------------------------------------ evaluation (witness values)
PREP = [None]           # a directory: per-shape arrays of the witness (_shape), saved once, memory-mapped after


def _shape(plan, key, fn):
    """fn() (an array that depends only on the plan), computed once per shape: kept on the plan, and saved to
    PREP[0] when set (ZK_L1PREP)."""
    c = plan.__dict__.setdefault("_shapec", {})
    if key not in c:
        f = os.path.join(PREP[0], key + ".npy") if PREP[0] else None
        if f:
            from . import codeid
            codeid.guard_dir(PREP[0], f"the per-shape permutation arrays {PREP[0]}")
        if f and os.path.exists(f):
            c[key] = np.load(f, mmap_mode="r")
        else:
            v = np.ascontiguousarray(fn())
            if f:
                np.save(f, v)
                # kept as later proofs find it, memory-mapped: the computed array is freed once its caller drops it
                # (the gather bases of the first build of a 16K shape are tens of GiB, 2026-11-27)
                del v
                v = np.load(f, mmap_mode="r")
            c[key] = v
    return c[key]


def _ov_layout(plan):
    """The per-shape part of other_values: constant positions and values, statement positions and payloads,
    and the message elements grouped by message: (group message, group offsets, positions, element index,
    half-word flag)."""
    kd, pl = R.kind_of(plan.other), R.payload(plan.other)
    c = np.flatnonzero(kd == R.C)
    pb = np.flatnonzero(kd == R.PUB)
    msg = np.flatnonzero(kd >= R.M)
    msg = msg[(kd[msg] != R.O)]
    i_all, j_all = pl[msg] >> 32, pl[msg] & 0xFFFFFFFF
    order = np.argsort(i_all, kind="stable")
    t = msg[order]
    gi = i_all[order]
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(gi)) + 1, [len(gi)]]) if len(gi) else np.zeros(1, np.int64)
    return dict(c=c, cv=pl[c], pb=pb, pbl=pl[pb], gmsg=gi[bounds[:-1]], goff=bounds, t=t, j=j_all[order],
                h=(kd[t] == R.H).astype(np.int8))


def _ov_gather(plan):
    """Per-shape gather of the message elements of other_values: positions t, message index, word index, and
    the half-word shift (-1: a whole word)."""
    L = {k: _shape(plan, f"p2_ov_{k}", lambda k=k: _ov_layout(plan)[k]) for k in ("gmsg", "goff", "t", "j", "h")}

    def f():
        j, h = np.asarray(L["j"], dtype=np.int64), np.asarray(L["h"]).astype(bool)
        m = np.repeat(np.asarray(L["gmsg"], dtype=np.int64), np.diff(np.asarray(L["goff"], dtype=np.int64)))
        return np.stack([np.asarray(L["t"], dtype=np.int64), m, np.where(h, j >> 1, j),
                         np.where(h, 16 * (j & 1), -1)])
    return _shape(plan, "p2_ov_gather", f)


def other_values(plan, msgs, label=None):
    """Values of plan.other (constants, statement elements, message elements, words and limbs)."""
    from .msgflat import words
    label = plan.label if label is None else label
    pub = np.array(R.encode(R.PREFIX + bytes(label)), dtype=np.int64)
    ov = np.zeros(len(plan.other), dtype=np.int64)
    L = {k: _shape(plan, f"p2_ov_{k}", lambda k=k: _ov_layout(plan)[k]) for k in ("c", "cv", "pb", "pbl")}
    ov[L["c"]] = L["cv"]
    ov[L["pb"]] = pub[L["pbl"]]
    G = np.asarray(_ov_gather(plan))
    if G.shape[1]:
        W, off = words(msgs)
        v = W[off[G[1]] + G[2]]
        h = G[3] >= 0
        v[h] = (v[h] >> G[3][h]) & 0xFFFF
        ov[G[0]] = v
    return ov


def evaluate(plan, msgs, label=None):
    """Values of every id for a proof: (other values (len(plan.other),), perm inputs (N, 16) uint32, perm
    outputs (N, 16), query positions (Q,) or None, selector bits (N,), val: ids -> values)."""
    from ..b3s import p2_eval, p2_eval_par
    if os.environ.get("ZK_P2PAR", "1") != "0":       # dataflow-parallel, bit-identical (p2s_eval_par_c)
        p2_eval = lambda *a: p2_eval_par(*a, blk=16)
    ov = other_values(plan, msgs, label)
    N = plan.N
    def refs():
        ref = lambda ids: np.where(plan.cid(ids) < plan.base, plan.cid(ids), plan.base - 1 - plan.cid(ids))
        src = ref(plan.ins)
        alt = np.full((N, 16), np.iinfo(np.int64).min, dtype=np.int64)
        has = plan.alt >= 0
        alt[has] = ref(plan.alt[has])
        return src, alt
    src = _shape(plan, "p2_src", lambda: refs()[0])
    alt = _shape(plan, "p2_alt", lambda: refs()[1])
    bit = np.zeros(N, dtype=np.uint8)
    out = np.zeros((N, 16), dtype=np.uint32)
    xin = np.zeros((N, 16), dtype=np.uint32)
    ov32 = np.ascontiguousarray(ov, dtype=np.uint32)

    def valc(c):
        """Values of compact ids c."""
        c = np.asarray(c)
        o = c < plan.base
        r = np.empty(c.shape, dtype=np.int64)
        r[o] = out.reshape(-1)[c[o]]
        r[~o] = ov[c[~o] - plan.base]
        return r

    def val(ids):
        return valc(plan.cid(np.asarray(ids)))
    val.c = valc
    hs = plan.sel[:, 0] >= 0
    t_s = int(np.argmax(hs)) if hs.any() else N        # path nodes read the query positions
    p2_eval(0, t_s, src, alt, bit, ov32, out, xin)
    qs = None
    if plan.Q:
        assert t_s == N or int(R.payload(plan.qids).max()) // 16 < t_s
        qs = query_positions(plan, val(plan.qids))
    if t_s < N:
        sl = plan.sel[hs]
        bit[hs] = (qs[sl[:, 0]] >> sl[:, 1]) & 1
        p2_eval(t_s, N, src, alt, bit, ov32, out, xin)
    return ov, xin, out, qs, bit.astype(np.int64), val          # xin: uint32, canonical (the evaluator's outputs)


def query_positions(plan, e):
    """e (Q, chunks) squeezed elements -> positions (p2s_bits)."""
    q = np.zeros(e.shape[0], dtype=np.int64)
    for c in range(e.shape[1]):
        q |= (e[:, c] & ((1 << CH) - 1)) << (CH * c)
    return q & ((1 << plan.nbits) - 1)


# ------------------------------------------------------------------ domains
def _perm_n(plan):
    return _nb(plan.N) if plan.N > 4 else 2


def perm_domains(plan, data=None, name="p2perm"):
    """The segments of the permutation rows (p2dom), segment k's outputs joined to segment k + 1 by
    (MID, t, 16 k + j, value)."""
    N = plan.N
    n = _perm_n(plan)
    size = 1 << n
    on = data is not None
    act = np.zeros(size, dtype=np.int64)
    hs = np.zeros(size, dtype=np.int64)
    qsel = np.zeros(size, dtype=np.int64)
    bsel = np.zeros(size, dtype=np.int64)
    rid = np.zeros((size, 16), dtype=np.int64)
    aid = np.zeros((size, 16), dtype=np.int64)
    om = np.zeros((size, 16), dtype=np.int64)
    tid = np.arange(size, dtype=np.int64)
    if on:
        act[:N] = 1
        s = plan.sel[:, 0] >= 0
        hs[:N] = s
        qsel[:N] = np.where(s, plan.sel[:, 0], 0)
        bsel[:N] = np.where(s, plan.sel[:, 1], 0)
        rid[:N] = plan.cid(plan.ins)
        aid[:N] = np.where(plan.alt >= 0, plan.cid(np.where(plan.alt >= 0, plan.alt, plan.ins)), 0)
        om[:N] = plan.mult(R.vid(R.O, 16 * np.arange(N)[:, None] + np.arange(16)[None, :]))
    doms = []
    S = len(PD.SEGS)
    for k in range(S):
        d = dm.Domain(f"{name}{k}", n, 1)
        pub = _pub(d, on)
        dat = data[k] if on else None
        V = {c: d.col(c, _dev(dat[c]) if on else None) for c in PD.cols(k)}
        for cp in PD.exprs(V, k):
            d.zero(cp)
        ac, tc = pub("act", act), pub("tid", tid)
        outs = PD.outputs(V, k)
        if k == 0:
            hsc = pub("hassel", hs)
            bit = d.col("bit", _dev(dat["bit"]) if on else None)
            d.zero(bit * (1 - bit))
            d.zero((1 - hsc) * bit)
            d.lookup(QBIT_TAG, pub("qsel", qsel), pub("bsel", bsel), bit, num=hsc, dynamic=True)
            for j in range(16):
                x = V[f"x{j}"]
                d.lookup(VAL_TAG, pub(f"rid{j}", rid[:, j]), x, num=ac * (1 - bit), dynamic=True)
                d.lookup(VAL_TAG, pub(f"aid{j}", aid[:, j]), x, num=bit, dynamic=True)
        else:
            for j in range(16):
                d.lookup(MID_TAG, tc, 16 * (k - 1) + j, V[f"m{j}"], num=ac, dynamic=True)
        for j, o in enumerate(outs):
            if k < S - 1:
                d.lookup(MID_TAG, tc, 16 * k + j, o, num=-ac)
            else:
                d.lookup(VAL_TAG, 16 * tc + j, o, num=-pub(f"om{j}", om[:, j]))
        doms.append(d)
    return doms


def perm_witness(plan, xin, bit):
    """Padding rows are permutations of zero (their constraints hold; their lookups are inactive)."""
    size = 1 << _perm_n(plan)
    x = np.zeros((size, 16), dtype=np.int64)
    x[:plan.N] = xin
    Ws, _ = PD.witness(x)
    b = np.zeros(size, dtype=np.int64)
    b[:plan.N] = bit
    Ws[0]["bit"] = b
    return Ws


def _writes(d, pub, plan, ids, vals_col, on):
    """(VAL, cid, value) writes of ids (padded rows inactive) with their read multiplicities."""
    size = 1 << d.n
    c = np.zeros(size, dtype=np.int64)
    m = np.zeros(size, dtype=np.int64)
    if on:
        c[:len(ids)] = plan.cid(ids)
        m[:len(ids)] = plan.mult(ids)
    d.lookup(VAL_TAG, pub("cid", c), vals_col, num=-pub("mult", m))


def const_domain(plan, on=True, name="p2const"):
    ids = plan.of_kind(R.C)
    d = dm.Domain(name, _nb(_size(len(ids))), 1)
    pub = _pub(d, on)
    v = np.zeros(_size(len(ids)), dtype=np.int64)
    v[:len(ids)] = R.payload(ids)
    _writes(d, pub, plan, ids, pub("v", v), on)
    return d


def pub_domain(plan, label=None, on=True, name="p2pub"):
    """Statement data: the elements of the transcript's first message."""
    ids = plan.of_kind(R.PUB)
    d = dm.Domain(name, _nb(_size(len(ids))), 1)
    pub = _pub(d, on)
    v = np.zeros(_size(len(ids)), dtype=np.int64)
    if on:
        enc = R.encode(R.PREFIX + bytes(plan.label if label is None else label))
        v[:len(ids)] = np.array(enc, dtype=np.int64)[R.payload(ids)]
    _writes(d, pub, plan, ids, pub("v", v), on)
    return d


def elem_domain(plan, data=None, name="p2elem"):
    ids = plan.of_kind(R.M)
    size = _size(len(ids))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    v = d.col("v", _dev(data["v"]) if on else None)
    _writes(d, pub, plan, ids, v, on)
    mv = np.zeros((size, 3), dtype=np.int64)
    if on:
        pl = R.payload(ids)
        mv[:len(ids), 0], mv[:len(ids), 1] = pl >> 32, pl & 0xFFFFFFFF
        mv[:len(ids), 2] = _mval_counts(plan, ids)
    d.lookup(MVAL_TAG, pub("msg", mv[:, 0]), pub("k", mv[:, 1]), v, num=-pub("mv", mv[:, 2]))
    return d


def _mval_counts(plan, ids):
    """The algebra chip's reads of (MVAL, msg, k) for message-element ids."""
    from .countmap import CountMap
    if not plan.mval:
        return np.zeros(len(ids), dtype=np.int64)
    if isinstance(plan.mval, CountMap):                 # sorted packed keys (msg << 32 | k) already
        keys, cnt = plan.mval.packed, plan.mval.cnt
    else:
        keys = np.array([(i << 32) | k for i, k in plan.mval], dtype=np.int64)
        cnt = np.array(list(plan.mval.values()), dtype=np.int64)
        o = np.argsort(keys)
        keys, cnt = keys[o], cnt[o]
    pl = R.payload(ids)
    j = np.minimum(np.searchsorted(keys, pl), len(keys) - 1)
    return np.where(keys[j] == pl, cnt[j], 0)


def words_domain(plan, data=None, name="p2words"):
    """Byte-message words as elements; cap words also written as (CAPW, msg, j, value), multiplicity cm
    committed (how many root checks read an entry depends on the queries)."""
    ids = plan.of_kind(R.W)
    size = _size(len(ids))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    v = d.col("v", _dev(data["v"]) if on else None)
    cm = d.col("cm", _dev(data["cm"]) if on else None)
    _writes(d, pub, plan, ids, v, on)
    mj = np.zeros((size, 2), dtype=np.int64)
    if on:
        pl = R.payload(ids)
        mj[:len(ids), 0], mj[:len(ids), 1] = pl >> 32, pl & 0xFFFFFFFF
    d.lookup(CAPW_TAG, pub("msg", mj[:, 0]), pub("j", mj[:, 1]), v, num=-cm)
    if size > len(ids):
        # padding rows write nothing: they carry the identifier (msg 0, j 0) of the first message's word 0 with a
        # committed value, so a nonzero multiplicity there was a second writer of that word, unbound by the memory
        # (the exception stated in the paper's LogUp lemma; 2026-11-23 audit: closed)
        live = np.zeros(size, dtype=np.int64)
        live[:len(ids)] = 1
        d.zero((1 - pub("live", live)) * cm)
    if plan.pinned:                 # caps fixed by the verified layer's verification key (layer._pin_vk)
        pin, pv = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
        if on:
            pl = R.payload(ids)
            m, j = pl >> 32, pl & 0xFFFFFFFF
            for msg, words in plan.pinned.items():
                r = np.flatnonzero(m == msg)
                # every word of the pinned message has its row (a wrong index or form would pin nothing)
                assert len(r) == len(words) and np.array_equal(np.sort(j[r]), np.arange(len(words))), (msg, len(r))
                pin[r], pv[r] = 1, words[j[r]]
        d.zero(pub("pin", pin) * (v - pub("pinv", pv)))
    return d


def words_witness(plan, ov, roots_e):
    """roots_e: per root check, the cap entries read (Q,)."""
    ids = _shape(plan, "p2_words_ids", lambda: plan.of_kind(R.W))
    ix = _shape(plan, "p2_words_ix", lambda: plan.cid(ids) - plan.base)
    size = _size(len(ids))
    v = np.zeros(size, dtype=np.int64)
    v[:len(ids)] = ov[ix]
    cm = np.zeros(size, dtype=np.int64)
    if len(plan.roots):                     # every cap word a root check reads, counted at once
        rd = np.concatenate([R.vid(R.W, (m << 32) | (8 * np.asarray(e, dtype=np.int64)[:, None] + np.arange(8)).reshape(-1))
                             for (h, m, s), e in zip(plan.roots, roots_e)])
        k = np.searchsorted(ids, rd)
        assert np.array_equal(ids[k], rd)
        cm[:len(ids)] = np.bincount(k, minlength=len(ids))
    return {"v": v, "cm": cm}


def limb_domain(plan, data=None, name="p2limb"):
    ids = plan.of_kind(R.H)
    size = _size(len(ids))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    lo = d.col("lo", _dev(data["lo"]) if on else None)
    hi = d.col("hi", _dev(data["hi"]) if on else None)
    d.lookup(RANGE8, lo)
    d.lookup(RANGE8, hi)
    _writes(d, pub, plan, ids, lo + 256 * hi, on)
    if plan.pinned_h:               # byte messages fixed by the recorded structure (llm._pin_assign)
        # lo, hi in [0, 256) (RANGE8), so lo + 256 hi < 2^16 < p and the pinned half pinv < 2^16: the equation is
        # the integer equation (docs/spec-2026-11-27-assign-pin.md, 4)
        pin, pv = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
        if on:
            pl = R.payload(ids)
            m, k = pl >> 32, pl & 0xFFFFFFFF
            for msg, halves in plan.pinned_h.items():
                r = np.flatnonzero(m == msg)
                assert len(r) == len(halves) and np.array_equal(np.sort(k[r]), np.arange(len(halves))), (msg, len(r))
                pin[r], pv[r] = 1, np.asarray(halves, dtype=np.int64)[k[r]]
        d.zero(pub("pin", pin) * (lo + 256 * hi - pub("pinv", pv)))
    return d


def limb_witness(plan, ov):
    ix = _shape(plan, "p2_limb_ix", lambda: plan.cid(plan.of_kind(R.H)) - plan.base)
    v = np.zeros(_size(len(ix)), dtype=np.int64)
    v[:len(ix)] = ov[ix]
    return {"lo": v & 255, "hi": v >> 8}


def chal_domain(plan, data=None, name="p2chal"):
    rows = [(di, m, int(ids[m])) for di, (ids, k) in enumerate(plan.draws) for m in range(k)]
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and rows:
        A[:len(rows), :2] = [r[:2] for r in rows]
        A[:len(rows), 2] = plan.cid(np.array([r[2] for r in rows], dtype=np.int64))
        act[:len(rows)] = 1
    v = d.col("v", _dev(data["v"]) if on else None)
    ac = pub("act", act)
    d.lookup(VAL_TAG, pub("cid", A[:, 2]), v, num=ac, dynamic=True)
    d.lookup(CHAL_TAG, pub("draw", A[:, 0]), pub("m", A[:, 1]), v, num=-ac)
    return d


def chal_witness(plan, val):
    c = _shape(plan, "p2_chal_cid", lambda: plan.cid(np.array([int(ids[m]) for ids, k in plan.draws for m in range(k)],
                                                               dtype=np.int64)))
    v = np.zeros(_size(len(c)), dtype=np.int64)
    if len(c):
        v[:len(c)] = val.c(c)
    return {"v": v}


def _dec_rows(plan):
    """Rows of the decomposition domain: (ids (2,), zero-bit mask (48,), query index or -1)."""
    rows = []
    zero = R.ZERO
    for qi in range(plan.Q):
        ids = list(plan.qids[qi]) + [zero] * (2 - plan.qids.shape[1])
        rows.append((ids, np.zeros(2 * CH, dtype=np.int64), qi))
    for ids, bits in plan.grinds:
        assert len(ids) <= 2
        mask = np.zeros(2 * CH, dtype=np.int64)
        r = bits
        for c in range(len(ids)):
            k = min(CH, r)
            mask[CH * c:CH * c + k] = 1
            r -= k
        rows.append((list(ids) + [zero] * (2 - len(ids)), mask, -1))
    return rows


def _shifts(plan):
    """Distinct shifts read per query (root checks)."""
    return sorted({s for _, _, s in plan.roots})


def dec_domain(plan, data=None, name="p2dec"):
    rows = _dec_rows(plan)
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    col = lambda nm: d.col(nm, _dev(data[nm]) if on else None)
    ids = np.zeros((size, 2), dtype=np.int64)
    mask = np.zeros((size, 2 * CH), dtype=np.int64)
    qi = np.zeros(size, dtype=np.int64)
    isq = np.zeros(size, dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        for r, (i_, m_, q_) in enumerate(rows):
            ids[r] = plan.cid(np.array(i_, dtype=np.int64))
            mask[r], qi[r], isq[r], act[r] = m_, max(q_, 0), q_ >= 0, 1
    ac, iq, qc = pub("act", act), pub("isq", isq), pub("qi", qi)
    bits = [col(f"b{b}") for b in range(2 * CH)]
    for b in range(2 * CH):
        d.zero(bits[b] * (1 - bits[b]))
        d.zero(pub(f"z{b}", mask[:, b]) * bits[b])
    nbits = plan.nbits
    for c in range(2):
        e, h = col(f"e{c}"), col(f"h{c}")
        d.lookup(VAL_TAG, pub(f"id{c}", ids[:, c]), e, num=ac, dynamic=True)
        low = sum(bits[CH * c + b] * (1 << b) for b in range(CH))
        d.zero(e - low - (1 << CH) * h)
        d.lookup(RANGE, h)
        d.lookup(RANGE, h + 1)
    qmult = np.zeros((size, 2 * CH), dtype=np.int64)
    if on:
        for b, m in plan_bit_reads(plan).items():
            qmult[:plan.Q, b] += m
        for (q_, b), m in plan.qbit.items():
            qmult[q_, b] += m
    for b in range(min(nbits, 2 * CH)):
        d.lookup(QBIT_TAG, qc, b, bits[b], num=-pub(f"qm{b}", qmult[:, b]))
    for s, m in plan_shift_reads(plan).items():
        val = sum(bits[b] * (1 << (b - s)) for b in range(s, nbits)) if s < nbits else 0 * bits[0]
        d.lookup(QSH_TAG, qc, s, val, num=-m * iq)
    return d


def plan_bit_reads(plan):
    """Reads of (QBIT, qi, b) per bit b, the same for every query: path nodes of each tree."""
    if getattr(plan, "_br", None) is None:
        cnt = {}
        s = plan.sel[plan.sel[:, 0] >= 0]
        if len(s):
            assert plan.Q and np.all(np.bincount(s[:, 0], minlength=plan.Q) == len(s) // plan.Q)
            b0 = s[s[:, 0] == 0, 1]
            for b in b0.tolist():
                cnt[b] = cnt.get(b, 0) + 1
        plan._br = cnt
    return plan._br


def plan_shift_reads(plan):
    cnt = {}
    for _, _, s in plan.roots:
        cnt[s] = cnt.get(s, 0) + 1
    return cnt


def dec_witness(plan, val):
    rows = _dec_rows(plan)
    size = _size(len(rows))
    W = {}
    e = np.zeros((size, 2), dtype=np.int64)
    if rows:
        e[:len(rows)] = val(np.array([r[0] for r in rows], dtype=np.int64))
    for c in range(2):
        W[f"e{c}"] = e[:, c]
        W[f"h{c}"] = e[:, c] >> CH
        for b in range(CH):
            W[f"b{CH * c + b}"] = (e[:, c] >> b) & 1
    return W


def root_domain(plan, data=None, name="p2root"):
    """One row per (root check, query): 8 digest words read from VAL and from the cap entry q >> s."""
    nr = len(plan.roots) * plan.Q
    size = _size(nr)
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    hid = np.zeros((size, 8), dtype=np.int64)
    msg = np.zeros(size, dtype=np.int64)
    sh = np.zeros(size, dtype=np.int64)
    qi = np.zeros(size, dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        r = 0
        for h, m, s in plan.roots:
            Q = h.shape[0]
            hid[r:r + Q] = plan.cid(h)
            msg[r:r + Q], sh[r:r + Q], qi[r:r + Q], act[r:r + Q] = m, s, np.arange(Q), 1
            r += Q
    ac = pub("act", act)
    e = d.col("e", _dev(data["e"]) if on else None)
    mc, qc = pub("msg", msg), pub("qi", qi)
    d.lookup(QSH_TAG, qc, pub("sh", sh), e, num=ac, dynamic=True)
    for j in range(8):
        v = d.col(f"v{j}", _dev(data[f"v{j}"]) if on else None)
        d.lookup(VAL_TAG, pub(f"h{j}", hid[:, j]), v, num=ac, dynamic=True)
        d.lookup(CAPW_TAG, mc, 8 * e + j, v, num=ac, dynamic=True)
    return d


def root_witness(plan, val, qs):
    nr = len(plan.roots) * plan.Q
    size = _size(nr)
    W = {f"v{j}": np.zeros(size, dtype=np.int64) for j in range(8)}
    W["e"] = np.zeros(size, dtype=np.int64)
    ents = []
    if plan.roots:                          # the roots' digests, gathered at once (compact ids per shape)
        hc = _shape(plan, "p2_root_cid", lambda: np.concatenate([plan.cid(h).reshape(-1, 8) for h, _, _ in plan.roots]))
        hv = val.c(np.asarray(hc))
        for j in range(8):
            W[f"v{j}"][:len(hv)] = hv[:, j]
    r = 0
    for h, m, s in plan.roots:
        Q = h.shape[0]
        ents.append(qs >> s)
        W["e"][r:r + Q] = qs >> s
        r += Q
    return W, ents


def _table():
    """Rows (tag, value): the 7-bit range, then the 8-bit range, padded to 2^9."""
    t = np.zeros((512, 2), dtype=np.int64)
    t[:128, 0], t[:128, 1] = RANGE, np.arange(128)
    t[128:384, 0], t[128:384, 1] = RANGE8, np.arange(256)
    t[384:] = t[0]
    return t


def table_domain(mult=None, name="p2table"):
    d = dm.Domain(name, 9, 1)
    on = mult is not None
    t = _table()
    tg = d.col("tag", _dev(t[:, 0]) if on else None, role="public")
    tv = d.col("t", _dev(t[:, 1]) if on else None, role="public")
    m = d.col("m", _dev(mult) if on else None)
    d.lookup(tg, tv, num=-m)
    return d


def table_mult(dw, lw):
    m = np.zeros(512, dtype=np.int64)
    for c in range(2):
        h = dw[f"h{c}"]
        m[:128] += np.bincount(h, minlength=128)[:128]
        m[:128] += np.bincount(h + 1, minlength=128)[:128]
    for k in ("lo", "hi"):
        m[128:384] += np.bincount(lw[k], minlength=256)[:256]
    return m


# ------------------------------------------------------------------ the chip
def witness(plan, msgs, label=None):
    ov, xin, out, qs, bit, val = evaluate(plan, msgs, label)
    if os.environ.get("ZK_L1GPU", "0") != "0":   # segment columns generated on the GPU (p2segdev)
        from .p2segdev import perm_witness_gpu
        W = dict(perm=perm_witness_gpu(plan, xin, bit))
    else:
        W = dict(perm=perm_witness(plan, xin, bit))
    ec = _shape(plan, "p2_elem_cid", lambda: plan.cid(plan.of_kind(R.M)) - plan.base)
    v = np.zeros(_size(len(ec)), dtype=np.int64)
    v[:len(ec)] = ov[ec]
    W["elem"] = {"v": v}
    W["root"], ents = root_witness(plan, val, qs if qs is not None else np.zeros(0, dtype=np.int64))
    W["words"] = words_witness(plan, ov, ents)
    W["chal"] = chal_witness(plan, val)
    W["dec"] = dec_witness(plan, val)
    W["limb"] = limb_witness(plan, ov)
    W["table"] = table_mult(W["dec"], W["limb"])
    W["qs"] = qs
    if plan.draws:
        shp = lambda: [np.shape(ids) for ids, _ in plan.draws]     # read only when a draw is indexed
        cat = lambda: np.concatenate([np.asarray(ids, dtype=np.int64).reshape(-1) for ids, _ in plan.draws])
        c = _shape(plan, "p2_draw_cid", lambda: plan.cid(cat()))
        o = c < plan.base
        r = np.empty(len(c), dtype=np.int64)
        r[o] = out.reshape(-1)[c[o]]
        r[~o] = ov[c[~o] - plan.base]
        from .alg import Draws
        off = _shape(plan, "p2_draw_off", lambda: np.concatenate([[0], np.cumsum([int(np.prod(x)) for x in shp()])]))
        W["draws"] = Draws(r, np.asarray(off, dtype=np.int64), shp)
    else:
        W["draws"] = []
    return W


def domains(plan, W=None, label=None):
    on = W is not None
    g = lambda k: W[k] if on else None
    return perm_domains(plan, g("perm")) + [const_domain(plan, on), pub_domain(plan, label, on),
            elem_domain(plan, g("elem")), words_domain(plan, g("words")), limb_domain(plan, g("limb")),
            chal_domain(plan, g("chal")),
            dec_domain(plan, g("dec")), root_domain(plan, g("root")), table_domain(g("table"))]
