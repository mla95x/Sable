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
from . import gsort
from .arrdict import ArrDict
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
        """mval {(msg, k): count}, qbit {(qi, b): count}: the algebra chip's reads (APlan).  coverage_check: run
        coverage() on a recording (False: a unit test's synthetic protocol that sends messages nothing reads)."""
        self.label = rt.label
        ins, alt, sel = rt.perms.arrays()
        self.N = N = ins.shape[0]
        self.ins, self.alt, self.sel = ins, alt, sel
        self.draws = [(np.asarray(ids, dtype=np.int64), k) for ids, k, _ in rt.draws]
        self.nbits, self.qids, _ = rt.bits[-1] if rt.bits else (0, np.zeros((0, 1), dtype=np.int64), None)
        self.Q = self.qids.shape[0]
        self.grinds = [(np.asarray(ids, dtype=np.int64), b) for ids, b in rt.grinds]
        self.roots = [(np.asarray(h, dtype=np.int64), m, s) for h, m, s in rt.roots]
        self.pinned = dict(getattr(getattr(rt, "sh", None), "pinned", None) or {})   # msg -> words (p2rec.pin_caps)
        self.mval = ArrDict.of(mval or {})
        self.qbit = dict(qbit or {})
        # every value read, by kind
        reads = [ins.reshape(-1), alt[alt >= 0]] + [ids for ids, _ in self.draws] + \
            [self.qids.reshape(-1)] + [ids for ids, _ in self.grinds] + [h.reshape(-1) for h, _, _ in self.roots]
        reads = np.concatenate(reads + [np.array([R.ZERO], dtype=np.int64)])
        kd = R.kind_of(reads)
        other = gsort.unique(reads[kd != R.O])
        # elements the algebra chip reads, and every word of the cap messages (root reads land on any)
        mv = self.mval.pairs()
        extra = R.vid(R.M, (mv[:, 0] << 32) | mv[:, 1])
        self.cap_msgs = sorted({m for _, m, _ in self.roots})
        self.other = gsort.unique(np.concatenate([other, extra])) if len(extra) else other
        self.base = 16 * N
        _pin_cover(self)
        # compact ids are identifiers of the VAL memory as field elements (16 t + j, base + j): no wrap mod p
        # (GLM 16K: about 8.6e8)
        if self.base + len(self.other) >= P:        # raised, not asserted (python -O drops asserts)
            raise ValueError(f"p2chip: {self.base + len(self.other)} compact ids reach p")
        if 16 << (_nb(N) if N > 4 else 2) >= P:
            raise ValueError("p2chip: the padded permutation rows' ids 16 t + j reach p")
        # read multiplicities: perm inputs (ins always, alt for the selected slots: each node reads
        # its current and sibling digests once in total), and the other readers
        reads = [ins.reshape(-1)] + [ids for ids, _ in self.draws]
        dec = _dec_rows(self)                   # query and proof-of-work elements, padded with zeros
        if dec:
            reads.append(np.array([r[0] for r in dec], dtype=np.int64).reshape(-1))
        reads += [h.reshape(-1) for h, _, _ in self.roots]
        self.cnt = np.bincount(self.cid(np.concatenate(reads)), minlength=self.base + len(self.other))
        if coverage_check:                                  # a recording (P2RecTranscript, segrec.Merged)
            if not hasattr(rt, "sh"):
                raise ValueError("layer recording without its shared record (sh): coverage cannot run")
            if mval is None:
                raise ValueError("layer recording: Plan needs the algebra chip's reads (mval) for the coverage check")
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

    # structure-only index arrays, computed once per shape (precompute: saved with the recorded structure)
    def memo(self, key, fn):
        m = self.__dict__.setdefault("_memo", {})
        if key not in m:
            m[key] = fn()
        return m[key]

    def cid_kind(self, k):
        return self.memo(("cid", k), lambda: self.cid(self.of_kind(k)))

    def mult_kind(self, k):
        return self.memo(("mult", k), lambda: self.cnt[self.cid_kind(k)])

    def refs(self):
        """(src, alt) perm-input references for p2_eval: compact ids, or -1 - j for element j of other."""
        def ref(c):
            return np.where(c < self.base, c, self.base - 1 - c)

        def mk():
            N = self.N
            src = np.ascontiguousarray(ref(self.cid(self.ins)))
            alt = np.full((N, 16), np.iinfo(np.int64).min, dtype=np.int64)
            has = self.alt >= 0
            alt[has] = ref(self.cid(self.alt[has]))
            return src, alt
        return self.memo("refs", mk)

    def perm_ids(self):
        """(rid, aid, om) of perm_domains: input ids, alternative ids, output multiplicities."""
        def mk():
            N = self.N
            rid = self.cid(self.ins)
            aid = np.where(self.alt >= 0, self.cid(np.where(self.alt >= 0, self.alt, self.ins)), 0)
            om = self.mult(R.vid(R.O, 16 * np.arange(N)[:, None] + np.arange(16)[None, :]))
            return rid, aid, om
        return self.memo("perm_ids", mk)

    def precompute(self):
        """Fill the memo (call before saving the plan, so every proof reuses it)."""
        self.refs()
        self.perm_ids()
        for k in (R.C, R.PUB, R.M, R.W, R.H):
            self.mult_kind(k)
        self.memo("mval", lambda: _mval_counts(self, self.of_kind(R.M)))
        self.memo("draw_ids", lambda: (np.concatenate([np.asarray(i, dtype=np.int64) for i, _ in self.draws])
                                       if self.draws else np.zeros(0, dtype=np.int64)))

    def of_kind(self, k):
        return self.other[R.kind_of(self.other) == k]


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
            if f:                               # written whole, then renamed (a power-off leaves no partial file)
                with open(f + ".tmp", "wb") as fh:
                    np.save(fh, v)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(f + ".tmp", f)
                # kept as later proofs find it, memory-mapped: the computed array is freed once its caller drops it
                # (the gather bases of a 16K shape's first build are tens of GiB)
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
    import time
    te = time.time()
    ov = other_values(plan, msgs, label)
    TIMES["ev:other"] = round(time.time() - te, 1)
    N = plan.N
    src, alt = plan.refs()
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
    if os.environ.get("ZK_P2ORD", "1") != "0":
        # by dependency level (p2_eval_ord, bit-identical): the 45-layer structure is ~45 chains of depth ~5e5,
        # which threads taking blocks in index order mostly wait on (16K: 45 s -> ~6 s); the order is per shape
        from ..b3s import p2_eval_ord, p2_levels

        def orders():
            lev = p2_levels(src, alt)
            return (np.argsort(lev[:t_s], kind="stable").astype(np.int64),
                    t_s + np.argsort(lev[t_s:], kind="stable").astype(np.int64))
        te = time.time()
        o1, o2 = plan.memo(("p2order", t_s), orders)
        TIMES["ev:order"] = round(time.time() - te, 1)
        p2_eval = lambda a, b, *r: p2_eval_ord(a, o1 if (a, b) == (0, t_s) else o2, *r)   # noqa: E731
    te = time.time()
    p2_eval(0, t_s, src, alt, bit, ov32, out, xin)
    TIMES["ev:perms"] = round(time.time() - te, 1)
    qs = None
    if plan.Q:
        assert t_s == N or int(R.payload(plan.qids).max()) // 16 < t_s
        qs = query_positions(plan, val(plan.qids))
    if t_s < N:
        sl = plan.sel[hs]
        bit[hs] = (qs[sl[:, 0]] >> sl[:, 1]) & 1
        te = time.time()
        p2_eval(t_s, N, src, alt, bit, ov32, out, xin)
        TIMES["ev:perms2"] = round(time.time() - te, 1)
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
        rid[:N], aid[:N], om[:N] = plan.perm_ids()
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
    if on and len(ids):                           # ids: plan.of_kind(k) (the domains' callers)
        k = int(R.kind_of(ids[:1])[0])
        c[:len(ids)] = plan.cid_kind(k)
        m[:len(ids)] = plan.mult_kind(k)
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
        mv[:len(ids), 2] = plan.memo("mval", lambda: _mval_counts(plan, ids))
    d.lookup(MVAL_TAG, pub("msg", mv[:, 0]), pub("k", mv[:, 1]), v, num=-pub("mv", mv[:, 2]))
    return d


def _mval_counts(plan, ids):
    """The algebra chip's reads of (MVAL, msg, k) for message-element ids."""
    if not plan.mval:
        return np.zeros(len(ids), dtype=np.int64)
    keys, cnt = plan.mval.karr, plan.mval.counts    # sorted (arrdict)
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
        # committed value, so a nonzero multiplicity there would be a second writer of that word, unbound by the
        # memory (the exception stated in the paper's LogUp lemma)
        live = np.zeros(size, dtype=np.int64)
        live[:len(ids)] = 1
        d.zero((1 - pub("live", live)) * cm)
    if plan.pinned:                 # the model's caps: words fixed by the verification key
        pin, pv = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
        if on:                      # per message: its slice of the sorted ids (_msg_ids), not a scan of all of them
            for msg, words in plan.pinned.items():
                sl = _msg_ids(ids, R.W, msg)
                if sl.stop > sl.start:
                    pin[sl] = 1
                    pv[sl] = np.asarray(words, dtype=np.int64)[R.payload(ids[sl]) & 0xFFFFFFFF]
        d.zero(pub("pin", pin) * (v - pub("pinv", pv)))
    return d


def _msg_ids(other, kind, m):
    """Slice of plan.other (sorted) holding the ids of kind (W or H) of message m."""
    lo = np.searchsorted(other, R.vid(kind, np.int64(m) << 32))
    hi = np.searchsorted(other, R.vid(kind, np.int64(m + 1) << 32))
    return slice(int(lo), int(hi))


def _pin_cover(plan):
    """Every pinned message (p2rec.pin_caps, pin_bytes) is pinned whole: its ids among plan.other are exactly its
    k words W(m, 0..k-1) or exactly its 2k limbs H(m, 0..2k-1), so every element the transcript absorbed for it
    is a value of the key (the header, its length and mode, is a constant already); else the plan is refused."""
    for m, w in plan.pinned.items():
        sw, sh_ = _msg_ids(plan.other, R.W, m), _msg_ids(plan.other, R.H, m)
        nw, nh = sw.stop - sw.start, sh_.stop - sh_.start
        k = len(w)
        if nw and nh or (nw and not np.array_equal(R.payload(plan.other[sw]) & 0xFFFFFFFF, np.arange(k))) or \
                (nh and not np.array_equal(R.payload(plan.other[sh_]) & 0xFFFFFFFF, np.arange(2 * k))) or not (nw or nh):
            raise RuntimeError(f"p2chip: pinned message {m} ({k} words) is not absorbed whole ({nw} word ids, "
                               f"{nh} limb ids)")


REPORT = [None]         # a list: coverage() appends (label, findings) of every recording instead of raising


class report_coverage:
    """with report_coverage() as found: every recording's coverage findings are appended to found (label, findings)
    instead of raised (tests/test_glm_coverage.py); restored on exit."""

    def __enter__(self):
        self.prev, REPORT[0] = REPORT[0], []
        return REPORT[0]

    def __exit__(self, *exc):
        REPORT[0] = self.prev
        return False


def coverage(plan, rt, report=False):
    """Fail-closed check of a recording (docs/zk/setup-checks.md; as the Qwen pipeline's check):
    every element of every message the recorded verifier read is read by a check, i.e. by something
    other than a sponge (whose reads absorb it): the algebra chip (mval), a Merkle permutation (leaf hashing, path
    nodes), a draw, the query / proof-of-work decomposition or a root check.  Exempt: commitment caps (the root
    checks read their entries through (CAPW, msg, j) with a committed multiplicity), proof-of-work nonces (the
    check constrains their hash; the value is free by design) and pinned messages (values of the key).  Every
    absorbed byte message in the half-word form (H ids) must be pinned: its halves are range-checked bytes
    only, and a byte message the verifier reads as bytes is parsed in Python (structure of the circuit).  A message
    unread otherwise stops the record here.  Necessary, not sufficient: a read by the algebra chip need not reach
    an assertion.  report: return the findings instead of raising (tests/test_coverage.py, tests/test_glm_coverage.py)."""
    sh = rt.sh
    mform, absorbed, grind = (getattr(sh, a, None) for a in ("mform", "absorbed", "grind_msgs"))
    if mform is None or absorbed is None or grind is None:
        raise ValueError("layer recording without message forms (recorded before 2026-11-28): coverage cannot run")
    order = getattr(sh, "order", None)
    if order is not None and set(mform) != set(range(len(order))):    # every message the verifier read has a form
        miss = sorted(set(range(len(order))) - set(mform))[:4]
        raise ValueError(f"layer recording: messages without a form {miss} (read outside send / record)")
    spm = rt.perms.sponge_mask()
    if len(spm) != plan.N:
        raise ValueError("layer recording: sponge tags do not match the permutations")
    nb = len(plan.other)
    rd = plan.cnt[plan.base:].astype(np.int64)             # reads of each non-output id by every counted reader
    CHK = 1 << 20
    for a in range(0, plan.N, CHK):                        # minus the sponges' reads (in chunks: 16K shapes)
        m = spm[a:a + CHK]
        if m.any():
            x = plan.ins[a:a + CHK][m].reshape(-1)
            x = x[R.kind_of(x) != R.O]
            if len(x):
                rd -= np.bincount(plan.cid(x) - plan.base, minlength=nb)
    assert (rd >= 0).all()
    if len(plan.mval):                                     # plus the algebra chip's reads of message elements
        mv = plan.mval.pairs()
        j = np.searchsorted(plan.other, R.vid(R.M, (mv[:, 0] << 32) | mv[:, 1]))
        rd[j] += 1
    exempt = set(plan.cap_msgs) | set(grind) | set(plan.pinned)
    gs = np.array(sorted(mform), dtype=np.int64)
    kd = np.array([mform[g][0] for g in gs.tolist()], dtype=np.int64)
    ne = np.array([mform[g][1] for g in gs.tolist()], dtype=np.int64)
    bad = []

    def where(g):
        return order[g] if order is not None and g < len(order) else None
    for g in gs[(kd == R.H) & np.isin(gs, list(absorbed))].tolist():
        if g not in plan.pinned:
            bad.append(dict(msg=g, at=where(g), what="half-word byte message not pinned", n=int(mform[g][1])))
    # every element id of every message (kind, g, k < n), in chunks of messages (a message without elements has
    # nothing to check: its header, length and form, is a constant of the circuit)
    gs, kd, ne = gs[ne > 0], kd[ne > 0], ne[ne > 0]
    tot = np.cumsum(ne)
    lo = 0
    seen = np.zeros(nb, dtype=bool)
    while lo < len(gs):
        hi = int(np.searchsorted(tot, (tot[lo - 1] if lo else 0) + (1 << 24), side="right"))
        hi = max(hi, lo + 1)
        g_, k_, n_ = gs[lo:hi], kd[lo:hi], ne[lo:hi]
        rep_ = np.repeat(np.arange(len(g_)), n_)
        e = np.arange(len(rep_)) - np.repeat(np.cumsum(n_) - n_, n_)
        req = R.vid(k_[rep_], (g_[rep_] << 32) | e)
        j = np.minimum(np.searchsorted(plan.other, req), max(nb - 1, 0))
        ok = (plan.other[j] == req) if nb else np.zeros(len(req), dtype=bool)
        seen[j[ok]] = True
        r = np.where(ok, rd[j], 0) if nb else np.zeros(len(req), dtype=np.int64)
        low = np.minimum.reduceat(r, np.r_[0, np.cumsum(n_)[:-1]])
        for t in np.flatnonzero(low < 1):
            g = int(g_[t])
            if g in exempt:
                continue
            s0 = int(np.sum(n_[:t]))
            un = np.flatnonzero(r[s0:s0 + n_[t]] < 1)
            bad.append(dict(msg=g, at=where(g), what=("absorbed " if g in absorbed else "recorded ") +
                            {R.M: "field", R.W: "word", R.H: "half-word"}[int(k_[t])] + " message, elements read by "
                            "no check", n=int(n_[t]), unread=len(un), first=un[:8].tolist(),
                            site=getattr(sh, "msite", {}).get(g)))
        lo = hi
    # an element id of a message the plan holds but no message form names (read outside send / record): refused
    mk = np.isin(R.kind_of(plan.other), [R.M, R.W, R.H]) & ~seen
    if mk.any():
        x = plan.other[mk]
        bad.append(dict(msg=None, what="element ids of no recorded message", n=int(len(x)),
                        first=[(int(R.kind_of(v)), int(R.payload(v) >> 32), int(R.payload(v) & 0xFFFFFFFF))
                               for v in x[:4]]))
    if report:
        return bad
    if REPORT[0] is not None:                              # scripts / GPU tests: collect every recording's findings
        REPORT[0].append((bytes(plan.label), bad))
        return bad
    if bad:
        raise ValueError(f"layer recording: {len(bad)} message(s) read by no check (first: {bad[:3]}); "
                         f"pin or check them (docs/zk/setup-checks.md)")
    return bad


def _limb_pins(plan):
    """Rows of p2limb pinned (limb-mode pinned messages) and their 16-bit values; None when no pinned message has
    limb ids (then p2limb has no pin columns).  Structure only (the same with and without witness data)."""
    def mk():
        ids = plan.of_kind(R.H)
        rows, vals = [], []
        for msg, words in plan.pinned.items():
            sl = _msg_ids(ids, R.H, msg)
            if sl.stop > sl.start:
                j = R.payload(ids[sl]) & 0xFFFFFFFF
                w = np.asarray(words, dtype=np.int64)
                rows.append(np.arange(sl.start, sl.stop))
                vals.append((w[j >> 1] >> (16 * (j & 1))) & 0xFFFF)
        if not rows:
            return None
        return np.concatenate(rows), np.concatenate(vals)
    return plan.memo("limb_pins", mk)


def words_witness(plan, ov, roots_e):
    """roots_e: per root check, the cap entries read (Q,)."""
    ids = _shape(plan, "p2_words_ids", lambda: plan.of_kind(R.W))
    ix = _shape(plan, "p2_words_ix", lambda: plan.cid(ids) - plan.base)
    size = _size(len(ids))
    v = np.zeros(size, dtype=np.int64)
    v[:len(ids)] = ov[plan.cid_kind(R.kind_of(ids[:1])[0]) - plan.base] if len(ids) else 0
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
    lp = _limb_pins(plan) if plan.pinned else None
    if lp is not None:              # limb-mode pinned messages (pin_bytes): limbs fixed by the verification key
        pin, pv = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
        if on:
            pin[lp[0]], pv[lp[0]] = 1, lp[1]
        d.zero(pub("pin", pin) * (lo + 256 * hi - pub("pinv", pv)))     # < 2^16 both sides: no wrap
    return d


def limb_witness(plan, ov):
    ids = plan.of_kind(R.H)
    v = np.zeros(_size(len(ids)), dtype=np.int64)
    v[:len(ids)] = ov[plan.cid_kind(R.kind_of(ids[:1])[0]) - plan.base] if len(ids) else 0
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
TIMES = {}                                    # the last witness()'s steps (seconds), for the build log


def witness(plan, msgs, label=None):
    import time
    TIMES.clear()
    t = [time.time()]

    def lap(k):
        TIMES[k] = round(time.time() - t[0], 1)
        t[0] = time.time()
    ov, xin, out, qs, bit, val = evaluate(plan, msgs, label)
    lap("evaluate")
    if os.environ.get("ZK_L1GPU", "0") != "0":   # segment columns generated on the GPU (p2segdev)
        from .p2segdev import perm_witness_gpu
        W = dict(perm=perm_witness_gpu(plan, xin, bit))
    else:
        W = dict(perm=perm_witness(plan, xin, bit))
    lap("perm")
    ids = plan.of_kind(R.M)
    v = np.zeros(_size(len(ids)), dtype=np.int64)
    v[:len(ids)] = ov[plan.cid_kind(R.kind_of(ids[:1])[0]) - plan.base] if len(ids) else 0
    W["elem"] = {"v": v}
    W["root"], ents = root_witness(plan, val, qs if qs is not None else np.zeros(0, dtype=np.int64))
    lap("root")
    W["words"] = words_witness(plan, ov, ents)
    lap("words")
    W["chal"] = chal_witness(plan, val)
    W["dec"] = dec_witness(plan, val)
    lap("chal+dec")
    W["limb"] = limb_witness(plan, ov)
    W["table"] = table_mult(W["dec"], W["limb"])
    lap("limb+table")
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
