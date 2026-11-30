"""The Merkle chip of the recursive verifier (layer 1): proves the query checks of the main proof's
commitment from the hash DAG of mrk.py, joined to the transcript chip (trxchip.py) for the query
positions and the caps.

Domains (LogUp memory as in trxchip; every id and multiplicity is a layout constant unless noted):
  G, OUT rows  the compressions of every hash op (one chunk each: blocks chained, flags
               CHUNK_START / CHUNK_END | ROOT), with their own state and output-word memories
  IN rows      32 per compression: chaining value (previous block of the op, or the IV), constants,
               block words read from the word memories: (MEL, msg, k) recorded field elements,
               (MWD, msg, j) words of byte messages, (MOUTW, c, w) output words of other ops; a
               path node reads (current, sibling) or (sibling, current) by the query bit it reads
               (QBIT, qi, b), which selects between the two tuples of each block word
  elements     canonical bytes of the recorded field elements the leaves hash, written to MEL
  words        bytes of the byte-message words (siblings), written to MWD
  queries      one row per query: the low word of its 8 output bytes in the transcript, its bits,
               written as (QBIT, qi, b, bit) and (QSH, qi, s, q >> s)
  caps         every word of every cap the checks use: 4 stream bytes (the transcript absorbed the
               cap), written as (CAPW, msg, entry, w) with a committed multiplicity (how many root
               checks land on the entry depends on the queries)
  roots        per root check and word: the op's output word equals word w of cap entry q >> shift
  grind        proof-of-work checks: an op hashes a transcript output digest (its words read from the
               transcript chip) and the 8-byte nonce (stream words, as cap words of entry 0); its first
               8 output bytes as a little-endian integer are below 2^(64 - bits): per byte b with a
               allowed bits, a range lookup of b 2^(8 - a)
Query positions are drawn as 64-bit words masked to nbits <= 31 bits; only the low word is read."""
import numpy as np
from ..field import P
from .. import domain as dm
from ..sumcheck import FULL, ROW, COL
from . import b3dom as B
from . import b3ref as R
from . import trxchip as T
from .mrk import chunk_blocks
from .trxchip import _dev, _nb, _bytes, _pub

MMEMC_TAG, MOUTW_TAG, MEL_TAG, MWD_TAG, QBIT_TAG, QSH_TAG, CAPW_TAG = 75, 76, 77, 78, 79, 80, 81


class MPlan:
    """Compressions of the hash ops and every multiplicity.  lay: trx.Layout with .mlog and .bits."""

    def __init__(self, lay, extra_qbit=None):
        """extra_qbit: reads of query bits {(qi, b): count} by the algebra chip."""
        lg = lay.mlog
        self.lay, self.log = lay, lg
        qd, self.nbits, self.Q, _ = lay.bits[-1]
        assert len(lay.bits) == 1 and self.nbits <= 31
        cvs, blen, flg, src, swap, last = [], [], [], [], [], []
        self.tdig = T.out_comps(lay)
        # proof-of-work checks: BLAKE3(digest || nonce), one compression each
        gops = [([("t", d, w) for w in range(8)] + [("c", pos, w) for w in range(2)], None)
                for d, pos, bits in lay.grinds]
        self.nops = len(lg.ops)
        for words, sw in list(lg.ops) + gops:
            bl = chunk_blocks(len(words))
            assert sw is None or len(bl) == 1
            for t, ((a, b), n, f) in enumerate(bl):
                cvs.append(len(cvs) - 1 if t else -1)
                blen.append(n)
                flg.append(f)
                src.append(list(words[a:b]) + [None] * (16 - (b - a)))
                swap.append(sw)
            last.append(len(cvs) - 1)
        self.N = len(cvs)
        self.cvs, self.blen, self.flg = np.array(cvs), np.array(blen), np.array(flg)
        self.src, self.swap, self.last = src, swap, np.array(last)
        # multiplicities
        self.omult = np.zeros((self.N, 16), dtype=np.int64)
        for c in range(self.N):
            if self.cvs[c] >= 0:
                self.omult[self.cvs[c], :8] += 1
        self.mel, self.mwd, self.qbit, self.qsh = {}, {}, {}, {}
        for c in range(self.N):
            for s in src[c]:
                if s is None:
                    continue
                if s[0] == "h":
                    self.omult[self.last[s[1]], s[2]] += 1
                elif s[0] in ("t", "c"):
                    pass                    # transcript output words, nonce words: counted below
                else:
                    dct = self.mel if s[0] == "e" else self.mwd
                    dct[(s[1], s[2])] = dct.get((s[1], s[2]), 0) + 1
            if swap[c] is not None:
                self.qbit[swap[c]] = self.qbit.get(swap[c], 0) + 1
        for key, cnt in (extra_qbit or {}).items():
            self.qbit[key] = self.qbit.get(key, 0) + cnt
        for n, m, qi, sh in lg.roots:
            self.omult[self.last[n], :8] += 1
            self.qsh[(qi, sh)] = self.qsh.get((qi, sh), 0) + 8
        self.grinds = []                    # (compression, bits)
        for i, (d, pos, bits) in enumerate(lay.grinds):
            c = self.last[self.nops + i]
            self.grinds.append((c, bits))
            self.omult[c, :2] += 1
        # caps: stream positions of every byte of each cap message the roots use
        self.capmsgs = sorted(set(m for _, m, _, _ in lg.roots))
        mpos = {}
        for pos, o in enumerate(lay.stream):
            if o[0] == "m" and o[1] in self.capmsgs:
                mpos[(o[1], o[2])] = pos
        self.caprows = []                   # (msg, entry, word, 4 stream positions)
        for m in self.capmsgs:
            nb = 1 + max(j for (mm, j) in mpos if mm == m)
            for e in range(nb // 32):
                for w in range(8):
                    self.caprows.append((m, e, w, [mpos[(m, 32 * e + 4 * w + j)] for j in range(4)]))
        # nonce words of the grind checks (8-byte sent messages): stream words, entry 0
        for d, pos, bits in lay.grinds:
            npos = {o[2]: p_ for p_, o in enumerate(lay.stream) if o[0] == "m" and o[1] == pos}
            for w in range(2):
                self.caprows.append((pos, 0, w, [npos[4 * w + j] for j in range(4)]))
        # reads of the transcript: the low word of every query's 8 output bytes, the grind digests,
        # the cap and nonce bytes
        self.qdigest = qd
        self.extra_out = [(qd, 2 * qi) for qi in range(self.Q)] + \
            [(d, w) for d, _, _ in lay.grinds for w in range(8)]
        self.extra_stream = [p_ for r in self.caprows for p_ in r[3]]


def _src_tuple(plan, s):
    if s is None:
        return (0, 0, 0)
    if s[0] == "e":
        return (MEL_TAG, s[1], s[2])
    if s[0] == "w":
        return (MWD_TAG, s[1], s[2])
    if s[0] == "t":
        return (T.OUTW_TAG, plan.tdig[s[1]][s[2] // 16], s[2] % 16)
    if s[0] == "c":
        return (CAPW_TAG, s[1], s[2])
    return (MOUTW_TAG, plan.last[s[1]], s[2])


# ------------------------------------------------------------------ witness
def query_words(plan, tplan, to):
    """The low 32-bit word of each query's 8 output bytes (transcript output words to)."""
    w = 2 * np.arange(plan.Q)
    return to[np.array(tplan.dig[plan.qdigest])[w // 16], w % 16]


def query_positions(plan, tplan, to):
    return query_words(plan, tplan, to) & ((1 << plan.nbits) - 1)


def _waves(plan):
    """Per-shape gather plan of the witness: per compression and block word a source kind (0 zero,
    1 recorded element, 2 byte-message word, 3 output word of an earlier compression, 4 transcript
    output word, 5 nonce word) with its indices, and the compressions grouped into waves (op depth,
    block index) that can be compressed together."""
    if hasattr(plan, "_wv"):
        return plan._wv
    N = plan.N
    kind = np.zeros((N, 16), dtype=np.int64)
    i1 = np.zeros((N, 16), dtype=np.int64)
    i2 = np.zeros((N, 16), dtype=np.int64)
    code = {"e": 1, "w": 2, "h": 3, "t": 4, "c": 5}
    op_of = np.zeros(N, dtype=np.int64)
    blk = np.zeros(N, dtype=np.int64)
    for n in range(len(plan.last)):
        first = plan.last[n - 1] + 1 if n else 0
        op_of[first:plan.last[n] + 1] = n
        blk[first:plan.last[n] + 1] = np.arange(plan.last[n] + 1 - first)
    depth = np.zeros(len(plan.last), dtype=np.int64)
    for c in range(N):
        for w, s_ in enumerate(plan.src[c]):
            if s_ is None:
                continue
            kind[c, w] = code[s_[0]]
            if s_[0] == "h":
                i1[c, w] = plan.last[s_[1]]
                i2[c, w] = s_[2]
                depth[op_of[c]] = max(depth[op_of[c]], depth[s_[1]] + 1)
            elif s_[0] == "t":
                i1[c, w] = plan.tdig[s_[1]][s_[2] // 16]
                i2[c, w] = s_[2] % 16
            else:
                i1[c, w], i2[c, w] = s_[1], s_[2]
    key = depth[op_of] * 64 + blk
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cuts = np.flatnonzero(np.diff(ks)) + 1
    waves = np.split(order, cuts)
    swq = np.array([sw[0] if sw is not None else -1 for sw in plan.swap], dtype=np.int64)
    swb = np.array([sw[1] if sw is not None else 0 for sw in plan.swap], dtype=np.int64)
    plan._wv = (kind, i1, i2, waves, swq, swb)
    return plan._wv


def compress_all(plan, msgs, tout, qs, with_trace=True):
    """Values of every op in dependency waves (vectorized), then the G trace of all compressions at
    once.  tout: the transcript chip's output words (its compressions x 16); qs: query positions."""
    N = plan.N
    kind, i1, i2, waves, swq, swb = _waves(plan)
    lit = np.zeros((N, 16), dtype=np.int64)
    for k in (1, 2, 5):                         # message values, grouped by message
        r, c = np.nonzero(kind == k)
        if not len(r):
            continue
        ms = i1[r, c]
        o = np.argsort(ms, kind="stable")
        r, c, ms = r[o], c[o], ms[o]
        keys, starts = np.unique(ms, return_index=True)
        for m, rr, cc in zip(keys, np.split(r, starts[1:]), np.split(c, starts[1:])):
            if k == 1:
                flat = np.asarray(msgs[m], dtype=np.int64).reshape(-1) % P
            else:
                flat = np.frombuffer(bytes(msgs[m]) + bytes((-len(msgs[m])) % 4), dtype="<u4").astype(np.int64)
            lit[rr, cc] = flat[i2[rr, cc]]
    sel = kind == 4
    lit[sel] = tout[i1[sel], i2[sel]]
    sw = np.where(swq >= 0, (np.asarray(qs, dtype=np.int64)[np.maximum(swq, 0)] >> swb) & 1, 0)
    out = np.zeros((N, 16), dtype=np.int64)
    blocks = np.zeros((N, 16), dtype=np.int64)
    cv = np.zeros((N, 8), dtype=np.int64)
    hk = kind == 3
    for wv in waves:
        b = lit[wv].copy()
        h = hk[wv]
        b[h] = out[i1[wv][h], i2[wv][h]]
        s_ = sw[wv] == 1
        b[s_] = np.concatenate([b[s_][:, 8:], b[s_][:, :8]], axis=1)
        blocks[wv] = b
        cs = plan.cvs[wv]
        cv[wv] = np.where((cs < 0)[:, None], R.IV[None, :], out[np.maximum(cs, 0), :8])
        out[wv] = R.compress(cv[wv], b, 0, plan.blen[wv], plan.flg[wv])
    trace = [] if with_trace else None
    out = R.compress(cv, blocks, 0, plan.blen, plan.flg, trace)
    v8 = out[:, 8:] ^ cv
    final = np.concatenate([out[:, :8] ^ v8, v8], axis=1)
    return cv, blocks, trace, final, out, sw


def witness(plan, tplan, msgs, WT, compressions=True):
    """WT: the transcript chip's witness (the query words are its output words).  compressions=False:
    no G/IN/OUT witness (a chunked prover builds them per range from W["cv"], W["blocks"],
    W["final"], W["sw"])."""
    to = WT["outw"] if "outw" in WT else sum(WT["out"][f"o{j}"] << (8 * j) for j in range(4)).reshape(-1, 16)
    qs = query_positions(plan, tplan, to)
    cv, blocks, trace, final, outw, sw = compress_all(plan, msgs, to, qs, with_trace=compressions)
    if compressions:
        Np = 1 << _nb(plan.N)
        words = np.zeros((Np, 32), dtype=np.int64)
        words[:plan.N] = B.in_words(cv, blocks, 0, plan.blen, plan.flg)
        swp = np.zeros(Np, dtype=np.int64)
        swp[:plan.N] = sw
        W = dict(g=T.g_witness(trace, plan.N), out=T.out_witness(plan, cv, final))
        W["inp"] = {f"b{j}": b for j, b in enumerate(_bytes(words.reshape(-1)))}
        W["inp"]["sw"] = swp
    else:
        W = dict(cv=cv, blocks=blocks, final=final, sw=sw, qs=qs)
    # elements, words
    flat = {}
    ev = []
    for (i, k) in sorted(plan.mel):
        if i not in flat:
            flat[i] = np.asarray(msgs[i], dtype=np.int64).reshape(-1) % P
        ev.append(flat[i][k])
    W["elem"] = T.canon_witness(_pad(np.array(ev, dtype=np.int64)))
    wv = [int.from_bytes(bytes(msgs[i][4 * j:4 * j + 4]), "little") for (i, j) in sorted(plan.mwd)]
    W["word"] = {f"b{j}": b for j, b in enumerate(_bytes(_pad(np.array(wv, dtype=np.int64))))}
    # queries
    lo = np.zeros(1 << max(2, _nb(plan.Q)), dtype=np.int64)
    lo[:plan.Q] = query_words(plan, tplan, to)
    W["query"] = {f"b{j}": b for j, b in enumerate(_bytes(lo))}
    for i in range(32):
        W["query"][f"t{i}"] = (lo >> i) & 1
    # caps and roots
    mc = np.zeros(len(plan.caprows), dtype=np.int64)
    ridx = {(m, e, w): r for r, (m, e, w, _) in enumerate(plan.caprows)}
    capv = np.array([int.from_bytes(bytes(msgs[m][32 * e + 4 * w:32 * e + 4 * w + 4]), "little")
                     for m, e, w, _ in plan.caprows], dtype=np.int64)
    rb, rv = [], []
    for n, m, qi, sh in plan.log.roots:
        e = int(qs[qi]) >> sh
        for w in range(8):
            mc[ridx[(m, e, w)]] += 1
            rb.append(outw[plan.last[n], w])
            rv.append(e)
    W["cap"] = {f"b{j}": b for j, b in enumerate(_bytes(_pad(capv)))}
    for d, pos, bits in plan.lay.grinds:
        for w in range(2):
            mc[ridx[(pos, 0, w)]] += 1
    W["cap"]["mc"] = _pad(mc)
    W["root"] = {f"b{j}": b for j, b in enumerate(_bytes(_pad(np.array(rb, dtype=np.int64))))}
    W["root"]["v"] = _pad(np.array(rv, dtype=np.int64))
    gw = [outw[c, w] for c, _ in plan.grinds for w in range(2)]
    W["grind"] = {f"b{j}": b for j, b in enumerate(_bytes(_pad(np.array(gw, dtype=np.int64))))}
    return W


def grind_factors(plan):
    """Per grind row (check, word w): 2^(8 - a_j) for the allowed bits a_j of byte j."""
    out = []
    for _, bits in plan.grinds:
        t = 64 - bits
        for w in range(2):
            out.append([1 << (8 - min(8, max(0, t - 32 * w - 8 * j))) for j in range(4)])
    return out


def _pad(a):
    out = np.zeros(1 << max(2, _nb(len(a))), dtype=np.int64)
    out[:len(a)] = a
    return out


def table_lookups(W):
    lks = B.exprs(W["g"], inputs_checked=False)[1]
    o = W["out"]
    lks += [(B.XOR_TAG, [o[f"u{j}"], o[f"v{j}"], o[f"o{j}"]]) for j in range(4)]
    lks += T.canon_lookups(W["elem"])
    lks += [(8, [W["word"][f"b{j}"]]) for j in range(4)]
    return lks


def grind_lookups(plan, W):
    f = np.array(grind_factors(plan), dtype=np.int64).reshape(-1, 4)
    n = len(W["grind"]["b0"])
    F_ = np.ones((n, 4), dtype=np.int64)
    F_[:len(f)] = f
    return [(8, [W["grind"][f"b{j}"] * F_[:, j]]) for j in range(4)]


# ------------------------------------------------------------------ domains
def in_domain(plan, data=None, name="mrkin", c0=0):
    N, Np = plan.N, 1 << _nb(plan.N)
    LI = 5
    d = dm.Domain(name, LI + _nb(N), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((Np, 32, 16), dtype=np.int64)
    # 0 ischain 1 isfix 2 iszero 3 isrd 4 src 5..8 pb 9..11 tuple A 12..14 tuple B 15 wmul
    if on:
        ch = plan.cvs >= 0
        A[:N, :8, 15] = 2
        A[:N, :8, 0] = ch[:, None]
        A[:N, :8, 4] = np.where(ch, plan.cvs, 0)[:, None]
        A[:N, :8, 1] = ~ch[:, None]
        ivb = np.stack(_bytes(R.IV), axis=1)                       # (8, 4)
        A[:N, :8, 5:9] = np.where(ch[:, None, None], 0, ivb[None])
        A[:N, 8:16, 1] = 1
        A[:N, 8:16, 15] = 1
        w8 = np.zeros((N, 8), dtype=np.int64)
        w8[:, :4] = R.IV[:4]
        w8[:, 6], w8[:, 7] = plan.blen, plan.flg
        A[:N, 8:16, 5:9] = np.stack(_bytes(w8), axis=2)
        A[:N, 16:, 15] = 7
        kind, i1, i2, _, swq, _ = _waves(plan)
        tag = np.array([0, MEL_TAG, MWD_TAG, MOUTW_TAG, T.OUTW_TAG, CAPW_TAG], dtype=np.int64)[kind]
        A[:N, 16:, 2] = kind == 0
        A[:N, 16:, 3] = kind != 0
        A[:N, 16:, 9], A[:N, 16:, 10], A[:N, 16:, 11] = tag, i1, i2
        rot = (np.arange(16) + 8) % 16
        sw = (swq >= 0)[:, None]
        A[:N, 16:, 12] = np.where(sw, tag[:, rot], tag)
        A[:N, 16:, 13] = np.where(sw, i1[:, rot], i1)
        A[:N, 16:, 14] = np.where(sw, i2[:, rot], i2)
    col = lambda nm, i: pub(nm, A[:, :, i].reshape(-1) if on else None)
    isch, isfix, isz, isrd, srcc = (col(nm, i) for i, nm in enumerate(("ischain", "isfix", "iszero", "isrd", "src")))
    pbc = [col(f"pb{j}", 5 + j) for j in range(4)]
    ta, aa, ba, tb, ab, bb = (col(nm, 9 + i) for i, nm in enumerate(("ta", "aa", "ba", "tb", "ab", "bb")))
    wm = col("wmul", 15)
    act = (np.arange(Np) < N).astype(np.int64)
    ca = pub("cact", act, ROW, LI)
    cid = pub("cid", c0 + np.arange(Np), ROW, LI)
    kk = pub("k", np.arange(32), COL, LI)
    isw = np.zeros(Np, dtype=np.int64)
    qid = np.zeros(Np, dtype=np.int64)
    qb = np.zeros(Np, dtype=np.int64)
    if on:
        _, _, _, _, swq, swb = _waves(plan)
        isw[:N], qid[:N], qb[:N] = swq >= 0, np.maximum(swq, 0), swb
    iswc, qidc, qbc = pub("isswap", isw, ROW, LI), pub("qid", qid, ROW, LI), pub("qb", qb, ROW, LI)
    first = pub("first", (np.arange(32) == 0).astype(np.int64), COL, LI)
    sw = d.col("sw", _dev(data["sw"]) if on else None, ROW, LI)
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    for j in range(4):
        d.zero(isfix * (bs[j] - pbc[j]))
        d.zero(isz * bs[j])
    d.lookup(MOUTW_TAG, srcc, kk, *bs, num=isch * ca, dynamic=True)
    d.lookup(ta + sw * (tb - ta), aa + sw * (ab - aa), ba + sw * (bb - ba), *bs, num=isrd * ca, dynamic=True)
    d.lookup(QBIT_TAG, qidc, qbc, sw, num=iswc * first * ca, dynamic=True)
    isblk = isz + isrd
    local = isblk * (256 + kk - 16) + (1 - isblk) * 16 * kk
    d.lookup(MMEMC_TAG, cid, local, *bs, num=-wm * ca)
    return d


def elem_domain(plan, data=None, name="mrkelem", mval=None):
    keys = sorted(plan.mel)
    size = 1 << max(2, _nb(len(keys)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    if on:
        A[:len(keys)] = [(i, k, plan.mel[(i, k)]) for i, k in keys]
    bs = T.canon_cols(d, data)
    d.lookup(MEL_TAG, pub("msg", A[:, 0]), pub("k", A[:, 1]), *bs, num=-pub("mult", A[:, 2]))
    if mval is not None:
        mv = np.zeros(size, dtype=np.int64)
        if on:
            if hasattr(mval, "get_many") and len(keys):
                ka = np.array(keys, dtype=np.int64).reshape(-1, 2)
                mv[:len(keys)] = mval.get_many(ka[:, 0], ka[:, 1])
            else:
                mv[:len(keys)] = [mval.get(k_, 0) for k_ in keys]
        d.lookup(T.MVAL_TAG, pub("msg", A[:, 0]), pub("k", A[:, 1]), T.value(bs), num=-pub("mv", mv))
    return d


def word_domain(plan, data=None, name="mrkword"):
    keys = sorted(plan.mwd)
    size = 1 << max(2, _nb(len(keys)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    if on:
        A[:len(keys)] = [(i, j, plan.mwd[(i, j)]) for i, j in keys]
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    for b in bs:
        d.lookup(8, b)
    d.lookup(MWD_TAG, pub("msg", A[:, 0]), pub("j", A[:, 1]), *bs, num=-pub("mult", A[:, 2]))
    return d


def query_domain(plan, tplan, data=None, name="mrkquery"):
    size = 1 << max(2, _nb(plan.Q))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    cid = np.zeros(size, dtype=np.int64)
    wi = np.zeros(size, dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    nb = plan.nbits
    qbm = np.zeros((size, nb), dtype=np.int64)
    qsm = np.zeros((size, nb + 1), dtype=np.int64)
    if on:
        for qi in range(plan.Q):
            w = 2 * qi
            cid[qi], wi[qi], act[qi] = tplan.dig[plan.qdigest][w // 16], w % 16, 1
        for (qi, b), m in plan.qbit.items():
            qbm[qi, b] = m
        for (qi, s), m in plan.qsh.items():
            qsm[qi, s] = m
    col = lambda nm: d.col(nm, _dev(data[nm]) if on else None)
    bs = [col(f"b{j}") for j in range(4)]
    t = [col(f"t{i}") for i in range(32)]
    d.lookup(T.OUTW_TAG, pub("cid", cid), pub("w", wi), *bs, num=pub("act", act), dynamic=True)
    for i in range(32):
        d.zero(t[i] * (1 - t[i]))
    for j in range(4):
        d.zero(bs[j] - sum(t[8 * j + i] * (1 << i) for i in range(8)))
    qi = pub("qi", np.arange(size))
    for b in range(nb):
        d.lookup(QBIT_TAG, qi, b, t[b], num=-pub(f"qbm{b}", qbm[:, b]))
    for s in range(nb + 1):
        v = sum(t[i] * (1 << (i - s)) for i in range(s, nb)) if s < nb else 0
        d.lookup(QSH_TAG, qi, s, v, num=-pub(f"qsm{s}", qsm[:, s]))
    return d


def cap_domain(plan, data=None, name="mrkcap"):
    rows = plan.caprows
    size = 1 << max(2, _nb(len(rows)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 7), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        A[:len(rows)] = [(m, e, w, *ps) for m, e, w, ps in rows]
        act[:len(rows)] = 1
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    mc = d.col("mc", _dev(data["mc"]) if on else None)
    ac = pub("act", act)
    for j in range(4):
        d.lookup(T.STREAM_TAG, pub(f"pos{j}", A[:, 3 + j]), bs[j], num=ac, dynamic=True)
    d.lookup(CAPW_TAG, pub("msg", A[:, 0]), pub("ew", 8 * A[:, 1] + A[:, 2]), *bs, num=-mc)
    return d


def root_domain(plan, data=None, name="mrkroot"):
    rows = [(plan.last[n], w, m, qi, sh) for n, m, qi, sh in plan.log.roots for w in range(8)]
    size = 1 << max(2, _nb(len(rows)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 5), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on:
        A[:len(rows)] = rows
        act[:len(rows)] = 1
    c, w, m, qi, sh = (pub(nm, A[:, i]) for i, nm in enumerate(("c", "w", "msg", "qi", "sh")))
    ac = pub("act", act)
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    v = d.col("v", _dev(data["v"]) if on else None)
    d.lookup(MOUTW_TAG, c, w, *bs, num=ac, dynamic=True)
    d.lookup(QSH_TAG, qi, sh, v, num=ac, dynamic=True)
    d.lookup(CAPW_TAG, m, 8 * v + w, *bs, num=ac, dynamic=True)
    return d


def grind_domain(plan, data=None, name="mrkgrind"):
    rows = [(c, w) for c, _ in plan.grinds for w in range(2)]
    size = 1 << max(2, _nb(len(rows)))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 2), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    Fc = np.ones((size, 4), dtype=np.int64)
    if on and rows:
        A[:len(rows)] = rows
        act[:len(rows)] = 1
        Fc[:len(rows)] = grind_factors(plan)
    bs = [d.col(f"b{j}", _dev(data[f"b{j}"]) if on else None) for j in range(4)]
    d.lookup(MOUTW_TAG, pub("c", A[:, 0]), pub("w", A[:, 1]), *bs, num=pub("act", act), dynamic=True)
    for j in range(4):
        d.lookup(8, bs[j] * pub(f"f{j}", Fc[:, j]))
    return d


# ------------------------------------------------------------------ layer 1 (transcript + Merkle)
def plans(lay, extra_qbit=None):
    mp = MPlan(lay, extra_qbit)
    return T.Plan(lay, mp.extra_out, mp.extra_stream), mp


def layer_witness(tp, mp, msgs):
    WT = T.witness(tp, msgs)
    WM = witness(mp, tp, msgs, WT)
    WT["table"] = T.table_mult(T.table_lookups(WT) + table_lookups(WM) + grind_lookups(mp, WM), T.NT)
    return WT, WM


def layer_domains(tp, mp, msgs, chals, W=None, mval=None):
    """chals None: the challenges are read by the algebra chip; mval: its reads of message elements."""
    WT, WM = W if W is not None else (None, None)
    on = W is not None
    g = lambda k: WM[k] if on else None
    return T.domains(tp, msgs, chals, WT, mval=mval) + [
        T.g_domain(mp.N, g("g"), "mrkg", mem=MMEMC_TAG), in_domain(mp, g("inp")),
        T.out_domain(mp, g("out"), "mrkout", mem=MMEMC_TAG, out=MOUTW_TAG), elem_domain(mp, g("elem"), mval=mval),
        word_domain(mp, g("word")), query_domain(mp, tp, g("query")), cap_domain(mp, g("cap")),
        root_domain(mp, g("root")), grind_domain(mp, g("grind"))]
