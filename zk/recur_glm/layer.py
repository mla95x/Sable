"""A layer-1 proof: the chips' domains (trxchip, mrkchip, algchip) with their columns committed by the
global PCS (gpcs), so the verifier checks every column claim against a commitment.

Columns by role:
  witness   committed per domain (unit "<domain>.w") before the LogUp challenges are drawn
  fixed     the circuit's structure (ids, multiplicities, flags): committed once per circuit shape in
            units "<domain>.f"; their caps are the layer-1 verification key, which the verifier
            compares with the caps in the proof
  statement public columns that depend on the statement (statement bits, the constant transcript
            bytes, which hold the statement hashes and the salt): the verifier evaluates them itself
After the domain proofs, every claim on a witness or fixed column is opened (gpcs.open), and one
BaseFold proof (gpcs.finish) covers all units."""
import math
import os
import numpy as np
import torch
from ..field import P, Ext
from ..fe import fe
from .. import domain as dm, gpcs
from ..gkr import NBETA
from ..sumcheck import FULL, ROW, COL
from .alg import tracing

# public columns that depend on the statement: (domain name, column name)
STATEMENT_COLS = {("algsrc", f"sv{j}") for j in range(4)}
STATEMENT_DOMAINS = {"algsel", "trxpub", "p2pub"}   # domains whose public columns are all statement data
D = 4
# the fixed units share one merged tree per class, and so do the witness units (a query opens one path per
# class and set instead of one per unit); ZK_LAYER_MERGE=0: a tree per unit
MERGE = bool(int(os.environ.get("ZK_LAYER_MERGE", "1")))
# a domain's committed columns of one length are stacked into columns of at most 2^CMAX (block j at offset
# j 2^c0, zero blocks up to a power of two), so a query opens one column instead of each: a claim f_j(pt) is a claim
# on the stack at (pt, bits of j); ZK_LAYER_STACK=0: a column each
STACK = bool(int(os.environ.get("ZK_LAYER_STACK", "1")))
# proof of work before the LogUp challenges: a layer's single LogUp identity has up to D ~ 2^33.4 distinct tuples
# (layer 1, Qwen3-32B at 16K), so tuple compression costs 2 D / |Fq| ~ 2^-89.6 per attempt; 14 bits bring it to
# 103.6, above the 103.4 bits of the commitment's queries (the main proof grinds 11 bits for D <= 2^30 + 2^26).  The
# commitments are analysed in the unique-decoding regime (docs/zk/commitment-unique-decoding.md), so no list factor.
# GLM (docs/zk/commitment-unique-decoding.md): the 45-layer 16K layer 1 projects to D ~ 2^34.8, which 14 bits
# leave at 102.15; 16 bits allow D <= 2^35.50 at 103.45, and check_logup() asserts the bound with this layer's own D
LOGUP_GRIND = int(os.environ.get("ZK_LOGUP_GRIND", "16"))
LOGUP_TARGET = 103.45          # bits: the commitment's query term with its 30-bit proof of work (unique decoding)
# log2 |F_q|, q = p^4 (KoalaBear p = 2^31 - 2^24 + 1), exact (123.95474...; the rounded 123.955 would make the
# threshold 103.45 hold only to 103.4497 bits; docs/zk/setup-checks.md)
LOG2_FQ = 4 * math.log2(P)


def pow_bits(g):
    """The worth in bits of a g-bit proof of work on one Poseidon2 element (uniform in [0, p)): the g low bits are
    zero with probability ceil(p / 2^g) / p <= 2^-g (1 + (2^g - 1) / p); 16 bits are worth 15.99996."""
    assert 0 <= g <= 24, "a proof of work reads the 24 low bits of one element (p2rec.CH)"
    return g - math.log2(1 + ((1 << g) - 1) / P)
LABEL_VERSION = 2                  # 2: node identifiers (n mod 2^30, n >> 30) in the algebra chip (split identifiers)


def logup_terms(doms):
    """D of the layer's single LogUp identity: every lookup row of every domain (K blocks of 2^n rows per lookup,
    table sides and dynamic lookups included), an upper bound on its distinct tuples."""
    return sum(len(d.lookups) * (int(d.K) << int(d.n)) for d in doms)


def check_logup(doms, grind=None, log=None):
    """Tuple compression costs 2 D / |F_q| per attempt before the proof of work: assert
    log2 |F_q| - 1 - log2 D + pow_bits(grind) >= LOGUP_TARGET (D1), with the exact constants.  Prover and verifier
    both call it (D is public: the domains' shapes and lookups).  Returns (D, bits); log (setup): one line with D."""
    g = LOGUP_GRIND if grind is None else grind
    n = logup_terms(doms)
    bits = LOG2_FQ - 1 - math.log2(max(n, 1)) + pow_bits(g)
    if log is not None:
        log(f"[logup] D = {n:,} = 2^{math.log2(max(n, 1)):.4f} terms, {g}-bit grinding (worth {pow_bits(g):.5f}): "
            f"{bits:.4f} bits (target {LOGUP_TARGET})")
    if bits < LOGUP_TARGET:
        raise ValueError(f"layer: LogUp with D = 2^{math.log2(max(n, 1)):.2f} terms and {g}-bit grinding gives "
                         f"{bits:.2f} bits < {LOGUP_TARGET}")
    return n, bits


def label(base, ranks=1, **pcs_args):
    """The transcript label of a layer: its role and its soundness parameters, so that every challenge depends on
    them (every soundness parameter is bound into the transcript).  The label sets the sponge's initial state: a
    proof made with other parameters has other challenges, and the next layer's recorded verifier holds that state as
    a constant of its circuit, which the published key fixes.  ranks (GLM: a layer proved by R ranks has R transcript
    forks and its own verification key) is part of the proof's format and is bound too."""
    bad = set(pcs_args) - {"queries", "grind", "cmax"}
    if bad:                                 # every PCS parameter must enter the label
        raise ValueError(f"layer.label: parameters {sorted(bad)} not bound")
    q = int(pcs_args.get("queries", gpcs.QUERIES))
    g = int(pcs_args.get("grind", gpcs.GRIND))
    c = int(pcs_args.get("cmax", gpcs.CMAX))
    return base + b"|v%d|r1|q%d|g%d|c%d-%d|nl%d|f%d|cap%d|lg%d|nb%d|m%d|s%d|rk%d" % (
        LABEL_VERSION, q, g, gpcs.CMIN, c, gpcs.NLOW, gpcs.FLOG, gpcs.CAPLOG, LOGUP_GRIND, NBETA, MERGE, STACK,
        int(ranks))


def _role(dom, col):
    if col.role != "public":
        return "w"
    base = dom.name.split("#")[0]
    return "s" if base in STATEMENT_DOMAINS or (base, col.name) in STATEMENT_COLS else "f"


def _gpu(t):
    if isinstance(t, np.ndarray):              # host or memory-mapped column data (int32, or narrower: trxchip._narrow)
        g = torch.from_numpy(np.ascontiguousarray(t)).cuda(non_blocking=True)
        return g if g.dtype == torch.int32 else g.to(torch.int32)
    return t.cuda(non_blocking=True) if t is not None and not t.is_cuda else t


class _OnGPU:
    """Column data of a domain on the GPU for the duration of a block (host data stays the copy)."""

    def __init__(self, dom):
        self.dom = dom

    def __enter__(self):
        self.host = [c.data for c in self.dom.cols]
        for c in self.dom.cols:
            c.data = _gpu(c.data)
        return self.dom

    def __exit__(self, *a):
        for c, h in zip(self.dom.cols, self.host):
            c.data = h


def _len(dom, col):
    if col.kind == FULL:
        return dom.n
    return dom.n - col.c if col.kind == ROW else col.c


def assign(doms, ranks):
    """The rank of each domain for a layer proved by `ranks` cards (prove's ranks): the domains by cost (cells,
    columns << n) in turn to the least loaded rank; deterministic from the domains' shapes, so the verifier
    recomputes it."""
    if ranks <= 1:
        return [0] * len(doms)
    cost = [len(d.cols) << d.n for d in doms]
    load = [0] * ranks
    out = [0] * len(doms)
    for i in sorted(range(len(doms)), key=lambda i: (-cost[i], i)):
        r = min(range(ranks), key=lambda r: (load[r], r))
        out[i] = r
        load[r] += cost[i]
    return out


def units(doms, rank_of=None):
    """{unit: [(item, K, c)]} for the witness and fixed units, and item -> (domain index, column), or for
    a stack (domain index, [columns], c0).  rank_of (assign): the commit order is the fixed units by rank,
    then the witness units by rank."""
    out, where = {}, {}
    for i, d in enumerate(doms):
        grp = {}
        for col in d.cols:
            r = _role(d, col)
            if r != "s":
                grp.setdefault((r, _len(d, col)), []).append(col)
        for (r, c0), cols in grp.items():
            u = f"{d.name}.{r}"
            per = 1 << max(0, gpcs.CMAX - c0)          # columns per stack (a stack is at most 2^CMAX)
            if STACK and len(cols) > 1 and per > 1:
                for s0 in range(0, len(cols), per):
                    part = cols[s0:s0 + per]
                    item = f"{d.name}.{r}#{c0}.{s0 // per}"
                    out.setdefault(u, []).append((item, 1, c0 + (len(part) - 1).bit_length()))
                    where[item] = (i, part, c0)
                continue
            for col in cols:
                item = f"{d.name}.{col.name}"
                out.setdefault(u, []).append((item, 1, c0))
                where[item] = (i, col)
    if MERGE:                                  # commit order: the fixed units, then the witness units
        if rank_of is not None:                # ... each by rank
            dom_of = {d.name: i for i, d in enumerate(doms)}
            rk = lambda u: rank_of[dom_of[u.rsplit(".", 1)[0]]]
            out = {u: out[u] for u in sorted(out, key=lambda u: (not u.endswith(".f"), rk(u)))}
        else:
            out = {u: out[u] for u in sorted(out, key=lambda u: not u.endswith(".f"))}
    return out, where


def _unit_rank(doms, rank_of):
    """unit name -> rank (rank_of: assign's)."""
    dom_of = {d.name: i for i, d in enumerate(doms)}
    return lambda u: rank_of[dom_of[u.rsplit(".", 1)[0]]]


def _declare(pc, us, rk=None):
    """Declare the units (and their merge sets: per rank with rk, unit -> rank); returns the fixed units in
    commit order."""
    for u, it in us.items():
        pc.declare(u, it)
    fx = [u for u in us if u.endswith(".f")]
    if MERGE:
        for names in (fx, [u for u in us if not u.endswith(".f")]):
            groups = [names] if rk is None else [[u for u in names if rk(u) == r] for r in sorted({rk(u) for u in names})]
            for g in groups:
                if len(g) > 1:
                    pc.merge(g)
    return fx


def _pin_vk(tv, got, msgs=None):
    """While this verifier is recorded (the next layer's circuit, p2rec): its fixed caps pinned to the values of
    the verification key (p2rec.pin_caps), so the next layer's circuit holds them as constants.  The comparison
    with vk below is Python, outside the trace: without the pins the verified layer's fixed caps would be free
    witness words of the next layer, and a prover could substitute any circuit with a matching key of its
    own."""
    from . import p2rec
    if not isinstance(tv, p2rec.P2RecTranscript):
        return

    def flat(x):
        if isinstance(x, (bytes, bytearray)):
            yield bytes(x)
        elif isinstance(x, dict):
            for v in x.values():
                yield from flat(v)
        else:
            for v in x:
                yield from flat(v)
    caps = list(flat(got))
    idx = None
    if msgs is not None:                      # by message index (equal cap bytes in two messages)
        idx = list(flat_i(msgs))
        assert len(idx) == len(caps)
    p2rec.pin_caps(caps, idx)


def flat_i(x):
    """_vk_msgs's indices in the order _pin_vk flattens _vk's caps."""
    if isinstance(x, int):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from flat_i(v)
    else:
        for v in x:
            yield from flat_i(v)


def _vk_msgs(pc, fx, rk=None):
    """The global message indices of _vk's caps (recorded verifier), in the same structure."""
    if MERGE and fx and rk is not None:
        last = {}
        for u in fx:
            last[rk(u)] = u
        return {"fixed": [pc.set_cap_msgs(last[r]) for r in sorted(last)]}
    return {"fixed": pc.set_cap_msgs(fx[-1])} if MERGE and fx else {u: pc.cap_msgs(u) for u in fx}


def _vk(pc, fx, rk=None):
    if MERGE and fx and rk is not None:        # one fixed set per rank: its cap, by rank
        last = {}
        for u in fx:
            last[rk(u)] = u
        return {"fixed": [pc.set_cap_bytes(last[r]) for r in sorted(last)]}
    return {"fixed": pc.set_cap_bytes(fx[-1])} if MERGE and fx else {u: pc.cap_bytes(u) for u in fx}


def _tensors(us, where):
    """Per unit: its column data (host or device) as (1, length) tensors; a stack as (its columns' data,
    c0, total variables), assembled on the device by _unit_gpu."""
    out = {}
    for u, it in us.items():
        out[u] = {}
        for item, _, c in it:
            w = where[item]
            out[u][item] = w[1].data.reshape(1, -1) if len(w) == 2 else ([col.data for col in w[1]], w[2], c)
    return out


def _stack(datas, c0, c):
    g = torch.zeros(1 << c, dtype=torch.int32, device="cuda")
    for j, x in enumerate(datas):
        x = _gpu(x).reshape(-1)
        assert x.numel() == 1 << c0, (x.numel(), c0)
        g[j << c0:(j + 1) << c0] = x
    return g.reshape(1, -1)


def _unit_gpu(t):
    return {k: (_stack(*v) if isinstance(v, tuple) else _gpu(v)).contiguous() for k, v in t.items()}


def _canon(a):
    """a as canonical int64, without a copy when it already is (a recorded verifier keeps the provenance of
    views: a copy would be linked to its nodes by value, which is ambiguous when values repeat)."""
    a = np.asarray(a, dtype=np.int64)
    return a if a.size == 0 or (a.min() >= 0 and a.max() < P) else a % P


def _claims(doms, claims, where, us):
    """Per unit: gpcs claims (item, point, {0: 1}, value) from the domains' column claims."""
    one = np.array([1] + [0] * (D - 1), dtype=np.int64)
    out = {u: [] for u in us}
    for u, it in us.items():
        for item, _, c in it:
            w = where[item]
            cols = [w[1]] if len(w) == 2 else w[1]
            for j, col in enumerate(cols):
                pt, v = claims[w[0]][col.name]
                pt = _canon(pt)
                if col.kind == COL:
                    pt = pt[:, :col.c]
                if len(w) == 3:                  # the stack at (pt, bits of j)
                    kb = c - w[2]
                    bits = np.zeros((D, kb), dtype=np.int64)
                    bits[0] = [(j >> b) & 1 for b in range(kb)]
                    pt = np.concatenate([pt, bits], axis=1)
                assert pt.shape[1] == c, (item, pt.shape, c)
                out[u].append((item, pt, {0: one}, _canon(np.asarray(v, dtype=np.int64)[:, 0])))
    return out


def setup(doms, ranks=1, writer_check=True, stmt=None, **pcs_args):
    """The verification key: the caps of the fixed units (doms: the prover's domains, any witness); ranks:
    prove's (one fixed set per rank).  First refuses a circuit whose LogUp memories have an identifier with two live
    writers (writers.check).  writer_check=False: only the BLAKE3 layer-1 tests (trxchip's draw writer,
    docs/zk/setup-checks.md); there is no setting that skips the check.  stmt: the statement columns'
    declaration (writers.status_of): layer 1, stmtmap.StatementMap.support(); outer layers, their statement spec;
    without it every statement column is unknown to the check."""
    from ..transcript import Transcript
    from . import writers
    writers.LAST[:] = [None, None]          # a kept key records the digest of this setup's check (outer_cached._setup)
    if writer_check:
        writers.check(doms, stmt=stmt, log=lambda m: print(m, flush=True))
    ro = assign(doms, ranks) if ranks > 1 else None
    rk = _unit_rank(doms, ro) if ro is not None else None
    us, where = units(doms, ro)
    fx = {u: it for u, it in us.items() if u.endswith(".f")}
    check_logup(doms, log=lambda m: print(m, flush=True))
    pc = gpcs.GPCS(Transcript(b"layer1-setup", D), True, **pcs_args)
    names = _declare(pc, fx, rk)
    tens = _tensors(fx, where)
    for u in fx:
        pc.commit(u, _unit_gpu(tens[u]))
    return _vk(pc, names, rk)


ROLES = (b"layer1", b"outer")       # the pipeline's layer roles: their transcripts must be labelled by label()


def _check_label(tr, pcs_args, ranks=1):
    """A transcript labelled by label() must carry the parameters this call uses (a label built from the defaults
    while proving with other parameters is refused), and a layer role's transcript must be labelled by label() (a
    proof made under the bare role would fail verification under label(); refused here at the call instead of as a
    failed check later).  Also called by layerdist.prove."""
    lab = getattr(tr, "label", b"")
    base = lab.split(b"|v", 1)[0]
    if b"|v" not in lab:
        if base in ROLES:
            raise ValueError(f"layer: transcript label {lab!r} is a bare layer role: use layer.label()")
        return
    if lab != label(base, ranks=ranks, **pcs_args):
        raise ValueError(f"layer: transcript label {lab!r} does not match the parameters {pcs_args}")


def prove(tr, doms, after_commit=None, pub=None, aux=None, ranks=1, **pcs_args):
    """after_commit: a callback run between the commitments and the domain proofs (tests: a prover
    that changes its witness after committing); pub: the public input, (m, 4) field elements, sent
    first (binding it before any challenge); aux = (H, A): with pub, a digest of pub is drawn right after it
    (two challenges, which depend on pub alone), then H is sent, two more challenges drawn and A follows
    unabsorbed (zk/recur/stmtmap.py: layer 1's statement hints)."""
    _check_label(tr, pcs_args, ranks)
    if pub is not None:
        tr.send(np.asarray(pub, dtype=np.int64).reshape(-1, D))
        if aux is not None:
            H, A = aux
            tr.challenge(2)
            tr.send(np.asarray(H, dtype=np.int64).reshape(-1, D))
            tr.challenge(2)
            tr.record(np.asarray(A, dtype=np.int64))
    import os
    import time
    T = {} if os.environ.get("ZK_LAYERLOG") else None

    def lap(k, t0):
        if T is not None:
            torch.cuda.synchronize()
            T[k] = T.get(k, 0.0) + time.time() - t0
    ro = assign(doms, ranks) if ranks > 1 else None      # ranks: per-rank merge sets and transcript forks
    rk = _unit_rank(doms, ro) if ro is not None else None
    us, where = units(doms, ro)
    tens = _tensors(us, where)
    pc = gpcs.GPCS(tr, True, **pcs_args)
    _declare(pc, us, rk)
    t0 = time.time()
    for u in us:
        pc.commit(u, _unit_gpu(tens[u]))
    lap("commit", t0)
    if after_commit is not None:
        after_commit()
    t0 = time.time()
    check_logup(doms)
    tr.grind_bytes(LOGUP_GRIND)
    Z, beta = tr.challenge(), tr.challenge(NBETA)
    lap("grind", t0)
    dt = {}

    def dprove(t, i):
        t0 = time.time()
        with _OnGPU(doms[i]):
            c = dm.prove(t, doms[i], Z, beta)
        if T is not None:
            torch.cuda.synchronize()
            b = doms[i].name.split("#")[0]
            dt[b] = dt.get(b, 0.0) + time.time() - t0
        return c
    if ro is None:
        claims = [dprove(tr, i) for i in range(len(doms))]
        if T is not None:
            T["domains"] = sum(dt.values())
        t0 = time.time()
        cl = _claims(doms, claims, where, us)
        for u in us:
            pc.open(u, cl[u], _unit_gpu(tens[u]))
        lap("open", t0)
    else:
        # each rank's domain proofs and the openings of its units on its own fork of the transcript (forked at
        # one state: independent), then joined in rank order
        claims = [None] * len(doms)
        labels = [rank_label(r) for r in range(ranks)]
        forks = [tr.fork(lb) for lb in labels]
        t1 = time.time()
        for r in range(ranks):
            pc.tr = forks[r]
            for i in range(len(doms)):
                if ro[i] == r:
                    claims[i] = dprove(forks[r], i)
            ur = {u: it for u, it in us.items() if rk(u) == r}
            cl = _claims(doms, claims, where, ur)
            for u in ur:
                pc.open(u, cl[u], _unit_gpu(tens[u]))
        pc.tr = tr
        tr.join(labels)
        if T is not None:
            T["domains"] = sum(dt.values())
        lap("open", t1)
    t0 = time.time()
    pc.finish(lambda: ((u, _unit_gpu(t)) for u, t in tens.items()))
    lap("finish", t0)
    if T is not None:
        print("    [layer prove] " + ", ".join(f"{k} {v:.1f}s" for k, v in T.items()), flush=True)
        top = sorted(dt.items(), key=lambda kv: -kv[1])[:12]
        print("    [layer prove] domains: " + ", ".join(f"{k} {v:.1f}s" for k, v in top), flush=True)


SEG_HOOK = [None]       # the verifier calls it per domain (zk/recur/segrec.py)


def rank_label(r):
    return b"lr%d" % r


def verify(tv, vdoms, vk, stmt_cols, pub=False, defer=False, aux=False, ranks=1, **pcs_args):
    """vdoms: the verifier's domains (no witness); vk: setup()'s caps; stmt_cols: {(domain, column):
    data} of the statement-dependent public columns, which the verifier computes from the statement,
    or (rows, k): the column is element k of the public input at rows, zero elsewhere (pub_map).
    pub: the proof starts with its public input (prove's pub).  Returns True, or with pub or defer
    (public input X or None, [(column, point, value)] of the statement-column claims, left unchecked
    with defer: the next layer passes them on for the final verifier to check against the statement).
    aux (prove's aux): returns (X, deferred, digest (4, 2), (H, challenges (4, 2), A))."""
    _check_label(tv, pcs_args, ranks)
    X = tv.send(None) if pub else None
    if aux:
        dg = tv.challenge(2)
        Hs = tv.send(None)
        ch = tv.challenge(2)
        A = tv.record(None)
    ro = assign(vdoms, ranks) if ranks > 1 else None
    rk = _unit_rank(vdoms, ro) if ro is not None else None
    us, where = units(vdoms, ro)
    pv = gpcs.GPCS(tv, False, **pcs_args)
    fx = _declare(pv, us, rk)
    for u in us:
        pv.commit(u)
        if u == (fx[-1] if fx else None):
            got = _vk(pv, fx, rk)
            _pin_vk(tv, got, _vk_msgs(pv, fx, rk) if getattr(tv, "cap_sent", None) else None)
            if got != vk:
                raise ValueError("layer: the fixed columns differ from the verification key")
    check_logup(vdoms)
    if not tv.verify_grind_bytes(LOGUP_GRIND):
        raise ValueError("layer: LogUp grinding")
    Z, beta = tv.challenge(), tv.challenge(NBETA)
    claims, roots = [None] * len(vdoms), []
    seq = [(None, i) for i in range(len(vdoms))] if ro is None else \
        [(r, i) for r in range(ranks) for i in range(len(vdoms)) if ro[i] == r]
    forks = {} if ro is None else {r: tv.fork(rank_label(r)) for r in range(ranks)}
    opened = set()
    for k, (r, i) in enumerate(seq):
        if SEG_HOOK[0] is not None:                # zk/recur/segrec.py: domains in groups of a segmented recording
            SEG_HOOK[0](k, len(vdoms), (claims, roots))
        c, rr = dm.verify(tv if r is None else forks[r], vdoms[i], Z, beta)
        claims[i] = c
        roots += rr
        if r is not None and (k + 1 == len(seq) or seq[k + 1][0] != r):   # the rank's openings on its fork
            ur = {u: it for u, it in us.items() if rk(u) == r}
            pv.tr = forks[r]
            cl_r = _claims(vdoms, claims, where, ur)
            for u in ur:
                pv.open(u, cl_r[u])
                opened.add(u)
            pv.tr = tv
    if ro is not None:
        for r in range(ranks):                     # ranks without domains: empty forks
            if not any(x == r for x in ro):
                ur = {u: it for u, it in us.items() if rk(u) == r}
                assert not ur
        tv.join([rank_label(r) for r in range(ranks)])
    if SEG_HOOK[0] is not None:
        SEG_HOOK[0](None, len(vdoms), (claims, roots))
    E, F, deferred = Ext(D), fe(D), []
    for d, c in zip(vdoms, claims):
        for col in d.cols:
            if _role(d, col) == "s":
                pt, v = c[col.name]
                pt = _canon(pt)
                if col.kind == COL:
                    pt = pt[:, :col.c]
                v = np.asarray(v, dtype=np.int64)[:, 0]          # (a view: the recorder traces it)
                data = stmt_cols[(d.name, col.name)]
                if defer:
                    deferred.append(((d.name, col.name), pt, v))
                elif isinstance(data, tuple):
                    if F.c(v) != pub_mle(F, X, *data, pt):
                        raise ValueError(f"layer: statement column {d.name}.{col.name}")
                elif tracing() is not None:
                    if F.c(v) != sparse_mle_traced(F, data, pt):
                        raise ValueError(f"layer: statement column {d.name}.{col.name}")
                elif not E.eq(v % P, sparse_mle(E, data, pt)):
                    raise ValueError(f"layer 1: statement column {d.name}.{col.name}")
    if ro is None:
        cl = _claims(vdoms, claims, where, us)
        for u in us:
            pv.open(u, cl[u])
    pv.finish()
    if dm.frac_sum(fe(D), roots) != fe(D).zero:
        raise ValueError("layer 1: memory and tables do not balance")
    tv.end_verify()                 # no trailing messages or unread forks: one accepted encoding
    if aux:
        return X, deferred, dg, (Hs, ch, A)
    return (X, deferred) if pub or defer else True


def pub_mle(F, X, rows, k, pt):
    """sum_i X_(k_i) eq(pt, rows_i) with traced arithmetic (an outer layer's statement column at pt,
    from the public input message X): eq factors shared through a prefix table over the rows' bits."""
    from .alg import msg_base
    return _rows_mle(F, pt, rows.tolist(), [msg_base(X, ki) for ki in k.tolist()])


def sparse_mle_traced(F, data, pt):
    """sparse_mle with traced arithmetic (a recorded verifier: the value stays a function of pt)."""
    data = np.asarray(data, dtype=np.int64) % P
    nz = np.flatnonzero(data)
    return _rows_mle(F, pt, nz.tolist(), [F.base(int(x)) for x in data[nz]], scalar=True)


def _rows_mle(F, pt, rows, vals, scalar=False):
    """sum_i vals_i eq(pt, rows_i); scalar: the values are base constants (one smul each)."""
    n = pt.shape[1]
    r = [F.c(np.ascontiguousarray(pt[:, j])) for j in range(n)]
    nr = [F.sub(F.one, x) for x in r]
    memo = {}

    def eq(row, b):                     # eq over bits 0..b-1 of row
        if b == 0:
            return F.one
        key = (row & ((1 << b) - 1), b)
        if key not in memo:
            memo[key] = F.mul(eq(row, b - 1), r[b - 1] if (row >> (b - 1)) & 1 else nr[b - 1])
        return memo[key]
    acc = F.zero
    for row, v in zip(rows, vals):
        acc = F.add(acc, F.smul(eq(row, n), v[0]) if scalar else F.mul(eq(row, n), v))
    return acc


def sparse_mle(E, data, pt):
    """MLE of a base vector at pt from its nonzero entries: sum_i data_i eq(pt, i) (statement columns are
    sparse, so this costs time in the statement's size, not the column's); data: the vector, or its
    nonzero entries (indices, values)."""
    if isinstance(data, tuple):
        nz, vals = np.asarray(data[0], dtype=np.int64), np.asarray(data[1], dtype=np.int64) % P
    else:
        data = np.asarray(data, dtype=np.int64) % P
        nz = np.flatnonzero(data)
        vals = data[nz]
    n = pt.shape[1]
    acc = np.ones((E.D, len(nz)), dtype=np.int64) * np.eye(E.D, 1, dtype=np.int64)
    for j in range(n):
        x = pt[:, j:j + 1] % P
        bit = ((nz >> j) & 1).astype(bool)
        f = np.where(bit[None, :], x, (np.eye(E.D, 1, dtype=np.int64) - x) % P)
        acc = E.mul(acc, f)
    return (E.mul_base(acc, vals).sum(axis=1) % P) if len(nz) else np.zeros(E.D, dtype=np.int64)


def statement_cols(doms):
    """The statement-dependent public columns' data (from the prover's domains; the verifier computes
    the same from the plan and the statement)."""
    out = {}
    for d in doms:
        for col in d.cols:
            if _role(d, col) == "s":
                a = col.data if isinstance(col.data, np.ndarray) else col.data.cpu().numpy()
                out[(d.name, col.name)] = np.asarray(a, dtype=np.int64) % P
    return out
