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
# commitments are analysed in the unique-decoding regime (docs/spec-2026-11-24-list-size.md), so no list factor.
LOGUP_GRIND = int(os.environ.get("ZK_LOGUP_GRIND", "14"))
LABEL_VERSION = 1
# The LogUp row of the soundness budget (paper-zk tab:budget, layers 1 and 2): 2 D / |Fq| * (127 2^10 + 1) / p
# <= 2^-LOGUP_TARGET with D <= 2^33.48 lookup slots (an upper bound on the identity's distinct tuples) and the 14-bit
# proof of work.  setup() counts D (logup_terms) and refuses a circuit above LOGUP_D_MAX or below LOGUP_TARGET bits
# with this process's grinding (check_logup; port of origin/glm53-zk layer.check_logup with the Qwen constants;
# docs/spec-2026-11-30-setup-asserts.md).  At D = LOGUP_D_MAX and 14 bits the row is 103.47 bits.
LOG2_FQ = 4 * math.log2(P)          # |Fq| = p^4, exact
LOGUP_TARGET = 103.4
LOGUP_D_MAX_LOG2 = 33.48
LOGUP_D_MAX = int(2 ** LOGUP_D_MAX_LOG2)        # 11,980,756,866 slots


class LogUpBoundError(ValueError):
    """A circuit whose LogUp identity has more lookup slots than the soundness budget allows."""


def pow_bits(g):
    """The worth in bits of a g-bit proof of work read from one Poseidon2 element (uniform in [0, p)): the g low bits
    are zero with probability ceil(p / 2^g) / p (14 bits: (127 2^10 + 1) / p = 2^-13.99999)."""
    if not 0 <= g <= 24:
        raise ValueError("layer: a proof of work reads at most the 24 low bits of one element")
    return -math.log2(-(-P // (1 << g)) / P)


def logup_bits(D, g):
    """log2 of 1 / (2 D / |Fq| * 2^-pow_bits(g)): the LogUp row of the budget for D slots and g-bit grinding."""
    return LOG2_FQ - 1 - math.log2(max(int(D), 1)) + pow_bits(g)


if logup_bits(LOGUP_D_MAX, 14) < LOGUP_TARGET:      # the constants must meet the budget row they encode
    raise RuntimeError("layer: LOGUP_D_MAX does not meet LOGUP_TARGET with 14-bit grinding")


def logup_terms(doms):
    """D of the layer's single LogUp identity: every lookup row of every domain (K blocks of 2^n rows per lookup,
    table sides, dynamic lookups and padding rows included), an upper bound on its distinct tuples."""
    return sum(len(d.lookups) * (int(d.K) << int(d.n)) for d in doms)


def check_logup_bound(D, d_max, target, grind, what, log=None):
    """Refuse (LogUpBoundError) D lookup slots above d_max, or a LogUp row below target bits with g-bit grinding;
    log: one line with D.  Returns (D, bits)."""
    D = int(D)
    bits = logup_bits(D, grind)
    if log is not None:
        log(f"[logup] {what}: D = {D:,} = 2^{math.log2(max(D, 1)):.4f} lookup slots (bound 2^{math.log2(d_max):.2f}), "
            f"{grind}-bit grinding: {bits:.3f} bits (target {target})")
    if D > d_max:
        raise LogUpBoundError(f"{what}: the LogUp identity has D = {D:,} = 2^{math.log2(D):.4f} lookup slots, above "
                              f"the soundness budget's 2^{math.log2(d_max):.2f}")
    if bits < target:
        raise LogUpBoundError(f"{what}: LogUp with D = 2^{math.log2(max(D, 1)):.4f} slots and {grind}-bit grinding "
                              f"gives {bits:.3f} bits < {target}")
    return D, bits


LOGUP_LAST = [None]         # the last check_logup's (D, bits) (tests; the setup log line)


def check_logup(doms, log=None):
    """The LogUp row of the budget for this layer's domains (D: logup_terms) with LOGUP_GRIND; raises
    LogUpBoundError above LOGUP_D_MAX or below LOGUP_TARGET.  D is a function of the domains' shapes and lookups
    only (no witness), so a key's circuit fixes it."""
    LOGUP_LAST[0] = None
    out = check_logup_bound(logup_terms(doms), LOGUP_D_MAX, LOGUP_TARGET, LOGUP_GRIND, "layer", log)
    LOGUP_LAST[0] = out
    return out


def label(base, **pcs_args):
    """The transcript label of a layer: its role and its soundness parameters, so that every challenge depends on
    them (rule 8; 2026-11-24 audit K9).  The label sets the sponge's initial state: a proof made with other
    parameters has other challenges, and the next layer's recorded verifier holds that state as a constant of its
    circuit, which the published key fixes."""
    q = int(pcs_args.get("queries", gpcs.QUERIES))
    g = int(pcs_args.get("grind", gpcs.GRIND))
    c = int(pcs_args.get("cmax", gpcs.CMAX))
    return base + b"|v%d|r1|q%d|g%d|c%d-%d|nl%d|f%d|cap%d|lg%d|nb%d|m%d|s%d" % (
        LABEL_VERSION, q, g, gpcs.CMIN, c, gpcs.NLOW, gpcs.FLOG, gpcs.CAPLOG, LOGUP_GRIND, NBETA, MERGE, STACK)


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


def units(doms):
    """{unit: [(item, K, c)]} for the witness and fixed units, and item -> (domain index, column), or for
    a stack (domain index, [columns], c0)."""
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
        out = {u: out[u] for u in sorted(out, key=lambda u: not u.endswith(".f"))}
    return out, where


def _declare(pc, us):
    """Declare the units (and their merge sets); returns the fixed units in commit order."""
    for u, it in us.items():
        pc.declare(u, it)
    fx = [u for u in us if u.endswith(".f")]
    if MERGE:
        for names in (fx, [u for u in us if not u.endswith(".f")]):
            if len(names) > 1:
                pc.merge(names)
    return fx


def _pin_vk(tv, pc, fx, got):
    """While this verifier is recorded (the next layer's circuit): its fixed caps pinned to the values of the
    verification key (p2chip words domain), so the next layer's circuit holds them as constants.  The comparison
    with vk is Python, outside the trace: without the pins the verified layer's fixed caps were free witness words
    of the next layer, and a prover could substitute any circuit with a matching key of its own (2026-11-21
    audit, S2)."""
    from . import p2rec
    if not isinstance(tv, p2rec.P2RecTranscript):
        return

    idx = pc.cap_msgs(fx[-1], merged=True) if MERGE else [i for u in fx for i in pc.cap_msgs(u)]
    caps = got["fixed"] if MERGE else [b for u in fx for b in got[u]]
    assert len(idx) == len(caps)
    for i, b in zip(idx, caps):             # by message index (equal bytes in two messages: 2026-11-22 audit)
        assert bytes(tv.msgs[i]) == bytes(b)
        tv.pinned[i] = np.frombuffer(b, dtype="<u4").astype(np.int64)


def _vk(pc, fx):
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


def check_shape(doms, log=None, **pcs_args):
    """The setup-time soundness checks on a layer's shape (docs/spec-2026-11-30-setup-asserts.md): the LogUp tuple
    bound (check_logup; LogUpBoundError) and the layout of the proof's global opening over every unit, witness and
    fixed (gpcs.check_layout: L_f >= 2 and every class entering at or before L_f; gpcs.GPCSError).  Functions of the
    domains' shapes and lookups only; setup() runs them every time, and a kept key's caller (scripts/outer_cached)
    before reusing the key.  Returns (D, bits)."""
    out = check_logup(doms, log=log)
    check_layout(doms, **pcs_args)
    return out


def check_layout(doms, **pcs_args):
    """gpcs.check_layout over every unit (witness and fixed) of the layer's proof: (GP4) L_f >= 2, (GP2) every class
    entering at or before L_f; raises gpcs.GPCSError.  Returns (NV, L_f)."""
    cmax = int(pcs_args.get("cmax", gpcs.CMAX))
    return gpcs.check_layout([c for u, it in units(doms)[0].items() for c in gpcs.Unit(u, it, cmax).cls])


def setup(doms, writer_check=True, stmt=None, **pcs_args):
    """The verification key: the caps of the fixed units (doms: the prover's domains, any witness).  First refuses a
    circuit that breaks the hypotheses (H5) of the per-tuple LogUp lemma: a memory identifier with two live writers,
    or an identifier or table tag read p or more times (writers.check, 2026-11-24 audit K8;
    docs/spec-2026-11-29-k8-qwen.md), or whose LogUp identity or opening layout is outside the soundness budget
    (check_shape: D <= LOGUP_D_MAX; GP2, GP4).  stmt: the statement columns' declaration (writers.status_of): layer 1,
    stmtmap.StatementMap.support(); outer layers, their statement spec; without it every statement column is unknown
    to the check (an honest layer 1 is then refused).  writer_check=False: only the BLAKE3 layer-1 tests (GLM finding
    F1, docs/spec-2026-11-26-k8-writer-ids.md on origin/glm53-zk: trxchip's draw writer has a committed identifier
    component); there is no setting that skips the check."""
    from ..transcript import Transcript
    from . import writers
    writers.LAST[:] = [None, None]          # a kept key records the digest of this setup's check (outer_cached._setup)
    check_logup(doms, log=lambda m: print(m, flush=True))          # LogUp tuple bound (every setup)
    if writer_check:
        writers.check(doms, stmt=stmt, log=lambda m: print(m, flush=True))
    check_layout(doms, **pcs_args)                                  # GP2, GP4: before the commitments
    us, where = units(doms)
    fx = {u: it for u, it in us.items() if u.endswith(".f")}
    pc = gpcs.GPCS(Transcript(b"layer1-setup", D), True, **pcs_args)
    names = _declare(pc, fx)
    tens = _tensors(fx, where)
    for u in fx:
        pc.commit(u, _unit_gpu(tens[u]))
    return _vk(pc, names)


ROLES = (b"layer1", b"outer")       # the pipeline's layer roles: their transcripts must be labelled by label()


def _check_label(tr, pcs_args):
    """A transcript labelled by label() must carry the parameters this call uses (2026-11-24 review: a caller built
    the label from the defaults while proving with other parameters), and a layer role's transcript must be labelled
    by label() (2026-11-26: outer_cached proved layer 1 under the bare role and verified it under label(), so every
    pair failed; refused here at the call instead of as a failed check later)."""
    lab = getattr(tr, "label", b"")
    base = lab.split(b"|v", 1)[0]
    if b"|v" not in lab:
        if base in ROLES:
            raise ValueError(f"layer: transcript label {lab!r} is a bare layer role: use layer.label()")
        return
    if lab != label(base, **pcs_args):
        raise ValueError(f"layer: transcript label {lab!r} does not match the parameters {pcs_args}")


def prove(tr, doms, after_commit=None, pub=None, aux=None, **pcs_args):
    """after_commit: a callback run between the commitments and the domain proofs (tests: a prover
    that changes its witness after committing); pub: the public input, (m, 4) field elements, sent
    first (binding it before any challenge); aux = (H, A): with pub, a digest of pub is drawn right after it
    (two challenges, which depend on pub alone), then H is sent, two more challenges drawn and A follows
    unabsorbed (zk/recur/stmtmap.py: layer 1's statement hints)."""
    _check_label(tr, pcs_args)
    if pub is not None:
        tr.send(np.asarray(pub, dtype=np.int64).reshape(-1, D))
        if aux is not None:
            H, A = aux
            tr.challenge(2)
            tr.send(np.asarray(H, dtype=np.int64).reshape(-1, D))
            tr.challenge(2)
            tr.record(np.asarray(A, dtype=np.int64))
    us, where = units(doms)
    tens = _tensors(us, where)
    pc = gpcs.GPCS(tr, True, **pcs_args)
    _declare(pc, us)
    for u in us:
        pc.commit(u, _unit_gpu(tens[u]))
    if after_commit is not None:
        after_commit()
    tr.grind_bytes(LOGUP_GRIND)
    Z, beta = tr.challenge(), tr.challenge(NBETA)
    claims = []
    for d in doms:
        with _OnGPU(d):
            claims.append(dm.prove(tr, d, Z, beta))
    cl = _claims(doms, claims, where, us)
    for u in us:
        pc.open(u, cl[u], _unit_gpu(tens[u]))
    pc.finish(lambda: ((u, _unit_gpu(t)) for u, t in tens.items()))


def verify(tv, vdoms, vk, stmt_cols, pub=False, defer=False, aux=False, **pcs_args):
    """vdoms: the verifier's domains (no witness); vk: setup()'s caps; stmt_cols: {(domain, column):
    data} of the statement-dependent public columns, which the verifier computes from the statement,
    or (rows, k): the column is element k of the public input at rows, zero elsewhere (pub_map).
    pub: the proof starts with its public input (prove's pub).  Returns True, or with pub or defer
    (public input X or None, [(column, point, value)] of the statement-column claims, left unchecked
    with defer: the next layer passes them on for the final verifier to check against the statement).
    aux (prove's aux): returns (X, deferred, digest (4, 2), (H, challenges (4, 2), A))."""
    _check_label(tv, pcs_args)
    check_logup(vdoms)                      # the LogUp tuple bound, the verifier's own check (Python, outside a trace)
    X = tv.send(None) if pub else None
    if aux:
        dg = tv.challenge(2)
        Hs = tv.send(None)
        ch = tv.challenge(2)
        A = tv.record(None)
    us, where = units(vdoms)
    pv = gpcs.GPCS(tv, False, **pcs_args)
    fx = _declare(pv, us)
    for u in us:
        pv.commit(u)
        if u == (fx[-1] if fx else None):
            got = _vk(pv, fx)
            _pin_vk(tv, pv, fx, got)
            if got != vk:
                raise ValueError("layer: the fixed columns differ from the verification key")
    if not tv.verify_grind_bytes(LOGUP_GRIND):
        raise ValueError("layer: LogUp grinding")
    Z, beta = tv.challenge(), tv.challenge(NBETA)
    claims, roots = [], []
    for d in vdoms:
        c, r = dm.verify(tv, d, Z, beta)
        claims.append(c)
        roots += r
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
    cl = _claims(vdoms, claims, where, us)
    for u in us:
        pv.open(u, cl[u])
    pv.finish()
    if dm.frac_sum(fe(D), roots) != fe(D).zero:
        raise ValueError("layer 1: memory and tables do not balance")
    if aux:
        tv.end_verify()
        return X, deferred, dg, (Hs, ch, A)
    tv.end_verify()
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
