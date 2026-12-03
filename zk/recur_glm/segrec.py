"""Segmented recording of a Poseidon2 main verifier with transcript forks (a distributed GLM proof) for layer 1.

Recording the whole verifier in one process (trx.record) costs hours at full GLM scale.  Here each worker runs
the verifier once but records only its segment: worker 0 the main transcript (the prefix before the first fork
and the finish after the join: the commitment openings), the others a set of forks.  Outside its segment a
worker runs plain transcripts with the compiled verifier core and the algebra tracing paused, and it stops
after its last fork.  Each worker saves its segment; merge() joins them into one recording (what
scripts/glm_layer1.py saves from trx.record), checkpoint by checkpoint:

  - permutations: the main transcript's from worker 0 (every worker records it up to its stop, the same
    sequence), each fork's from its owner, in the verifier's order; a digest made in another segment (a fork
    seed is the main's, a join or a producer binding absorbs another fork's) is an import resolved to the
    squeeze that made it;
  - messages and draws renumbered across segments by (fork path, index);
  - the algebra op DAG: each segment's ops in the verifier's order; a value a segment took from another one
    (a claim, a challenge or message of another fork) entered its trace as a constant; when the constant's
    value is one another segment exported (its link candidates: sources and registered results) it becomes
    that node.  merge() refuses an import it cannot resolve that the single-process recording would not have
    as a constant either (check by the structure comparison of two proofs, scripts/l1_compare.py)."""
import collections
import os
import numpy as np
from ..field import P
from .. import transcript as trm
from . import p2rec as R
from . import alg as A

PlainT = trm.Transcript               # the verifier's plain transcript (trx.record replaces the module name)


CTX = [None]                          # the verifier's Ctx (record() hooks proto.Ctx)
# ZK_SEGCLAIMS=0: the claims a fork leaves for others pass by value (the merge links an import to an export of the
# same value).  By default they pass by position, as the domains' state: two claims of equal value in the recorded
# proof (equal messages: a data coincidence) were otherwise linked to one node, and layer 1 rejected other proofs
CLAIM_SLOTS = os.environ.get("ZK_SEGCLAIMS", "1") != "0"


def _cstate(ctx):
    """The verifier state forks hand on to each other: the pending claims (points, values), weighted claims and the
    LogUp chunk sums (ctx.csum: accumulated over domains of several forks; a link by value could be missed) and the
    virtual claims (ctx.put / ctx.take: e.g. the h0 claims of every layer, merged per block by the embedding in fork
    emb, glmproof.emb_steps) and the dynamic LogUp set sums (ctx.dsum: accumulated over forks, checked zero by
    proto.check_sets in the finish; a plain tuple there would compare untraced, leaving the check out of a segmented
    recording)."""
    return {"c": ctx.claims, "w": ctx.wclaims, "s": getattr(ctx, "csum", {}), "v": getattr(ctx, "virt", {}),
            "d": getattr(ctx, "dsum", {})}


def export_reachable(g, root, limit=50_000_000):
    """Register in g.byval (merge's exports) the traced values (V) and registered result arrays reachable from
    root through dicts, lists, tuples, sets and object attributes."""
    import torch
    seen, stack, n = set(), [root], 0
    while stack and n < limit:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        n += 1
        if isinstance(o, A.V):
            if getattr(o, "n", None) is not None and A._random(tuple(o)):
                g.byval.setdefault(tuple(int(x) % P for x in o), o.n)
            continue
        if isinstance(o, np.ndarray):
            if o.dtype == np.int64 and o.ndim in (1, 2) and o.shape[0] in (4, 8) and o.size <= 1 << 16:
                nodes = A.lookup(g, o, o.shape[0])            # node ids of the array's values (columns)
                if nodes is not None:
                    cols = [o] if o.ndim == 1 else list(o.T)
                    for v, nd in zip(cols, nodes):
                        val = tuple(int(x) % P for x in v)
                        if A._random(val):
                            g.byval.setdefault(val, int(nd))
            continue
        if isinstance(o, (str, bytes, bytearray, int, float, torch.Tensor)) or o is None:
            continue
        if isinstance(o, dict):
            stack.extend(o.values())
            stack.extend(k for k in o.keys() if isinstance(k, A.V))
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif hasattr(o, "__dict__") and type(o).__module__.startswith("zk."):
            stack.extend(vars(o).values())


def state_slots(state, path=()):
    """(path, leaf, D) of the field values in a verifier's state (lists, tuples, dicts of numpy arrays (D,) or
    (D, K) with D in (4, 8), and traced values): positions that are the same for every proof of a shape."""
    if isinstance(state, A.V):
        yield path, state, len(state)
    elif isinstance(state, np.ndarray):
        if state.dtype.kind in "iu" and state.ndim in (1, 2) and state.shape[0] in (4, 8):
            yield path, state, state.shape[0]
    elif isinstance(state, dict):
        for k in sorted(state, key=repr):
            yield from state_slots(state[k], path + (repr(k),))
    elif isinstance(state, (list, tuple)):
        for i, x in enumerate(state):
            yield from state_slots(x, path + (i,))


def _coefs():
    """(unit key, column coefficients (8, ncols)) of the verifier's PCS opening states, in a fixed order."""
    pc = getattr(CTX[0], "pcs", None) if CTX[0] is not None else None
    out = []
    for k in sorted(getattr(pc, "ucs", {}) or {}, key=repr):
        co = getattr(pc.ucs[k], "coef", None)
        if isinstance(co, np.ndarray) and co.ndim == 2 and co.shape[0] == 8:
            out.append((k, co))
    return out


def _pcs_leaves(ctx):
    """(slot path, holder, key) of the PCS verifier state that crosses segments, in a fixed order (the same for
    every proof of a shape): per opened unit its claim (y, an F8 value) at point rho with batching challenges
    alpha (a unit is opened in one fork; its segment's combination (gpcs._segment_ver, fork M<l>) and the finish
    read them), per closed segment its units' factors e1 and its per-class units PU (rho, y) (made in fork M<l>,
    read by the finish).  Passed by position, never linked by value."""
    pc = getattr(ctx, "pcs", None) if ctx is not None else None
    if pc is None:
        return
    ucs = getattr(pc, "ucs", None) or {}
    for k in sorted(ucs, key=repr):
        for a in ("y", "rho", "alpha"):
            yield ("ck", "pcs", "u", repr(k), a), ucs[k], a
    for i, seg in enumerate(getattr(pc, "segs", None) or []):
        for k in sorted(seg.e1, key=repr):
            yield ("ck", "pcs", "e1", i, repr(k)), seg.e1, k
        for j, pu in enumerate(seg.pus):
            for a in ("y", "rho"):
                yield ("ck", "pcs", "pu", i, j, a), pu, a


def _ph(g, val, D):
    """A placeholder node of an imported value (a slot the merge resolves to its producer's export): a constant
    of this segment's trace that stands for a traced value (alg.Alg.assert_eq: not a plain constant)."""
    v = g._new(val, "const", D, val)
    if not hasattr(g, "slotph"):
        g.slotph = set()
    g.slotph.add(v.n)
    return v


def _get(h, k):
    return h[k] if isinstance(h, dict) else getattr(h, k, None)


def _set(h, k, v):
    if isinstance(h, dict):
        h[k] = v
    else:
        setattr(h, k, v)


def _fval(x):
    """x as an F4 / F8 value tuple (a plain verifier value: tuple, list or (D,) array), or None."""
    if isinstance(x, np.ndarray):
        return tuple(int(v) % P for v in x) if x.ndim == 1 and x.shape[0] in (4, 8) and x.dtype.kind in "iu" \
            else None
    if isinstance(x, (tuple, list)) and len(x) in (4, 8) and all(isinstance(v, (int, np.integer)) for v in x):
        return tuple(int(v) % P for v in x)
    return None


def _arr(x):
    return isinstance(x, np.ndarray) and x.dtype.kind in "iu" and x.ndim == 2 and x.shape[0] in (4, 8)


def _export_nodes(g, x):
    """[(node or None, value)] per column of a state value in the producing segment: traced, registered, a view of
    this segment's messages / challenges (alg.colnodes), else a node of the same value made in this segment
    (alg.Alg.link: what the value's reader in this segment would get).  Never a new constant."""
    if isinstance(x, A.V):
        return [(x.n, tuple(int(v) % P for v in x))]
    if _arr(x) or (isinstance(x, np.ndarray) and x.dtype.kind in "iu" and x.ndim == 1 and x.shape[0] in (4, 8)):
        D = x.shape[0]
        cols = [tuple(int(v) % P for v in (x if x.ndim == 1 else x[:, j])) for j in range(1 if x.ndim == 1 else x.shape[1])]
        nd = A.lookup(g, x, D)
        if nd is None:
            o = x
            while o is not None and id(o) not in g.rt.vsrc:
                o = getattr(o, "base", None)
            if o is not None:
                nd = A.colnodes(g, x, D)
        out = []
        for j, val in enumerate(cols):
            n = nd[j] if nd is not None else None
            if n is None:
                lk = g.link(val, D)
                n = lk.n if lk is not None else None
            out.append((None if n is None else int(n), val))
        return out
    val = _fval(x)
    if val is not None:
        lk = g.link(val, len(val))
        return [(None if lk is None else int(lk.n), val)]
    return []


def _provenance(g, x):
    """x has its nodes in this segment's trace (no import needed)."""
    if isinstance(x, A.V):
        return True
    if _arr(x):
        nd = A.lookup(g, x, x.shape[0])
        if nd is not None and all(n is not None for n in nd):
            return True
        o = x
        while o is not None and id(o) not in g.rt.vsrc:
            o = getattr(o, "base", None)
        return o is not None
    return False


def _import_sums(g, slot_imp):
    """Placeholders for the LogUp chunk sums (ctx.csum) and dynamic set sums (ctx.dsum) computed untraced (other
    workers' forks: plain tuples), at their state_slots positions."""
    for key in ("s", "d"):
        cs = getattr(CTX[0], {"s": "csum", "d": "dsum"}[key], None)
        for c in sorted(cs or {}, key=repr):
            val = cs[c]
            if not isinstance(val, A.V) and isinstance(val, tuple) and len(val) in (4, 8):
                t = tuple(int(x) % P for x in val)
                v = _ph(g, t, len(t))
                slot_imp[v.n] = ("ck", repr(key), repr(c), 0)
                cs[c] = v


def _import_pcs(g, slot_imp):
    """Placeholders (registered, resolved by the merge to the producer's export of the slot) for the PCS state
    values this segment did not trace."""
    n = 0
    for path, h, k in list(_pcs_leaves(CTX[0])):
        x = _get(h, k)
        if x is None or _provenance(g, x):
            continue
        if _arr(x):
            D = x.shape[0]
            vs = []
            for j in range(x.shape[1]):
                val = tuple(int(v) % P for v in x[:, j])
                v = _ph(g, val, D)
                slot_imp[v.n] = path + (j,)
                vs.append(v)
            A.register(g, x, vs, D)
            n += 1
            continue
        val = _fval(x)
        if val is None:
            continue
        v = _ph(g, val, len(val))
        slot_imp[v.n] = path + (0,)
        _set(h, k, v)
        n += 1
    return n


class SegDone(Exception):
    """A worker's last fork is done: the rest of the verifier belongs to other segments."""


class Policy:
    """The segment of one worker: own (fork labels), main (the main transcript's prefix and finish)."""

    def __init__(self, own, main, nfin=0, ndom=0):
        """own: fork labels and finish groups (b"finish:<g>"); nfin: the number of groups the opened units of
        the commitment's query checks are split into (0: the finish is the main segment's)."""
        self.own, self.main, self.nfin, self.ndom = set(own), bool(main), nfin, ndom
        # a single transcript (an outer layer's verifier, domains in groups): the transcript is recorded in
        # every region (regions not owned run untraced but recorded, without the compiled core)
        self.single = ndom > 0
        self.left = set(self.own)
        self.slot_imp, self.slot_exp = {}, []     # finish groups' accumulators: placeholder node -> slot;
                                                  # (region, {slot: node}) at the end of each own group
        self.region, self.cur, self.root = b"prefix", None, None
        self.pexp = set()                     # PCS state slots exported (once: the values do not change)
        self.ncache = {}                      # id(state leaf) -> (leaf, its exported nodes): made once per leaf
        self.log = []                         # (region, owned, perms.n, ops, lists, asserts) at each switch

    def _counts(self, root):
        g = root.__dict__.get("alg")
        return (root.sh.perms.n, len(g.ops) if g else 0, len(g.lists) if g else 0, len(g.asserts) if g else 0)

    def _activate(self, root, on):
        from .. import vcore
        A.set_tracing(on)
        vcore.ENABLED = not on and not self.single
        self.log.append((self.region, on) + self._counts(root))

    def start(self, root):
        self.root = root
        self._activate(root, self.main)

    def _end(self, root):
        """End the current region: an own fork exports its final digest (joins and bindings absorb it) and the
        traced values it left in the verifier's state (claims, the commitment's opening state), which later
        regions of other segments read."""
        if self.cur is not None:
            self.cur.state_digest()
            self.cur = None
            g = root.__dict__.get("alg")
            if g is not None and CTX[0] is not None:
                if CLAIM_SLOTS:                  # the claims' nodes by position, with their values (checked at merge)
                    exp = {}
                    for path, leaf, D in state_slots(_cstate(CTX[0])):
                        # traced, registered, a view of this segment's messages / challenges (a claim point), or a
                        # node of the same value made here (no export: the importer's merge fails)
                        c_ = self.ncache.get(id(leaf))
                        if c_ is None or c_[0] is not leaf:
                            c_ = self.ncache[id(leaf)] = (leaf, _export_nodes(g, leaf))
                        for j, (x, val) in enumerate(c_[1]):
                            if x is not None:
                                exp[("ck",) + path + (j,)] = (int(x), val)
                    exp.update(self._export_pcs(g))
                    self.slot_exp.append((self.region, exp))
                export_reachable(g, CTX[0])
        self.log.append((self.region, None) + self._counts(root))
        if not self.main and not self.left:
            raise SegDone()

    def _export_pcs(self, g):
        """The PCS state values first seen at the end of this own region, by slot ((node, value) per column; a
        column without a node in this segment is not exported, and its importer's merge fails)."""
        exp = {}
        for path, h, k in list(_pcs_leaves(CTX[0])):
            if path in self.pexp:
                continue
            x = _get(h, k)
            if x is None:
                continue
            self.pexp.add(path)
            for j, (nd, val) in enumerate(_export_nodes(g, x)):
                if nd is not None:
                    exp[path + (j,)] = (nd, val)
        return exp

    def domain(self, i, n, state):
        """layer.verify: before domain i of n (None: after the last); state (claims, roots) so far.  The values
        in state pass from region to region by position (state_slots): an own group exports the node at
        every position at its end, and a region entered registers placeholders there (resolved by the merge
        to the latest export of the position, whatever the values: a claim may be zero in one proof)."""
        root = self.root
        reg = b"tail" if i is None else b"dom:%d" % (i * self.ndom // n)
        if reg == self.region:
            return
        g = root.__dict__.get("alg")
        if self.region.startswith(b"dom:") and self.region in self.own and g is not None:
            exp = {}
            for path, leaf, D in state_slots(state):
                nd = [leaf.n] if isinstance(leaf, A.V) else A.lookup(g, leaf, D)
                for j, x in enumerate(nd or ()):
                    if x is not None:
                        exp[("st",) + path + (j,)] = int(x if not isinstance(x, A.V) else x.n)
            self.slot_exp.append((self.region, exp))
            export_reachable(g, state)
        if self.region.startswith(b"dom:"):
            self._end(root)
        else:
            self.log.append((self.region, None) + self._counts(root))
        self.region = reg
        self.left.discard(reg)
        on = self.main if reg == b"tail" else reg in self.own
        self._activate(root, on)
        if on:
            g = A.tracing()
            for path, leaf, D in state_slots(state):
                if isinstance(leaf, A.V):
                    continue                         # traced values of this segment's own regions
                cols = [leaf] if leaf.ndim == 1 else list(leaf.T)
                vs = []
                for j, col in enumerate(cols):
                    val = tuple(int(x) % P for x in col)
                    v = _ph(g, val, D)
                    self.slot_imp[v.n] = ("st",) + path + (j,)
                    vs.append(v)
                A.register(g, leaf, vs, D)

    def unit(self, i, n, inj):
        """gpcs query checks: before opened unit i of n (None: after the last, before the fold checks); inj
        the accumulators {class: (Q, 8, 4)} passed from group to group, by slot (class, query, symbol): an
        own group exports the node of every slot at its end, and a region entered imports them (placeholders
        the merge resolves to the latest export of the slot, whatever the values)."""
        root = self.root
        reg = b"finish.tail" if i is None else b"finish:%d" % (i * self.nfin // n)
        if reg == self.region:
            return
        g = root.__dict__.get("alg")
        if self.region == b"finish" and self.main and g is not None:
            # the units' column coefficients, computed in the finish's first part and read by every group: by slot
            # (never by value, which can lose a link)
            exp = {}
            for k, co in _coefs():
                for j, x in enumerate(A.lookup(g, co, 8) or ()):
                    if x is not None:
                        exp[("coef", repr(k), j)] = int(x)
            self.slot_exp.append((self.region, exp))
        if self.region.startswith(b"finish:") and self.region in self.own and g is not None:
            exp = {}
            for c, arr in inj.items():
                for q in range(arr.shape[0]):
                    for s_ in range(arr.shape[2]):
                        nd = A.lookup(g, arr[q, :, s_], 8)
                        if nd:
                            exp[(int(c), q, s_)] = int(nd[0])
            self.slot_exp.append((self.region, exp))
        if self.region.startswith(b"finish:"):
            self._end(root)                       # exports; a worker done with its groups stops here
        else:
            self.log.append((self.region, None) + self._counts(root))
        self.region = reg
        self.left.discard(reg)
        on = self.main if reg == b"finish.tail" else reg in self.own
        self._activate(root, on)
        if on:
            g = A.tracing()
            for k, co in _coefs():                    # coefficients computed untraced here: slot imports
                if A.lookup(g, co, 8) is None:
                    vs = []
                    for j in range(co.shape[1]):
                        val = tuple(int(x) % P for x in co[:, j])
                        v = _ph(g, val, 8)
                        self.slot_imp[v.n] = ("coef", repr(k), j)
                        vs.append(v)
                    A.register(g, co, vs, 8)
            if CLAIM_SLOTS and CTX[0] is not None:
                _import_pcs(g, self.slot_imp)
            for c, arr in inj.items():
                for q in range(arr.shape[0]):
                    for s_ in range(arr.shape[2]):
                        val = tuple(int(x) % P for x in arr[q, :, s_])
                        v = _ph(g, val, 8)
                        self.slot_imp[v.n] = (int(c), q, s_)
                        A.register(g, arr[q, :, s_], [v], 8)

    def fork(self, root, label):
        self._end(root)
        seed = root.seed()
        msgs = root.fork_proofs[label] if root.verifier else None
        if label in self.own:
            child = type(root)(b"fork|" + label + b"|", root.D, msgs=msgs, parent=root, flabel=label)
            self.cur = child
        else:
            child = PlainT(b"fork|" + label + b"|", root.D, msgs=msgs)
        child.absorb(seed)
        root.forks[label] = child
        self.region = label
        self.left.discard(label)
        self._activate(root, label in self.own)
        if label in self.own and CLAIM_SLOTS and CTX[0] is not None:
            g = A.tracing()                      # placeholders at the claims' positions (resolved by the merge)
            _import_sums(g, self.slot_imp)
            for path, leaf, D in state_slots(_cstate(CTX[0])):
                if isinstance(leaf, A.V):
                    continue
                cols = [leaf] if leaf.ndim == 1 else list(leaf.T)
                vs = []
                for j, col in enumerate(cols):
                    val = tuple(int(x) % P for x in col)
                    v = _ph(g, val, D)
                    self.slot_imp[v.n] = ("ck",) + path + (j,)
                    vs.append(v)
                A.register(g, leaf, vs, D)
            _import_pcs(g, self.slot_imp)
        return child

    def before_join(self, root):
        self._end(root)
        self.region = b"finish"
        self._activate(root, self.main)
        if self.main and CLAIM_SLOTS and CTX[0] is not None:
            _import_pcs(A.tracing(), self.slot_imp)     # the units' claims and segments of the forks
            _import_sums(A.tracing(), self.slot_imp)    # the dynamic set sums (proto.check_sets)


def record(verify_fn, own, main, statement=None, nfin=0, ndom=0):
    """The worker's recording (trx.record with the policy): returns its saveable segment.  ndom > 0: a single
    transcript's verifier (layer.verify) in ndom groups of domains."""
    from . import trx
    from .. import gpcs
    from . import layer
    pol = Policy(own, main, nfin, ndom)
    R.SEG[0] = pol
    gpcs.SEG_HOOK[0] = pol.unit if nfin else None
    layer.SEG_HOOK[0] = pol.domain if ndom else None
    o_init = R.P2RecTranscript.__init__

    def init(self, *a, **k):
        o_init(self, *a, **k)
        if self.path == () and pol.root is None:
            pol.start(self)
    R.P2RecTranscript.__init__ = init

    from .. import proto
    o_ctx = proto.Ctx.__init__

    def ctx_init(self, *a, **k):
        o_ctx(self, *a, **k)
        if getattr(self, "mode", None) == "verify":
            CTX[0] = self
    proto.Ctx.__init__ = ctx_init

    def run():
        try:
            verify_fn()
        except SegDone:
            pass
    try:
        rt = trx.record(run, statement=statement)
    finally:
        R.SEG[0], CTX[0] = None, None
        gpcs.SEG_HOOK[0] = None
        layer.SEG_HOOK[0] = None
        R.P2RecTranscript.__init__ = o_init
        proto.Ctx.__init__ = o_ctx
    return segment(rt, pol)


class Rows:
    """Rows idx (sorted) of an (n, ...) array, the others dropped: a fork worker's permutations of regions it
    does not own are never read by merge() (only their tags), so they are not saved."""
    def __init__(self, a, idx):
        self.n, self.idx, self.data = a.shape[0], np.asarray(idx, dtype=np.int64), a[idx]

    @property
    def shape(self):
        return (self.n,) + self.data.shape[1:]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        i = np.asarray(i, dtype=np.int64)
        j = np.searchsorted(self.idx, i)
        assert (j < len(self.idx)).all() and (self.idx[np.minimum(j, len(self.idx) - 1)] == i).all(), \
            "a dropped permutation row read"
        return self.data[j]


def _compact(ins, alt, sel, spg, tags, own):
    """The rows merge() reads of a fork worker: its own regions' permutations and its first 8 main ones."""
    names = sorted(_TAGS, key=_TAGS.get)
    ownt = np.array([len(t) == 1 and t[0] in own for t in names], dtype=bool)
    maint = np.array([t == () for t in names], dtype=bool)
    if not len(tags):
        return ins, alt, sel, spg
    keep = ownt[tags]
    keep[np.flatnonzero(maint[tags])[:8]] = True
    idx = np.flatnonzero(keep)
    return Rows(ins, idx), Rows(alt, idx), Rows(sel, idx), Rows(spg, idx)


def segment(rt, pol):
    """What merge() needs of a worker's recording."""
    sh = rt.sh
    g = rt.__dict__.get("alg")
    ins, alt, sel = sh.perms.arrays()
    spg = sh.perms.sponge_mask()
    tags = np.concatenate([np.full(B, _tagid(t), dtype=np.int64) for t, B in sh.perms.tags]) if sh.perms.tags \
        else np.zeros(0, dtype=np.int64)
    if not pol.main and os.environ.get("ZK_SEG_COMPACT", "1") == "1":
        ins, alt, sel, spg = _compact(ins, alt, sel, spg, tags, pol.own)
    out = dict(own=sorted(pol.own), main=pol.main, log=pol.log, label=rt.label, statement=rt.statement,
               slot_imp=dict(pol.slot_imp), slot_exp=list(pol.slot_exp),
               ins=ins, alt=alt, sel=sel, spg=spg, tags=tags, tagnames=sorted(_TAGS, key=_TAGS.get),
               order=list(sh.order), draws=list(sh.draws), draw_tags=list(sh.draw_tags), bits=list(sh.bits),
               grinds=list(sh.grinds), roots=list(sh.roots), digests=dict(sh.digests), imports=list(sh.imports),
               pinned=dict(sh.pinned), mform=dict(sh.mform), absorbed=set(sh.absorbed),
               grind_msgs=set(sh.grind_msgs))
    if g is not None:
        ops = g.ops
        out.update(k=np.array(ops.k, dtype=np.int8), d=np.array(ops.d, dtype=np.int8), a=np.array(ops.a, dtype=np.int64),
                   b=np.array(ops.b, dtype=np.int64), s=np.array(ops.s, dtype=np.int64),
                   cpool=np.array(ops.cpool, dtype=np.int64), lk=np.array(ops.lk, dtype=np.int8),
                   lkey=np.array(ops.lkey, dtype=np.int64), lidx=np.array(ops.lidx, dtype=np.int64),
                   lskey=dict(ops.lskey), strkeys=list(ops.strkeys), lists=[list(x) for x in g.lists],
                   asserts=list(g.asserts), byval=dict(g.byval), audit=dict(g.audit))
    return out


_TAGS = {}


def _tagid(t):
    if t not in _TAGS:
        _TAGS[t] = len(_TAGS)
    return _TAGS[t]


# ------------------------------------------------------------------ merge
class Merged:
    """trx.record's result as the plans read it (p2chip.Plan, algchip.APlan, AlgData)."""


def _linkable(val):
    """A constant merge may link by value to an export: random-looking with at least two non-zero limbs (a
    single-limb value, a base-field element, could equal an unrelated export: alg.Alg.link)."""
    return A._random(val) and sum(1 for x in val if x) >= 2


_LAX = os.environ.get("ZK_MERGE_LAX", "0") == "1"     # by-value links for claim slots (debugging only)


def merge(segs, log=print):
    """Join the workers' segments (segs[0]: the main transcript's) into one recording: (rt, g) for
    p2chip.Plan(rt, ...), algchip.APlan(g, rt) and the message order (rt.sh.order)."""
    m0 = segs[0]
    assert m0["main"] and not any(s["main"] for s in segs[1:])
    owner = {}
    for w, s in enumerate(segs):
        for lb in s["own"]:
            assert lb not in owner, f"fork {lb!r} in two segments"
            owner[lb] = w
    # the verifier's region order, from the main segment's log
    timeline = []
    for region, on, *_ in m0["log"]:
        if on is not None and (not timeline or timeline[-1] != region):
            timeline.append(region)
    MAIN = (b"prefix", b"finish", b"finish.tail", b"tail")
    forks = [r for r in timeline if r not in MAIN]
    missing = [f for f in forks if f not in owner]
    assert not missing, f"forks without a segment: {missing}"

    # ---- messages: (path, local) -> merged index; main from segment 0, each fork from its owner
    morder, mpos = [], {}
    for key in m0["order"]:
        if key[0] == ():
            mpos[key] = len(morder)
            morder.append(key)
    for f in forks:
        for key in segs[owner[f]]["order"]:
            if key[0] == (f,):
                mpos[key] = len(morder)
                morder.append(key)
    mmap = [None] * len(segs)
    for w, s in enumerate(segs):
        mm = np.full(len(s["order"]), -1, dtype=np.int64)
        for g_, key in enumerate(s["order"]):
            if key in mpos and (key[0] == () or owner.get(key[0][0]) == w):
                mm[g_] = mpos[key]
            elif key[0] == ():                                    # a main message seen by a fork worker
                mm[g_] = mpos.get(key, -1)
        mmap[w] = mm

    # ---- permutations: per segment, kept perms (main: segment 0; fork f: its owner) in the region order
    tagname = [s["tagnames"] for s in segs]
    pmap = [np.full(s["ins"].shape[0], -1, dtype=np.int64) for s in segs]
    keep_order = []                                               # (segment, perm index)
    # the main segment's region boundaries in permutations
    bound = {}
    for region, on, pn, *_ in m0["log"]:
        if on is not None and region not in bound:
            bound[region] = pn
    main_perms = lambda w: np.flatnonzero(np.array([tagname[w][t] == () for t in segs[w]["tags"]], dtype=bool)) \
        if len(segs[w]["tags"]) else np.zeros(0, dtype=np.int64)
    m0_main = main_perms(0)
    pos = 0
    nxt = 0                                                       # next main perm of segment 0 to place
    for region in timeline:
        if region in MAIN:
            continue
        # segment 0's main perms before this fork's region starts
        end = bound[region]
        while nxt < len(m0_main) and m0_main[nxt] < end:
            keep_order.append((0, int(m0_main[nxt])))
            nxt += 1
        w = owner[region]
        tw = np.array([tagname[w][t] == (region,) for t in segs[w]["tags"]], dtype=bool)
        keep_order += [(w, int(t)) for t in np.flatnonzero(tw)]
    keep_order += [(0, int(t)) for t in m0_main[nxt:]]
    for i, (w, t) in enumerate(keep_order):
        pmap[w][t] = i
    # a fork worker's main perms are segment 0's (the same main transcript, up to the worker's stop)
    for w in range(1, len(segs)):
        mw = main_perms(w)
        assert len(mw) <= len(m0_main)
        pmap[w][mw] = pmap[0][m0_main[:len(mw)]]
        assert np.array_equal(segs[w]["ins"][mw[:8]] if len(mw) else segs[w]["ins"][:0],
                              segs[0]["ins"][m0_main[:min(8, len(mw))]]), "main transcripts differ"

    # ---- digests: bytes -> merged ids (from the segment whose perms made them)
    def remap_ids(w, ids, imp=None):
        ids = np.asarray(ids, dtype=np.int64)
        kd, pl = R.kind_of(ids), R.payload(ids)
        out = ids.copy()
        o = kd == R.O
        out[o] = R.vid(R.O, 16 * pmap[w][pl[o] >> 4] + (pl[o] & 15))
        assert not (pmap[w][pl[o] >> 4] < 0).any(), "an id of a dropped permutation"
        for kk in (R.M, R.W, R.H):
            s_ = kd == kk
            if s_.any():
                gi = mmap[w][pl[s_] >> 32]
                assert (gi >= 0).all(), "a message of another segment"
                out[s_] = R.vid(kk, (gi << 32) | (pl[s_] & 0xFFFFFFFF))
        s_ = kd == R.IMP
        if s_.any():
            out[s_] = imp[w][pl[s_]]
        return out
    dig = {}
    for w, s in enumerate(segs):
        for b, ids in s["digests"].items():
            o = R.payload(ids) >> 4
            if (R.kind_of(ids) == R.O).all() and (pmap[w][o] >= 0).all():
                dig.setdefault(b, remap_ids(w, ids))
    imp = []
    for w, s in enumerate(segs):
        tab = np.zeros(8 * len(s["imports"]), dtype=np.int64)
        for b, k0 in s["imports"]:
            assert b in dig, f"segment {w}: a digest no segment made"
            tab[k0:k0 + len(dig[b])] = dig[b]
        imp.append(tab)
    ins = np.zeros((len(keep_order), 16), dtype=np.int64)
    alt = np.full((len(keep_order), 16), -1, dtype=np.int64)
    sel = np.full((len(keep_order), 2), -1, dtype=np.int64)
    has_spg = all("spg" in s for s in segs)               # segments recorded without sponge tags: refused by coverage
    spg = np.zeros(len(keep_order), dtype=bool)
    for w, s in enumerate(segs):
        idx = np.flatnonzero(pmap[w] >= 0)
        own_ = [i for i in idx if keep_order[pmap[w][i]][0] == w]
        if not own_:
            continue
        own_ = np.array(own_)
        dst = pmap[w][own_]
        ins[dst] = remap_ids(w, s["ins"][own_].reshape(-1), imp).reshape(-1, 16)
        a_ = s["alt"][own_]
        has = a_ >= 0
        if has.any():
            alt[dst] = np.where(has, remap_ids(w, np.where(has, a_, 0).reshape(-1), imp).reshape(-1, 16), -1)
        sel[dst] = s["sel"][own_]
        if has_spg:
            spg[dst] = s["spg"][own_]
    log(f"  [merge] permutations {len(keep_order):,} (main {len(m0_main):,}), messages {len(morder):,}")

    # ---- draws: main from segment 0, each fork's from its owner (order: main, then forks in region order)
    dpos, draws = {}, []
    for w, s in enumerate(segs):
        for di, (tag, k) in enumerate(s["draw_tags"]):
            if (tag == () and w == 0) or (tag != () and owner.get(tag[0]) == w):
                dpos[(w, di)] = None
    dorder = [(0, di) for di, (t, _) in enumerate(m0["draw_tags"]) if t == ()]
    for f in forks:
        w = owner[f]
        dorder += [(w, di) for di, (t, _) in enumerate(segs[w]["draw_tags"]) if t == (f,)]
    dmap = [dict() for _ in segs]
    for i, (w, di) in enumerate(dorder):
        dmap[w][di] = i
        ids, k, vals = segs[w]["draws"][di]
        draws.append((remap_ids(w, ids, imp).tolist(), k, vals))
    # a fork worker's main draws are segment 0's (in order)
    for w in range(1, len(segs)):
        mdi = [di for di, (t, _) in enumerate(segs[w]["draw_tags"]) if t == ()]
        m0d = [di for di, (t, _) in enumerate(m0["draw_tags"]) if t == ()]
        for a_, b_ in zip(mdi, m0d):
            dmap[w][a_] = dmap[0][b_]

    rt = Merged()
    rt.label, rt.statement = m0["label"], m0["statement"]
    perms = R.Perms()
    perms.ins, perms.alt, perms.sel, perms.n = [ins], [alt], [sel], ins.shape[0]
    perms.tags = [((), ins.shape[0])]
    perms.spg = [spg] if has_spg else []                  # none: p2chip.coverage refuses the recording
    rt.perms, rt.draws = perms, draws
    rt.bits = [(nb, remap_ids(0, ids.reshape(-1), imp).reshape(ids.shape), qs) for nb, ids, qs in m0["bits"]]
    rt.grinds = [(remap_ids(0, ids, imp).tolist(), b) for ids, b in m0["grinds"]]
    rt.roots = [(remap_ids(0, h.reshape(-1), imp).reshape(h.shape), int(mmap[0][m]), s_) for h, m, s_ in m0["roots"]]
    sh = Merged()
    sh.order, sh.perms = morder, perms
    sh.pinned = merge_pins(segs, owner, mmap)
    sh.mform, sh.absorbed, sh.grind_msgs = merge_forms(segs, owner, mmap)
    rt.sh = sh

    # ---- the algebra: each segment's ops (own regions) in region order, imports linked to exported nodes
    import os
    g = (merge_alg if os.environ.get("ZK_MERGE_PY") else merge_alg_vec)(segs, owner, timeline, mmap, dmap, log)
    g.rt = rt
    rt.alg = g
    return rt, g


def merge_forms(segs, owner, mmap):
    """The message forms, absorbed messages and proof-of-work nonce messages of the merged recording
    (p2chip.coverage), each message's from the segment that owns it (main: segment 0; fork f: owner[f]), under
    its merged index.  (None, None, None) when a segment was recorded without them (coverage refuses)."""
    if not all("mform" in s for s in segs):
        return None, None, None
    mform, absorbed, grind = {}, set(), set()
    for w, s in enumerate(segs):
        order = s["order"]

        def own(m):
            key = order[m]
            return (w == 0) if key[0] == () else owner.get(key[0][0]) == w
        for m, v in s["mform"].items():
            if own(m):
                gi = int(mmap[w][m])
                assert gi >= 0, f"merge: message {order[m]} unmapped"
                if gi in mform and mform[gi] != tuple(v):
                    raise RuntimeError(f"merge: message {order[m]} with two forms")
                mform[gi] = tuple(v)
        absorbed |= {int(mmap[w][m]) for m in s["absorbed"] if own(m)}
        grind |= {int(mmap[w][m]) for m in s["grind_msgs"] if own(m)}
    return mform, absorbed, grind


def merge_pins(segs, owner, mmap):
    """The pinned messages of the merged recording (p2rec.pin_caps, pin_bytes): each message's pin from the segment
    that owns it (main: segment 0; fork f: owner[f]), under its merged index.  Refused: a fork worker's pin of a main
    message that segment 0 lacks or pins with other words, or one merged index pinned with two values."""
    out = {}
    for w, s in enumerate(segs):
        for m, v in s["pinned"].items():
            key = s["order"][m]
            gi = int(mmap[w][m])
            v = np.asarray(v, dtype=np.int64)
            if key[0] == ():
                if w == 0:
                    out[gi] = v
                continue
            if owner.get(key[0][0]) != w:
                continue                                  # a fork this worker did not record (plain): no pins
            assert gi >= 0, f"pinned fork message {key} unmapped"
            if gi in out and not np.array_equal(out[gi], v):
                raise RuntimeError(f"merge: message {key} pinned with two values")
            out[gi] = v
    for w, s in enumerate(segs[1:], 1):                   # main pins of fork workers must be segment 0's
        for m, v in s["pinned"].items():
            if s["order"][m][0] == ():
                gi = int(mmap[w][m])
                if gi < 0 or gi not in out or not np.array_equal(out[gi], np.asarray(v, dtype=np.int64)):
                    raise RuntimeError(f"merge: segment {w} pins main message {s['order'][m]} unlike segment 0")
    return out


def _ranges(s, region):
    """(op start, op end, list start, list end, assert start, assert end) of a segment's region (own)."""
    out = []
    st = None
    for reg, on, pn, no, nl, na in s["log"]:
        if reg == region and on:
            st = (no, nl, na)
        elif reg == region and on is None and st is not None:
            out.append((st[0], no, st[1], nl, st[2], na))
            st = None
    if st is not None:                                            # the run ended in this region
        out.append((st[0], len(s["k"]), st[1], len(s["lists"]), st[2], len(s["asserts"])))
    return out


def merge_alg(segs, owner, timeline, mmap, dmap, log):
    from array import array
    nm = [np.full(len(s.get("k", ())), -1, dtype=np.int64) for s in segs]
    lmap = [np.full(len(s.get("lists", ())), -1, dtype=np.int64) for s in segs]
    # exports: value -> (segment, node), the earliest segment first (region order)
    exports = {}
    pieces = []                                                   # (segment, op range, list range, assert range)
    for region in timeline:
        ws = [0] if region in (b"prefix", b"finish", b"finish.tail", b"tail") else [owner[region]]
        for w in ws:
            for r in _ranges(segs[w], region):
                pieces.append((w, r, region))
    out = A.OpStore()
    lists, asserts = [], []
    strkeys = []
    nres = nunres = 0
    unres = collections.Counter()
    _SRC = A._SRC
    slot_now = {}                                                 # slot -> merged node (latest export)
    exp_of = {(w, reg): e for w, s in enumerate(segs) for reg, e in s.get("slot_exp", [])}
    for w, (o0, o1, l0, l1, a0, a1), region in pieces:
        s = segs[w]
        simp = s.get("slot_imp", {})
        for v, n in s["byval"].items():
            if o0 <= n < o1:
                exports.setdefault(v, (w, n))
        k, d, a, b, sc = s["k"], s["d"], s["a"], s["b"], s["s"]
        # lists of this piece (block sums): node lists remapped once their nodes are
        for i in range(o0, o1):
            kind = A._KNAME[int(k[i])]
            D = int(d[i])
            if kind == "const":
                val = tuple(int(x) for x in s["cpool"][8 * int(a[i]):8 * int(a[i]) + D])
                sl = simp.get(i)
                if sl is not None and sl[0] == "ck":              # a claim by position: its export, if the value agrees
                    got = slot_now.get(sl)
                    if got is not None and got[1] == val and got[0] >= 0:
                        nm[w][i] = got[0]
                        nres += 1
                        continue
                    if not _LAX:                                  # (no silent by-value fallback)
                        raise RuntimeError(f"segment {w}: claim slot {sl} " + ("has no export" if got is None else
                                           "export disagrees with the import") + f" (value {val})")
                    sl = None                                     # (ZK_MERGE_LAX=1: by value, as before)
                if sl is not None:                                # a finish group's inherited accumulator
                    if sl in slot_now:
                        nm[w][i] = slot_now[sl]
                        nres += 1
                        continue
                    assert not any(val), f"segment {w}: accumulator slot {sl} with no exporter and value {val}"
                    nm[w][i] = len(out)
                    out.append(("const", D, val))
                    continue
                src = exports.get(val) if _linkable(val) else None
                if src is not None and src[0] != w and nm[src[0]][src[1]] >= 0:
                    nm[w][i] = nm[src[0]][src[1]]
                    nres += 1
                    continue
                if D == 8 and _linkable(val[:4]) and not any(val[4:]):
                    src = exports.get(val[:4])
                    if src is not None and src[0] != w and nm[src[0]][src[1]] >= 0:
                        nm[w][i] = len(out)
                        out.append(("emb", 8, (int(nm[src[0]][src[1]]),)))
                        nres += 1
                        continue
                if A._random(val):
                    unres[val] += 1
                nm[w][i] = len(out)
                out.append(("const", D, val))
                continue
            if kind == "src":
                srcs = []
                for j in range(int(a[i]), int(a[i]) + int(b[i])):
                    c = A._SNAME[int(s["lk"][j])]
                    key, idx = int(s["lkey"][j]), int(s["lidx"][j])
                    if c == "m":
                        key = int(mmap[w][key])
                        assert key >= 0
                    elif c == "x":
                        key = dmap[w][key]
                    elif c in ("s", "p"):
                        key = s["strkeys"][key]
                    srcs.append((c, key, idx))
                nm[w][i] = len(out)
                out.append(("src", D, srcs))
                continue
            rn = lambda x: int(nm[w][int(x)])
            if kind == "smul":
                args = (rn(a[i]), int(sc[i]))
            elif kind in ("emb", "neg", "inv"):
                args = (rn(a[i]),)
            elif kind == "sacc":
                lb = int(b[i])
                if lmap[w][lb] < 0:
                    lmap[w][lb] = len(lists)
                    lists.append([rn(x) for x in s["lists"][lb]])
                args = (rn(a[i]) if int(a[i]) >= 0 else -1, int(lmap[w][lb]), int(sc[i]), s["lskey"][lb])  # -1: first
            elif kind == "spick":
                lb = int(a[i])
                if lmap[w][lb] < 0:
                    lmap[w][lb] = len(lists)
                    lists.append([rn(x) for x in s["lists"][lb]])
                args = (int(lmap[w][lb]), int(sc[i]), s["lskey"][lb])
            else:
                args = (rn(a[i]), rn(b[i]))
            if kind in ("add", "sub", "mul", "bmul", "smul", "emb", "neg", "inv") or (kind == "sacc" and int(a[i]) >= 0):
                assert args[0] >= 0 and (kind not in ("add", "sub", "mul", "bmul") or args[1] >= 0), \
                    f"segment {w}: op {i} ({kind}) reads a node of no segment"
            nm[w][i] = len(out)
            out.append((kind, D, args))
        for x, y in s["asserts"][a0:a1]:
            asserts.append((int(nm[w][x]), int(nm[w][y])))
        for sl, nd in exp_of.get((w, region), {}).items():          # the group's accumulators, for the next
            if isinstance(nd, tuple):                                  # a claim position: (node, value)
                if int(nm[w][nd[0]]) >= 0:
                    slot_now[sl] = (int(nm[w][nd[0]]), nd[1])
                continue
            slot_now[sl] = int(nm[w][nd])
    nunres = sum(unres.values())
    log(f"  [merge] algebra {len(out):,} ops, {nres:,} imports linked, {nunres:,} random constants left "
        f"({len(unres):,} values)")
    g = Merged()
    g.ops, g.asserts, g.lists = out, asserts, lists
    g.unresolved = unres
    return g


def lookup_values(segs):
    """Every value the merge may look up among the exports (a superset of the constants merge_alg_vec
    resolves by value: random-looking ones, and the first halves of random-looking 8-limb ones): the exports
    of other values are never read, so the merge keeps only these (a full GLM's exports are ~10^8)."""
    CONST = A._KIND["const"]
    need = set()
    for s in segs:
        if "k" not in s:
            continue
        ci = np.flatnonzero(np.asarray(s["k"]) == CONST)
        if not len(ci):
            continue
        rows = np.asarray(s["cpool"]).reshape(-1, 8)[np.asarray(s["a"])[ci]]
        Dv = np.asarray(s["d"])[ci].astype(np.int64)
        big = (rows > (1 << 20)) & (rows < P - (1 << 20))
        nzc = np.count_nonzero(rows, axis=1)
        rnd = (nzc >= 2) | ((nzc == 1) & big.any(axis=1))
        nz4 = np.count_nonzero(rows[:, :4], axis=1)
        rnd4 = ((nz4 >= 2) | ((nz4 == 1) & big[:, :4].any(axis=1))) & ~rows[:, 4:].any(axis=1) & (Dv == 8)
        for D in np.unique(Dv[rnd]).tolist():
            need.update(map(tuple, rows[rnd & (Dv == D), :D].tolist()))
        need.update(map(tuple, rows[rnd4, :4].tolist()))
    return need


def merge_alg_vec(segs, owner, timeline, mmap, dmap, log):
    """merge_alg with each piece's ops remapped by numpy (the per-op Python loop takes hours at full GLM
    scale); constants are resolved one by one (imports: slots, then exported values), the rest in arrays."""
    from array import array
    K_ = A._KIND
    CONST, SRC, EMB, SACC, SPICK, SMUL = K_["const"], K_["src"], K_["emb"], K_["sacc"], K_["spick"], K_["smul"]
    BIN = np.array([K_[x] for x in ("add", "sub", "mul", "bmul")])
    UN = np.array([K_[x] for x in ("emb", "neg", "inv")])
    nm = [np.full(len(s.get("k", ())), -1, dtype=np.int64) for s in segs]
    lmap = [np.full(len(s.get("lists", ())), -1, dtype=np.int64) for s in segs]
    pieces = []
    for region in timeline:
        ws = [0] if region in (b"prefix", b"finish", b"finish.tail", b"tail") else [owner[region]]
        for w in ws:
            for r in _ranges(segs[w], region):
                pieces.append((w, r, region))
    # per segment: exports sorted by node, draw and statement-key maps as arrays
    need = lookup_values(segs)
    log(f"  [merge] {len(need):,} values looked up by value")
    bv = []
    for s in segs:
        items = [(v, n) for v, n in s.get("byval", {}).items() if v in need]
        nodes = np.array([n for _, n in items], dtype=np.int64)
        o = np.argsort(nodes, kind="stable")
        bv.append(([items[i][0] for i in o], nodes[o]))
    dmapa = []
    for w, s in enumerate(segs):
        arr = np.full(len(s["draw_tags"]), -1, dtype=np.int64)
        for di, v in dmap[w].items():
            arr[di] = v
        dmapa.append(arr)
    strkeys, skmap = [], []
    for s in segs:
        mm = []
        for nme in s.get("strkeys", []):
            if nme not in strkeys:
                strkeys.append(nme)
            mm.append(strkeys.index(nme))
        skmap.append(np.array(mm, dtype=np.int64))
    ok_, od, oa, ob, os_ = [], [], [], [], []                     # output op arrays, per piece
    cpool, lk_o, lkey_o, lidx_o = [], [], [], []
    ncp = npl = nout = 0
    lists, lskey, asserts = [], {}, []
    exports, slot_now = {}, {}
    nck = 0                                                       # claim slots linked by value (ZK_MERGE_LAX=1 only)
    nbv = 0                                                       # constants linked by value (slots included)
    exp_of = {(w, reg): e for w, s in enumerate(segs) for reg, e in s.get("slot_exp", [])}
    nres = 0
    unres = collections.Counter()
    for w, (o0, o1, l0, l1, a0, a1), region in pieces:
        s = segs[w]
        simp = s.get("slot_imp", {})
        vals, nodes = bv[w]
        lo, hi = np.searchsorted(nodes, o0), np.searchsorted(nodes, o1)
        for j in range(lo, hi):
            exports.setdefault(vals[j], (w, int(nodes[j])))
        K = s["k"][o0:o1].astype(np.int64)
        Dv = s["d"][o0:o1].astype(np.int64)
        Aa, Bb, Ss = s["a"][o0:o1].copy(), s["b"][o0:o1].copy(), s["s"][o0:o1].copy()
        n = o1 - o0
        target = np.full(n, -1, dtype=np.int64)                   # resolved imports: the merged node (op dropped)
        embt = {}                                                  # local index -> merged node of an emb import
        pool = s["cpool"]
        ci = np.flatnonzero(K == CONST)
        # constants worth a lookup: slot placeholders, and random-looking values (alg._random, vectorized;
        # the pool's padding limbs are zero) or 8-limb values whose first half is
        rows = pool.reshape(-1, 8)[Aa[ci]] if len(ci) else np.zeros((0, 8), dtype=np.int64)
        big = (rows > (1 << 20)) & (rows < P - (1 << 20))
        nzc = np.count_nonzero(rows, axis=1)
        rnd = (nzc >= 2) | ((nzc == 1) & big.any(axis=1))
        nz4 = np.count_nonzero(rows[:, :4], axis=1)
        rnd4 = ((nz4 >= 2) | ((nz4 == 1) & big[:, :4].any(axis=1))) & ~rows[:, 4:].any(axis=1) & (Dv[ci] == 8)
        slot_i = np.array([gi - o0 for gi in simp if o0 <= gi < o1], dtype=np.int64)
        look = np.zeros(len(ci), dtype=bool)
        look[rnd | rnd4] = True
        if len(slot_i):
            look[np.searchsorted(ci, slot_i)] = True
        for i in ci[look].tolist():
            D = int(Dv[i])
            row = int(Aa[i])
            val = tuple(int(x) for x in pool[8 * row:8 * row + D])
            gi = o0 + i
            sl = simp.get(gi)
            must = False
            if sl is not None and sl[0] == "ck":                  # a claim by position: its export, if the value agrees
                got = slot_now.get(sl)
                if got is not None and got[1] == val and got[0] >= 0:
                    target[i] = got[0]
                    nres += 1
                    continue
                if not _LAX:                                      # (by position only, never by value)
                    raise RuntimeError(f"segment {w}: claim slot {sl} " + ("has no export" if got is None else
                                       "export disagrees with the import") + f" (value {val})")
                must = True                                       # (ZK_MERGE_LAX=1: by value, as before)
            elif sl is not None:
                if sl in slot_now:
                    target[i] = slot_now[sl]
                    nres += 1
                else:
                    assert not any(val), f"segment {w}: accumulator slot {sl} with no exporter and value {val}"
                continue
            src = exports.get(val) if _linkable(val) else None
            if src is not None and src[0] != w and nm[src[0]][src[1]] >= 0:
                target[i] = nm[src[0]][src[1]]
                nres += 1
                nck += must
                nbv += 1
                continue
            if D == 8 and _linkable(val[:4]) and not any(val[4:]):
                src = exports.get(val[:4])
                if src is not None and src[0] != w and nm[src[0]][src[1]] >= 0:
                    embt[i] = int(nm[src[0]][src[1]])
                    nres += 1
                    nck += must
                    nbv += 1
                    continue
            if must:                                              # (never a silent constant)
                raise RuntimeError(f"segment {w}: claim slot {sl} unresolved by position and by value (value {val})")
            if A._random(val):
                unres[val] += 1
        keep = target < 0
        ids = nout + np.cumsum(keep) - 1
        loc = np.where(keep, ids, target)
        nm[w][o0:o1] = loc
        rn = nm[w]
        # operands
        kk = K.copy()
        isb = np.isin(K, BIN)
        Aa[isb], Bb[isb] = rn[Aa[isb]], rn[Bb[isb]]
        isu = np.isin(K, UN) | (K == SMUL)
        Aa[isu] = rn[Aa[isu]]
        sacc = K == SACC
        pa = sacc & (Aa >= 0)
        Aa[pa] = rn[Aa[pa]]
        for i, t in embt.items():                                  # a constant made an embedding of an export
            kk[i], Aa[i], Bb[i] = EMB, t, 0
        # lists of the block sums (sacc b, spick a)
        for lb in np.unique(np.concatenate([Bb[sacc], Aa[K == SPICK]])).tolist():
            if lmap[w][lb] < 0:
                lmap[w][lb] = len(lists)
                lists.append([int(rn[x]) for x in s["lists"][lb]])
                lskey[len(lists) - 1] = s["lskey"][lb]
        Bb[sacc] = lmap[w][Bb[sacc]]
        sp = K == SPICK
        Aa[sp] = lmap[w][Aa[sp]]
        # constants kept: their pool rows
        cst = (K == CONST) & keep
        cst[list(embt)] = False
        crow = Aa[cst]
        cpool.append(pool.reshape(-1, 8)[crow])
        Aa[cst] = ncp + np.arange(len(crow))
        ncp += len(crow)
        # sources: their pool entries, keys remapped
        sr = (K == SRC) & keep
        st0, cnt = Aa[sr], Bb[sr]
        idx = np.repeat(st0, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        lk, lkey, lidx = s["lk"][idx].astype(np.int64), s["lkey"][idx].copy(), s["lidx"][idx].copy()
        for c, code in A._SRC.items():
            m = lk == code
            if not m.any():
                continue
            if c == "m":
                lkey[m] = mmap[w][lkey[m]]
                assert (lkey[m] >= 0).all()
            elif c == "x":
                lkey[m] = dmapa[w][lkey[m]]
                assert (lkey[m] >= 0).all()
            elif c in ("s", "p"):
                lkey[m] = skmap[w][lkey[m]]
        lk_o.append(lk.astype(np.int8))
        lkey_o.append(lkey)
        lidx_o.append(lidx)
        Aa[sr] = npl + np.cumsum(cnt) - cnt
        npl += int(cnt.sum())
        ok_.append(kk[keep].astype(np.int8))
        od.append(Dv[keep].astype(np.int8))
        oa.append(Aa[keep])
        ob.append(Bb[keep])
        os_.append(Ss[keep])
        nout += int(keep.sum())
        if a1 > a0:
            asr = np.asarray(s["asserts"][a0:a1], dtype=np.int64).reshape(-1, 2)
            asserts += [tuple(x) for x in rn[asr].tolist()]
        for sl, nd in exp_of.get((w, region), {}).items():
            if isinstance(nd, tuple):                                  # a claim position: (node, value)
                if int(rn[nd[0]]) >= 0:
                    slot_now[sl] = (int(rn[nd[0]]), nd[1])
                continue
            slot_now[sl] = int(rn[nd])
    out = A.OpStore()
    cat = lambda xs, t: np.concatenate(xs).astype(t) if xs else np.zeros(0, dtype=t)
    for f, xs, t, code in (("k", ok_, np.int8, "b"), ("d", od, np.int8, "b"), ("a", oa, np.int64, "q"),
                           ("b", ob, np.int64, "q"), ("s", os_, np.int64, "q"), ("lk", lk_o, np.int8, "b"),
                           ("lkey", lkey_o, np.int64, "q"), ("lidx", lidx_o, np.int64, "q")):
        setattr(out, f, array(code, cat(xs, t).tobytes()))
    out.cpool = array("q", (np.concatenate(cpool) if cpool else np.zeros((0, 8), np.int64)).astype(np.int64).tobytes())
    out.lskey, out.strkeys = lskey, strkeys
    log(f"  [merge] algebra {len(out):,} ops, {nres:,} imports linked ({nbv:,} by value, {nck:,} of them claim slots), {sum(unres.values()):,} random constants left "
        f"({len(unres):,} values)")
    g = Merged()
    g.ops, g.asserts, g.lists = out, asserts, lists
    g.unresolved = unres
    return g
