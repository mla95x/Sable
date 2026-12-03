"""The algebra chip of the recursive verifier (layer 1): proves the op DAG of alg.py (the main
verifier's F4 / F8 arithmetic and its assertions).

Memory (LogUp, as in trxchip): a node's value is written as (VAL, node, half, 4 limbs), half 1 only
for F8 nodes, with its read count as multiplicity.  Domains, one row per (node, half) unless noted:
  lin      c = alpha a + beta b limbwise, public alpha, beta (add, sub, neg, smul by a public scalar,
           the F4 -> F8 embedding, and constants: alpha = beta = 0 plus a public offset)
  mul4     one row per F4 product: c = a b (four degree-2 constraints)
  mul8     one row per F8 product (eight degree-2 constraints over 16 inputs)
  bmul     c = a x for an F8 node a and a base node x (an F8 node whose limbs 1..7 are 0)
  inv      one row per inverse: c (a c - 1) = 0 and a (a c - 1) = 0 (so c = 1 / a, or c = 0 = a)
  src      a node whose limbs are message elements (MVAL, msg, k, v), written by the message-element
           gadgets from their canonical bytes, challenge coordinates (CHALV, draw, m, v), relayed from
           the transcript chip's (CHAL, draw, m, v), query-position bits (QBIT, qi, b, bit) of the
           Merkle chip, statement bits (public inputs: a public column the layer-1 verifier computes
           from the statement), or zero
  relay    one row per challenge coordinate read: reads CHAL once, writes CHALV with its read count
  assert   reads (VAL, a, h, l) and (VAL, b, h, l) into the same columns"""
import os
import numpy as np
from ..field import P
from .. import domain as dm
from . import trxchip as T
from . import gsort
from .arrdict import ArrDict
from .trxchip import _dev, _nb, _pub
from .alg import evaluate_fast
from .mrkchip import QBIT_TAG

VAL_TAG, MVAL_TAG, CHALV_TAG = 82, 83, 84
_SRC_TAG = {"m": MVAL_TAG, "x": CHALV_TAG, "q": QBIT_TAG}


def _size(n):
    return 1 << max(2, _nb(n))


# node indices enter the VAL memory as two identifier components (lo, hi) = (n mod 2^30, n >> 30), each below p
# (docs/zk/setup-checks.md); the bound is dagdev's uint32 node ids (hi < 4)
NID_BITS = 30
NODE_MAX = 1 << 32


def node_bound(n):
    """Refuse a recording whose node indices would not be identifiers below the bound (the GLM 16K
    recording has 2,291,133,760 nodes > p, so single-component identifiers would alias node n + p with node n)."""
    if n >= NODE_MAX:                   # (dagdev's 0xFFFFFFFF is its "no node": ids stay below it)
        raise ValueError(f"algchip: {n:,} algebra nodes: node identifiers must stay below {NODE_MAX:,} "
                         "(docs/zk/setup-checks.md)")


class APlan:
    """Rows of every domain from the op DAG g (alg.Alg, its arrays), constants merged by value.
    Row tables are arrays: lin (n, h, a, b, alpha, beta, ha; ha < 0: constant half -1 - ha), mul4 /
    mul8 / bmul (n, a, b), inv (n, a), src (n, h) with limbs (Ns, 4, 3) (kind code, key, index),
    asserts (a, b); sel: the block-sum ops (few)."""

    # structure-only arrays of the domains, computed once per shape (precompute: saved with the plans)
    def memo(self, key, fn):
        m = self.__dict__.setdefault("_memo", {})
        if key not in m:
            m[key] = fn()
        return m[key]

    def precompute(self):
        """Fill the memo before saving: the op DAG's evaluation arrays and the domains' public columns."""
        from .alg import _dag_arrays
        _dag_arrays(self.g)
        # the static domains' narrowed public columns (_pub_static): built once with placeholder witness data
        sizes = {lin_domain: len(self.lin), mul4_domain: len(self.mul4), mul8_domain: len(self.mul8),
                 bmul_domain: len(_bmul_rows(self)), inv_domain: len(self.inv), src_domain: len(self.src)}
        h = T.HOST[0]
        T.HOST[0] = True
        try:
            st = getattr(getattr(self.g, "rt", None), "statement", None)
            for dom, n in sizes.items():
                z = np.zeros(_size(n), dtype=np.uint8).view(T.Reduced)
                if dom is src_domain:            # (its statement bits are per proof: not memoized)
                    dom(self, _Zeros(z), statement=st)
                else:
                    dom(self, _Zeros(z))
        finally:
            T.HOST[0] = h
        for k in ("lin_pub", "src_pub"):           # only their narrowed columns are kept (memo "pub")
            self._memo.pop(k, None)

    def __init__(self, g, lay):
        """lay: the transcript layout (its draws: every challenge coordinate is relayed)."""
        from .alg import _KIND, _SRC
        self.g = g
        self.vocab = getattr(lay, "vocab", None)      # the model's vocabulary (llm.verify, recorded): stmtmap's range
        kind, Dn, A, B, S = g.ops.arrays()
        N = len(kind)
        node_bound(N)
        K = {k: kind == v for k, v in _KIND.items()}
        D = Dn.astype(np.int64)
        self.D = D
        # constants merged by (D, value)
        rep = np.arange(N)
        cn = np.flatnonzero(K["const"])
        if len(cn):
            pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8)
            key = np.concatenate([D[cn, None], pool[A[cn]]], axis=1)
            _, first, inv = gsort.unique(key, axis=0, return_index=True, return_inverse=True)
            rep[cn] = cn[first[inv.reshape(-1)]]
        self.rep = rep
        canon = ~K["const"] | (rep == np.arange(N))
        reads = np.zeros((N, 2), dtype=np.int64)

        def rd(nodes, halves=None):
            nodes = rep[np.asarray(nodes, dtype=np.int64)]
            if halves is None:
                np.add.at(reads, (nodes, 0), 1)
                h1 = nodes[D[nodes] == 8]
                np.add.at(reads, (h1, 1), 1)
            else:
                np.add.at(reads, (nodes, 0), 1)

        def per_half(n, cols):
            """Rows for both halves of F8 nodes: [(n, h) + cols] as arrays."""
            n = np.asarray(n)
            out = [np.stack([n, np.zeros_like(n)] + [np.asarray(c) for c in cols], axis=1)]
            n8 = D[n] == 8
            if n8.any():
                out.append(np.stack([n[n8], np.ones(n8.sum(), dtype=np.int64)] + [np.asarray(c)[n8] for c in cols], axis=1))
            return np.concatenate(out) if out else np.zeros((0, 2 + len(cols)), dtype=np.int64)
        lin = []
        for kname, beta in (("add", 1), ("sub", P - 1)):
            n = np.flatnonzero(K[kname])
            ra, rb = rep[A[n]], rep[B[n]]
            rows = per_half(n, [ra, rb, np.ones_like(n), np.full_like(n, beta), np.zeros_like(n)])
            rows[:, 6] = rows[:, 1]                               # ha = h
            lin.append(rows)
            rd(A[n]), rd(B[n])
        n = np.flatnonzero(K["neg"] | K["smul"])
        sv = np.where(K["neg"][n], P - 1, S[n])
        rows = per_half(n, [rep[A[n]], rep[A[n]], sv, np.zeros_like(n), np.zeros_like(n)])
        rows[:, 6] = rows[:, 1]
        lin.append(rows)
        rd(A[n][sv != 0])
        n = np.flatnonzero(K["emb"])
        z = np.zeros_like(n)
        lin.append(np.stack([n, z, rep[A[n]], rep[A[n]], z + 1, z, z], axis=1))
        lin.append(np.stack([n, z + 1, rep[A[n]], rep[A[n]], z, z, z], axis=1))
        rd(A[n])
        n = np.flatnonzero(K["const"] & canon)
        rows = per_half(n, [n, n, np.zeros_like(n), np.zeros_like(n), np.zeros_like(n)])
        rows[:, 6] = -1 - rows[:, 1]                              # constant half h
        lin.append(rows)
        self.lin = np.concatenate(lin).astype(np.int64)
        n = np.flatnonzero(K["mul"])
        mrows = np.stack([n, rep[A[n]], rep[B[n]]], axis=1)
        self.mul4, self.mul8 = mrows[D[n] == 4], mrows[D[n] == 8]
        rd(A[n]), rd(B[n])
        n = np.flatnonzero(K["bmul"])
        self.bmul = np.stack([n, rep[A[n]], rep[B[n]]], axis=1)
        rd(A[n]), rd(B[n], [0])
        n = np.flatnonzero(K["inv"])
        assert (D[n] == 4).all(), "inverses in F8"
        self.inv = np.stack([n, rep[A[n]]], axis=1)
        rd(A[n])
        # sources: per (node, half) four limbs (kind code, key, index) from the limb pool
        n = np.flatnonzero(K["src"])
        lk = np.frombuffer(g.ops.lk, dtype=np.int8).astype(np.int64) if len(g.ops.lk) else np.zeros(0, np.int64)
        lkey = np.frombuffer(g.ops.lkey, dtype=np.int64) if len(g.ops.lkey) else np.zeros(0, np.int64)
        lidx = np.frombuffer(g.ops.lidx, dtype=np.int64) if len(g.ops.lidx) else np.zeros(0, np.int64)
        sh = per_half(n, [A[n]])                                  # (n, h, pool start)
        self.src = sh[:, :2]
        pos = sh[:, 2:3] + 4 * sh[:, 1:2] + np.arange(4)[None]
        self.src_lim = np.stack([lk[pos], lkey[pos], lidx[pos]], axis=2) if len(pos) else np.zeros((0, 4, 3), np.int64)
        # block sums
        self.sel = []
        seen = set()
        prevs, lists = [], []                                      # their reads, counted at once
        for n in np.flatnonzero(K["sacc"] | K["spick"]).tolist():
            k, _, args = g.ops[n]
            if k == "sacc":
                prev, lid, i, skey = args
                self.sel.append((n, k, rep[prev] if prev >= 0 else -1, lid, i, skey))
                if prev >= 0:
                    prevs.append(prev)
                if lid not in seen:                               # the chain reads its list once
                    seen.add(lid)
                    lists.append(lid)
            else:
                lid, kk, skey = args
                self.sel.append((n, k, -1, lid, kk, skey))       # its reads of chain nodes: per statement
        if prevs:
            rd(prevs)
        if lists:
            rd([x for lid in lists for x in g.lists[lid]])
        self.asserts = rep[np.array(g.asserts, dtype=np.int64).reshape(-1, 2)]
        rd(self.asserts[:, 0]), rd(self.asserts[:, 1])
        self.reads = reads
        # fan-out (the per-tuple LogUp lemma: an identifier's read count below p, docs/zk/setup-checks.md): the
        # VAL multiplicity of a node half is its read count, written mod p; checked here in int64 before any
        # reduction (writers.check bounds every tag's reads over all domains at setup)
        mx = int(reads.max()) if reads.size else 0
        self.max_reads = mx
        if mx >= P:
            n_, h_ = np.unravel_index(int(np.argmax(reads)), reads.shape)
            raise ValueError(f"algchip: node {int(n_)} half {int(h_)} is read {mx} >= p times (VAL fan-out)")
        # message elements, challenge coordinates and query bits the src rows read
        self.mval, self.chalv, self.qbit = {}, {}, {}
        L = self.src_lim.reshape(-1, 3)
        for code, dct in ((_SRC["m"], self.mval), (_SRC["x"], self.chalv), (_SRC["q"], self.qbit)):
            sel = L[L[:, 0] == code]
            if len(sel):
                keys, cnt = gsort.unique(sel[:, 1:], axis=0, return_counts=True)
                if dct is self.mval:                # ~10^8 entries at full scale: arrays (arrdict)
                    self.mval = ArrDict((keys[:, 0] << 32) | keys[:, 1], cnt)
                else:
                    dct.update(zip(map(tuple, keys.tolist()), cnt.tolist()))
        self.coords = [(dr, m) for dr, (_, k, _) in enumerate(lay.draws) for m in range(k)]
        cs = set(self.coords)
        assert all(key in cs for key in self.chalv)


def node_values(plan, msgs, draws, qs=None, statement=None, log=None):
    """(values (n, 8) uint32: below p, half the memory of the int64 evaluation), failing assertions.
    ZK_L1GPU=1: evaluated on the GPU (dagdev), bit-identical."""
    if os.environ.get("ZK_L1GPU", "0") != "0":
        from .dagdev import evaluate_gpu
        return evaluate_gpu(plan.g, msgs, draws, qs, statement, log=log)
    V, bad = evaluate_fast(plan.g, msgs, draws, qs, statement)
    return V.astype(np.uint32), bad


# ------------------------------------------------------------------ domains
def _limbs(d, nm, on, data):
    return [d.col(f"{nm}{j}", _dev(data[f"{nm}{j}"]) if on else None) for j in range(4)]


def _node_ids(a):
    a = np.asarray(a, dtype=np.int64)
    assert a.size == 0 or (int(a.min()) >= 0 and int(a.max()) < NODE_MAX), "algchip: node index out of range"
    return a


def _nid(pub, nm, a):
    """A node index column as the VAL identifier's first two components: public columns nm (n mod 2^30) and nm_hi
    (n >> 30), both below 2^30 < p, so distinct nodes have distinct identifiers as field elements.  a: the
    indices, or a function giving them (the static domains' memoized columns)."""
    get = a if callable(a) else (lambda: a)
    lo = lambda: _node_ids(get()) & ((1 << NID_BITS) - 1)
    hi = lambda: _node_ids(get()) >> NID_BITS
    if getattr(pub, "static", False):
        return pub(nm, lo), pub(nm + "_hi", hi)
    return pub(nm, lo()), pub(nm + "_hi", hi())


def _wr(d, pub, n, h, c, mult):
    d.lookup(VAL_TAG, *_nid(pub, "n", n), pub("h", h), *c, num=-pub("mult", mult))


def lin_domain(plan, data=None, name="alglin"):
    rows = plan.lin
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub_static(plan, d, on)
    memo = []

    def AM():                                       # the structure columns, built only when a column needs it
        if not memo:
            memo.append(_lin_pub(plan) if on and len(rows) else
                        (np.zeros((size, 12), dtype=np.int64),   # n h a b alpha beta ha ra rb k0..k3 / mult
                         np.zeros(size, dtype=np.int64)))
        return memo[0]
    A = lambda j: (lambda: AM()[0][:, j])
    live = lambda: np.arange(size) < len(rows)
    ra = lambda: (live() & (AM()[0][:, 4] != 0)).astype(np.int64)
    rb = lambda: (live() & (AM()[0][:, 5] != 0)).astype(np.int64)
    a, b, c = _limbs(d, "a", on, data), _limbs(d, "b", on, data), _limbs(d, "c", on, data)
    al, be = pub("alpha", A(4)), pub("beta", A(5))
    k = [pub(f"k{j}", A(8 + j)) for j in range(4)]
    for j in range(4):
        d.zero(c[j] - al * a[j] - be * b[j] - k[j])
    ha = pub("ha", A(6))
    d.lookup(VAL_TAG, *_nid(pub, "na", A(2)), ha, *a, num=pub("ra", ra), dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "nb", A(3)), ha, *b, num=pub("rb", rb), dynamic=True)
    _wr(d, pub, A(0), A(1), c, lambda: AM()[1])
    return d


def _lin_pub(plan):
    """lin_domain's public columns (A (size, 12), mult (size,)): structure only, memoized."""
    def mk():
        rows = plan.lin
        size = _size(len(rows))
        A = np.zeros((size, 12), dtype=np.int64)
        M = np.zeros(size, dtype=np.int64)
        if len(rows):
            L = rows
            cst = L[:, 6] < 0                         # constants: offset limbs, no operands
            A[:len(L), :7] = np.where(cst[:, None], 0, L)
            A[:len(L), :2] = L[:, :2]
            pool = np.frombuffer(plan.g.ops.cpool, dtype=np.int64).reshape(-1, 8)
            _, _, Aop, _, _ = plan.g.ops.arrays()
            hh = np.maximum(-1 - L[:, 6], 0)
            lim = np.take_along_axis(pool[np.where(cst, Aop[L[:, 0]], 0)], (4 * hh)[:, None] + np.arange(4)[None], axis=1)
            A[:len(L), 8:12] = np.where(cst[:, None], lim, 0)
            M[:len(L)] = plan.reads[L[:, 0], L[:, 1]]
        return A, M
    return plan.memo("lin_pub", mk)


def _src_pub(plan):
    """src_domain's public columns except the statement bits (A (size, 15)): structure only, memoized."""
    def mk():
        from .alg import _SRC
        rows = plan.src
        size = _size(len(rows))
        A = np.zeros((size, 15), dtype=np.int64)  # n h mult, per limb: (tag, key, idx)
        if len(rows):
            A[:len(rows), 0], A[:len(rows), 1] = rows[:, 0], rows[:, 1]
            A[:len(rows), 2] = plan.reads[rows[:, 0], rows[:, 1]]
            L = plan.src_lim
            tag = np.zeros(8, dtype=np.int64)
            for c, t in _SRC_TAG.items():
                tag[_SRC[c]] = t
            read = tag[L[:, :, 0]] != 0
            for j in range(4):
                A[:len(rows), 3 + 3 * j] = tag[L[:, j, 0]]
                A[:len(rows), 4 + 3 * j] = np.where(read[:, j], L[:, j, 1], 0)
                A[:len(rows), 5 + 3 * j] = np.where(read[:, j], L[:, j, 2], 0)
        return A
    return plan.memo("src_pub", mk)


def _f4mul_poly(a, b):
    """Limbs of a b in F4 (fe._f4m as polynomials)."""
    def f2(a0, a1, b0, b1):
        return a0 * b0 + 3 * a1 * b1, a0 * b1 + a1 * b0
    x0, x1 = f2(a[0], a[1], b[0], b[1])
    y0, y1 = f2(a[2], a[3], b[2], b[3])
    m0, m1 = f2(a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3])
    return [x0 + 3 * y1, x1 + y0, m0 - x0 - y0, m1 - x1 - y1]


def _f8mul_poly(a, b):
    A0, A1, B0, B1 = a[:4], a[4:], b[:4], b[4:]
    x, y = _f4mul_poly(A0, B0), _f4mul_poly(A1, B1)
    m = _f4mul_poly([u + v for u, v in zip(A0, A1)], [u + v for u, v in zip(B0, B1)])
    yu = [3 * y[3], y[2], y[0], y[1]]
    return [u + v for u, v in zip(x, yu)] + [mm - u - v for mm, u, v in zip(m, x, y)]


def mul4_domain(plan, data=None, name="algmul4"):
    rows = plan.mul4
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub_static(plan, d, on)
    A = np.zeros((size, 4), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and len(rows):
        A[:len(rows), :3] = rows
        A[:len(rows), 3] = plan.reads[rows[:, 0], 0]
        act[:len(rows)] = 1
    a, b, c = _limbs(d, "a", on, data), _limbs(d, "b", on, data), _limbs(d, "c", on, data)
    for j, e in enumerate(_f4mul_poly(a, b)):
        d.zero(c[j] - e)
    ac = pub("act", act)
    d.lookup(VAL_TAG, *_nid(pub, "na", A[:, 1]), 0, *a, num=ac, dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "nb", A[:, 2]), 0, *b, num=ac, dynamic=True)
    _wr(d, pub, A[:, 0], 0 * A[:, 0], c, A[:, 3])
    return d


def mul8_domain(plan, data=None, name="algmul8"):
    rows = plan.mul8
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub_static(plan, d, on)
    A = np.zeros((size, 5), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and len(rows):
        A[:len(rows), :3] = rows
        ns = rows[:, 0]
        A[:len(rows), 3], A[:len(rows), 4] = plan.reads[ns, 0], plan.reads[ns, 1]
        act[:len(rows)] = 1
    col = lambda nm: [d.col(f"{nm}{j}", _dev(data[f"{nm}{j}"]) if on else None) for j in range(8)]
    a, b, c = col("a"), col("b"), col("c")
    for j, e in enumerate(_f8mul_poly(a, b)):
        d.zero(c[j] - e)
    ac = pub("act", act)
    na, nb_, nn = _nid(pub, "na", A[:, 1]), _nid(pub, "nb", A[:, 2]), _nid(pub, "n", A[:, 0])
    for h in range(2):
        d.lookup(VAL_TAG, *na, h, *a[4 * h:4 * h + 4], num=ac, dynamic=True)
        d.lookup(VAL_TAG, *nb_, h, *b[4 * h:4 * h + 4], num=ac, dynamic=True)
        d.lookup(VAL_TAG, *nn, h, *c[4 * h:4 * h + 4], num=-pub(f"mult{h}", A[:, 3 + h]))
    return d


def _bmul_rows(plan):
    """(n, h, a, x) for both halves of every base-times-F8 product (per shape, cached)."""
    from .p2chip import _shape
    b = plan.bmul
    return _shape(plan, "alg_bmul_rows", lambda: np.concatenate([np.insert(b, 1, h, axis=1) for h in range(2)])
                  if len(b) else np.zeros((0, 4), np.int64))


def bmul_domain(plan, data=None, name="algbmul"):
    rows = _bmul_rows(plan)
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub_static(plan, d, on)
    A = np.zeros((size, 5), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and len(rows):
        A[:len(rows), :4] = rows
        A[:len(rows), 4] = plan.reads[A[:len(rows), 0], A[:len(rows), 1]]
        act[:len(rows)] = 1
    a, c = _limbs(d, "a", on, data), _limbs(d, "c", on, data)
    x = d.col("x", _dev(data["x"]) if on else None)
    for j in range(4):
        d.zero(c[j] - a[j] * x)
    ac = pub("act", act)
    h = pub("h", A[:, 1])
    d.lookup(VAL_TAG, *_nid(pub, "na", A[:, 2]), h, *a, num=ac, dynamic=True)
    # the base node: half 0 is (x, 0, 0, 0); read once per product (on the half-0 row)
    d.lookup(VAL_TAG, *_nid(pub, "nx", A[:, 3]), 0, x, 0, 0, 0, num=ac * (1 - h), dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "n", A[:, 0]), h, *c, num=-pub("mult", A[:, 4]))
    return d


def inv_domain(plan, data=None, name="alginv"):
    rows = plan.inv
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub_static(plan, d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and len(rows):
        A[:len(rows), :2] = rows
        A[:len(rows), 2] = plan.reads[A[:len(rows), 0], 0]
        act[:len(rows)] = 1
    a, c = _limbs(d, "a", on, data), _limbs(d, "c", on, data)
    e = _f4mul_poly(a, c)
    e[0] = e[0] - 1
    for u in (_f4mul_poly(c, e), _f4mul_poly(a, e)):
        for x in u:
            d.zero(x)
    ac = pub("act", act)
    d.lookup(VAL_TAG, *_nid(pub, "na", A[:, 1]), 0, *a, num=ac, dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "n", A[:, 0]), 0, *c, num=-pub("mult", A[:, 2]))
    return d


def statement_values(plan, statement):
    """Per src row and limb: the statement bit of an ("s", key, 32 r + j) limb, or the statement element
    of a ("p", key, k) limb (public inputs), else 0.  The limb positions are per shape (cached)."""
    from .p2chip import _shape
    L = plan.src_lim
    R_ = np.asarray(_shape(plan, "alg_sv_pos", lambda: _sv_pos(plan)))
    out = np.zeros(L.shape[:2], dtype=np.int64)
    of = out.reshape(-1)
    for ci, key in (np.unique(R_[:2], axis=1).T.tolist() if R_.shape[1] else ()):
        sel = (R_[0] == ci) & (R_[1] == key)
        f, idx = R_[2][sel], R_[3][sel]
        arr = np.asarray(statement[plan.g.ops.strkeys[key]], dtype=np.int64)
        of[f] = (arr[idx // 32] >> (idx % 32)) & 1 if ci == 0 else arr[idx] % P
    return out


def statement_columns(plan, statement, n):
    """The columns sv0 .. sv3 of length 2^n (statement_values' limbs, zero padded) exactly as trxchip._dev builds
    them on the host (HOST, without STORE) from those int64 limbs: each in _narrow's type for its maximum (uint8,
    uint16 or int32; the values are in [0, p)).  This proof's values are scattered into zeroed narrow columns at
    the per-shape positions (alg_sv_pos), without the 4 x 2^n int64 array and its per-column narrowing."""
    from .p2chip import _shape
    L = plan.src_lim
    assert L.shape[1] == 4 and L.shape[0] <= 1 << n, (L.shape, n)
    R_ = np.asarray(_shape(plan, "alg_sv_pos", lambda: _sv_pos(plan)))
    parts = [[] for _ in range(4)]                   # per limb: (rows, values)
    for ci, key in (np.unique(R_[:2], axis=1).T.tolist() if R_.shape[1] else ()):
        sel = (R_[0] == ci) & (R_[1] == key)
        f, idx = R_[2][sel], R_[3][sel]
        arr = np.asarray(statement[plan.g.ops.strkeys[key]], dtype=np.int64)
        v = (arr[idx // 32] >> (idx % 32)) & 1 if ci == 0 else arr[idx] % P
        limb = f & 3                                  # f = row * 4 + limb (src_lim is (rows, 4, 3))
        for j in range(4):
            m = limb == j
            if m.any():
                parts[j].append((f[m] >> 2, v[m]))
    cols = []
    for j in range(4):
        mx = max((int(v.max()) for _, v in parts[j]), default=0)
        c = np.zeros(1 << n, dtype=np.uint8 if mx < 1 << 8 else np.uint16 if mx < 1 << 16 else np.int32)
        for r, v in parts[j]:
            c[r] = v
        cols.append(c)
    return cols


def _sv_pos(plan):
    """statement_values' per-shape limb positions (alg_sv_pos), (4, m): source (0 "s", 1 "p"), key, flat
    position row * 4 + limb, index."""
    from .alg import _SRC
    L = plan.src_lim
    rows = []
    for ci, c in enumerate(("s", "p")):
        m = L[:, :, 0] == _SRC[c]
        for key in np.unique(L[:, :, 1][m]):
            mk = (m & (L[:, :, 1] == key)).reshape(-1)
            f = np.flatnonzero(mk)
            rows.append(np.stack([np.full(len(f), ci), np.full(len(f), key), f, L[:, :, 2].reshape(-1)[f]]))
    return np.concatenate(rows, axis=1) if rows else np.zeros((4, 0), np.int64)


def pub_map(plan, key="pub"):
    """{("algsrc", "sv<j>"): (rows, k)}: the src rows whose limb j is the public element ("p", key, k)
    (the outer layers' statement columns, as their verifier evaluates them from the public input)."""
    from .alg import _SRC
    L = plan.src_lim
    if key not in plan.g.ops.strkeys:
        return {}
    kc = plan.g.ops.strkeys.index(key)
    out = {}
    for j in range(4):
        rows = np.flatnonzero((L[:, j, 0] == _SRC["p"]) & (L[:, j, 1] == kc))
        if len(rows):
            out[("algsrc", f"sv{j}")] = (rows, L[rows, j, 2].copy())
    return out


def src_domain(plan, data=None, name="algsrc", statement=None):
    rows = plan.src
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub_static(plan, d, on)
    SV = np.zeros((size, 4), dtype=np.int64)       # public statement bits
    if on and len(rows):
        SV[:len(rows)] = statement_values(plan, statement)
    memo = []

    def Am():                                       # the structure columns, built only when a column needs it
        if not memo:                                # n h mult, per limb: (tag, key, idx)
            memo.append(_src_pub(plan) if on and len(rows) else np.zeros((size, 15), dtype=np.int64))
        return memo[0]
    A = lambda j: (lambda: Am()[:, j])
    c = _limbs(d, "c", on, data)
    for j in range(4):
        rd = (lambda j: lambda: (Am()[:, 3 + 3 * j] != 0).astype(np.int64))(j)
        t = pub(f"t{j}", A(3 + 3 * j))
        # limbs not read are public: statement bits (public inputs) or 0
        d.zero((1 - pub(f"r{j}", rd)) * (c[j] - pub(f"sv{j}", SV[:, j])))
        d.lookup(t, pub(f"key{j}", A(4 + 3 * j)), pub(f"idx{j}", A(5 + 3 * j)), c[j],
                 num=pub(f"rd{j}", rd), dynamic=True)
    _wr(d, pub, A(0), A(1), c, A(2))
    return d


def relay_domain(plan, data=None, name="algrelay"):
    keys = plan.coords
    size = _size(len(keys))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and keys:                           # per shape (kept with the chips' per-shape arrays), vectorized
        from .p2chip import _shape

        def mk():
            kc = np.array(keys, dtype=np.int64).reshape(-1, 2)
            out = np.zeros((len(kc), 3), dtype=np.int64)
            out[:, :2] = kc
            if plan.chalv:
                ck = np.array(list(plan.chalv), dtype=np.int64).reshape(-1, 2)
                cv = np.fromiter(plan.chalv.values(), dtype=np.int64, count=len(plan.chalv))
                pk = (ck[:, 0] << 32) | ck[:, 1]
                o = np.argsort(pk)
                pk, cv = pk[o], cv[o]
                q = (kc[:, 0] << 32) | kc[:, 1]
                j = np.minimum(np.searchsorted(pk, q), len(pk) - 1)
                out[:, 2] = np.where(pk[j] == q, cv[j], 0)
            return out
        A[:len(keys)] = _shape(plan, "alg_relay_A", mk)
        act[:len(keys)] = 1
    v = d.col("v", _dev(data["v"]) if on else None)
    dr, m = pub("draw", A[:, 0]), pub("m", A[:, 1])
    d.lookup(T.CHAL_TAG, dr, m, v, num=pub("act", act), dynamic=True)
    d.lookup(CHALV_TAG, dr, m, v, num=-pub("mult", A[:, 2]))
    return d


def sel_rows(plan, statement):
    """Per (block-sum op, half): (node, half, previous node, read previous, coefficient, operand node,
    read operand, write multiplicity), from the statement (the order and the block ends)."""
    from .alg import block_order
    g, rep = plan.g, plan.rep
    statement = statement or g.rt.statement
    cache, picks = {}, {}
    rows = []
    for n, kind, prev, lid, i, skey in plan.sel:
        if skey not in cache:
            cache[skey] = block_order(statement, skey)
        perm, keep, end = cache[skey]
        if kind == "sacc":
            c, b = int(keep[i]), rep[g.lists[lid][int(perm[i])]]
        else:
            c, b = 0, (rep[g.lists[lid][int(end[i])]] if end[i] >= 0 else -1)
            if b >= 0:
                picks[b] = picks.get(b, 0) + 1
        rows.append([n, prev, c, b])
    out = []
    for n, prev, c, b in rows:
        for h in range(plan.D[n] // 4):
            out.append((n, h, max(prev, 0), int(prev >= 0), c, max(b, 0), int(b >= 0),
                        plan.reads[n, h] + picks.get(n, 0)))
    return out


def sel_domain(plan, data=None, name="algsel", statement=None):
    """Block sums c = alpha a + b: a the previous chain node, b a node of a list picked by the statement
    (all public columns are statement data, evaluated by the verifier)."""
    rows = sel_rows(plan, statement) if data is not None else []
    size = _size(len(plan.sel) * 2 if data is None else len(rows))
    if data is None:
        size = _size(sum(plan.D[s[0]] // 4 for s in plan.sel))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 8), dtype=np.int64)
    if on and rows:
        A[:len(rows)] = rows
    a, b, c = _limbs(d, "a", on, data), _limbs(d, "b", on, data), _limbs(d, "c", on, data)
    al, ra, rb = pub("alpha", A[:, 4]), pub("ra", A[:, 3]), pub("rb", A[:, 6])
    for j in range(4):
        d.zero(c[j] - al * a[j] - b[j])
        d.zero((1 - ra) * a[j])                      # no previous node: a = 0
        d.zero((1 - rb) * b[j])                      # empty block: b = 0
    h = pub("h", A[:, 1])
    d.lookup(VAL_TAG, *_nid(pub, "na", A[:, 2]), h, *a, num=ra, dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "nb", A[:, 5]), h, *b, num=rb, dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "n", A[:, 0]), h, *c, num=-pub("mult", A[:, 7]))
    return d


def _assert_rows(plan):
    a = plan.asserts
    r = [np.insert(a, 2, 0, axis=1)]
    a8 = a[plan.D[a[:, 0]] == 8]
    if len(a8):
        r.append(np.insert(a8, 2, 1, axis=1))
    return np.concatenate(r)


def assert_domain(plan, data=None, name="algassert"):
    rows = _assert_rows(plan)
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and len(rows):
        A[:len(rows)] = rows
        act[:len(rows)] = 1
    v = _limbs(d, "v", on, data)
    ac, h = pub("act", act), pub("h", A[:, 2])
    d.lookup(VAL_TAG, *_nid(pub, "na", A[:, 0]), h, *v, num=ac, dynamic=True)
    d.lookup(VAL_TAG, *_nid(pub, "nb", A[:, 1]), h, *v, num=ac, dynamic=True)
    return d


# ------------------------------------------------------------------ witness
class _Zeros(dict):
    """Placeholder witness data: every column the same zero array."""

    def __init__(self, z):
        super().__init__()
        self.z = z

    def __missing__(self, k):
        return self.z


def _red(a):
    """a as int64 values in [0, p) (the modular pass only when some value is outside)."""
    a = np.asarray(a, dtype=np.int64)
    if a.size and (int(a.min()) < 0 or int(a.max()) >= P):
        a = a % P
    return a


def _pub_static(plan, d, on, dynamic=("sv",)):
    """_pub for a domain whose public columns depend only on the shape: in host mode each column is narrowed
    once (memoized on the plan, saved with it) instead of per proof; columns whose names start with one of
    dynamic (the statement bits) are not memoized."""
    base = _pub(d, on)

    def f(nm, a, kind=T.FULL, c=0):
        # a: the column, or a function of none giving it (only called when the narrowed column is not memoized)
        get = a if callable(a) else (lambda: a)
        if on and T.HOST[0] and hasattr(plan, "memo") and not nm.startswith(dynamic):
            a = plan.memo(("pub", d.name, nm), lambda: T._narrow(_red(get())).view(T.Reduced))
        else:
            a = get() if on else None
        return base(nm, a, kind, c)
    f.static = True
    return f


def _gpu_on():
    import os
    import torch
    return T.HOST[0] and os.environ.get("ZK_ALG_GPU", "1") == "1" and torch.cuda.is_available()


def _narrow_dev(t):
    """A (device) column of values in [0, p) -> host, in the narrowest type (trxchip._narrow), marked Reduced."""
    import torch
    m = int(t.max()) if t.numel() else 0
    t = t.to(torch.uint8 if m < 1 << 8 else torch.int32 if m >= 1 << 16 else torch.int32)
    from ..d2h import to_numpy
    a = to_numpy(t)                       # through a pinned buffer (a plain .cpu() is pageable, 1.2 GiB/s)
    if m < 1 << 16 and a.dtype == np.int32:
        a = a.astype(np.uint16)
    return a.view(T.Reduced)


def witness(plan, V, draws, statement=None):
    """V: node values (N, 8) (node_values); draws: challenge values per draw.  With host columns (layer 1)
    and a card, the gathers, padding and narrowing run on the card (ZK_ALG_GPU=0: numpy)."""
    Vf = V.reshape(-1)
    gpu = _gpu_on()
    if gpu:
        import os
        import torch
        Vc = np.ascontiguousarray(Vf)
        if Vc.dtype == np.uint32:                 # values below p < 2^31: the same bits as int32
            Vc = Vc.view(np.int32)
        # the values on the card when they take at most half of it (else the same gathers by torch on the
        # host, multithreaded: at 45 GLM layers they are 69 GB)
        dev = os.environ.get("ZK_ALG_DEV") or \
            ("cuda" if Vc.nbytes <= torch.cuda.get_device_properties(0).total_memory // 2 else "limb")
        if dev == "limb":                         # per column, only the two limbs it reads on the card
            Vl = [torch.from_numpy(np.ascontiguousarray(Vc.reshape(-1, V.shape[1])[:, l])) for l in range(V.shape[1])]
            dev = "cpu"                           # padding and narrowing on the host
            limb = True
        else:
            Vt = torch.from_numpy(Vc).to(dev)
            limb = False

    def lim(rows_n, rows_h, nm, key=None):        # limbs j of half rows_h of nodes rows_n
        base = plan.memo(("limbase", key), lambda: rows_n * V.shape[1] + 4 * rows_h) if key else \
            rows_n * V.shape[1] + 4 * rows_h
        if gpu and limb:                          # deferred: gathered by limb at the end (_resolve)
            rn = np.ascontiguousarray(np.asarray(rows_n, dtype=np.int64))
            rh = np.asarray(rows_h, dtype=np.int64)
            return {f"{nm}{j}": _Lazy(rn, rh if rh.any() else None, j) for j in range(4)}
        if gpu:
            bt = torch.from_numpy(base).to(dev)
            return {f"{nm}{j}": Vt[bt + j] for j in range(4)}
        return {f"{nm}{j}": np.take(Vf, base + j) for j in range(4)}

    def pad(W, size):
        if gpu and limb:
            for v in W.values():
                if isinstance(v, _Lazy):
                    v.size = size
            pads.append((W, size))
            return pads[-1]
        if gpu:
            out = {}
            for k, v in W.items():
                if not torch.is_tensor(v):
                    v = torch.from_numpy(np.asarray(v, dtype=np.int64) % P).to(dev)
                full = torch.zeros(size, dtype=v.dtype, device=dev)
                full[:len(v)] = v
                out[k] = _narrow_dev(full)
            return out
        return {k: np.concatenate([v, np.zeros(size - len(v), dtype=v.dtype)]) for k, v in W.items()}
    pads = []
    W = {}
    L = plan.lin
    ha = np.maximum(L[:, 6], 0)
    W["lin"] = pad({**lim(L[:, 2], ha, "a", "lin.a"), **lim(L[:, 3], ha, "b", "lin.b"),
                    **lim(L[:, 0], L[:, 1], "c", "lin.c")}, _size(len(L)))
    M4 = plan.mul4
    W["mul4"] = pad({**lim(M4[:, 1], 0 * M4[:, 0], "a", "m4.a"), **lim(M4[:, 2], 0 * M4[:, 0], "b", "m4.b"),
                     **lim(M4[:, 0], 0 * M4[:, 0], "c", "m4.c")}, _size(len(M4)))
    M8 = plan.mul8
    W["mul8"] = pad({**{f"{nm}{j}": V[M8[:, i], j] for i, nm in ((1, "a"), (2, "b"), (0, "c")) for j in range(8)}},
                    _size(len(M8)))
    Bm = _bmul_rows(plan)
    W["bmul"] = pad({**lim(Bm[:, 2], Bm[:, 1], "a", "bm.a"), **lim(Bm[:, 0], Bm[:, 1], "c", "bm.c"),
                     "x": V[Bm[:, 3], 0]}, _size(len(Bm)))
    I = plan.inv
    W["inv"] = pad({**lim(I[:, 1], 0 * I[:, 0], "a"), **lim(I[:, 0], 0 * I[:, 0], "c")}, _size(len(I)))
    S = plan.src
    W["src"] = pad(lim(S[:, 0], S[:, 1], "c", "src.c"), _size(len(S)))
    W["relay"] = pad({"v": relay_values(plan, draws)}, _size(len(plan.coords)))
    Aa = _assert_rows(plan)[:, [0, 2]]
    W["assert"] = pad(lim(Aa[:, 0], Aa[:, 1], "v"), _size(len(Aa)))
    if plan.sel:
        Sr = np.array(sel_rows(plan, statement), dtype=np.int64).reshape(-1, 8)
        ws = {**lim(Sr[:, 2], Sr[:, 1], "a"), **lim(Sr[:, 5], Sr[:, 1], "b"), **lim(Sr[:, 0], Sr[:, 1], "c")}
        ka, kb = (torch.from_numpy(Sr[:, 3]).to(dev), torch.from_numpy(Sr[:, 6]).to(dev)) if gpu else (Sr[:, 3], Sr[:, 6])
        for j in range(4):                        # operands not read are 0
            ws[f"a{j}"] = ws[f"a{j}"] * ka
            ws[f"b{j}"] = ws[f"b{j}"] * kb
        W["sel"] = pad(ws, _size(len(Sr)))
    if gpu and limb:                              # each limb uploaded once, all its gathers, then padding
        lazies = [v for Wd, _ in pads for v in Wd.values() if isinstance(v, _Lazy)]
        for j in range(4):
            group = [z for z in lazies if z.j == j]
            if not group:
                continue
            lo, hi = Vl[j].cuda(), (Vl[4 + j].cuda() if any(z.rh is not None for z in group) else None)
            for z in group:                       # gathered, padded and narrowed on the card
                rn = torch.from_numpy(z.rn).cuda()
                r = lo[rn]
                if z.rh is not None:
                    r = torch.where(torch.from_numpy(np.ascontiguousarray(z.rh)).cuda() == 1, hi[rn], r)
                del rn
                if z.mult is not None:
                    r = (r.to(torch.int64) * z.mult.cuda()) % P
                full = torch.zeros(z.size, dtype=r.dtype, device="cuda")
                full[:len(r)] = r
                del r
                z.val = _narrow_dev(full)
                del full
            del lo, hi
            torch.cuda.empty_cache()
        limb = False                              # the other columns padded as on the host
        for k in list(W):
            if isinstance(W[k], tuple):
                Wd, size = W[k]
                rest = pad({c: v for c, v in Wd.items() if not isinstance(v, _Lazy)}, size)
                W[k] = {c: (v.val if isinstance(v, _Lazy) else rest[c]) for c, v in Wd.items()}
    return W


class _Lazy:
    """A column of limb j of the node values at rows rn (half rh), gathered later (witness, limb mode)."""
    def __init__(self, rn, rh, j, mult=None):
        self.rn, self.rh, self.j, self.mult, self.val, self.size = rn, rh, j, mult, None, None

    def __mul__(self, k):
        return _Lazy(self.rn, self.rh, self.j, k.cpu() if hasattr(k, "cpu") else k)


def relay_values(plan, draws):
    """The relay column: every challenge coordinate (plan.coords, (draw, index)) of this proof's draws, padded."""
    from .p2chip import _shape
    from .alg import flat_draws
    keys = plan.coords
    kc = _shape(plan, "alg_relay_coords", lambda: np.array(keys, dtype=np.int64).reshape(-1, 2))
    flat, off = flat_draws(draws)
    v = np.zeros(_size(len(keys)), dtype=np.int64)
    if len(keys):
        v[:len(keys)] = flat[off[kc[:, 0]] + kc[:, 1]]
    return v


def witness_gpu(plan, dV, draws, statement=None, materialize=False):
    """witness() with the gather columns as LazyCols over the device node values dV ((N, 8) int32 cupy,
    dagdev.evaluate_gpu(keep=True)): the same column values, generated on the GPU when the prover reads
    them.  The small statement- and draw-dependent columns (relay, sel) stay host arrays as in witness().
    materialize: the columns gathered on the GPU now, in chunks, and narrowed to host arrays (Reduced), so
    that dV can be freed before the proof (a full GLM's node values take 69 GB of the card)."""
    import cupy as cp
    import torch
    from .lazycol import LazyCol
    from .p2chip import _shape
    Vf = dV.reshape(-1)
    W8 = dV.shape[1]
    CH = 1 << 27
    import os
    NG = int(os.environ.get("ZK_ALG_NGPU", str(torch.cuda.device_count()))) if materialize else 1
    jobs = []

    def lim(key, rows, nm, size, nj=4, hmul=4):
        """LazyCols nm0.. over the gather bases node * W8 + hmul * half, per shape (rows() -> (nodes, halves),
        computed once and kept with the per-shape arrays, int32 while they fit)."""
        def fn():
            rn, rh = rows()
            b = np.asarray(rn, dtype=np.int64) * W8 + hmul * np.asarray(rh, dtype=np.int64)
            return b.astype(np.int32) if b.size == 0 or b.max() < 2**31 else b
        if materialize and NG > 1:            # gathered later by the cards together (_gather_multi)
            jobs.append((rows, nm, size, nj, hmul))
            return {f"{nm}{j}": _Pend(len(jobs) - 1, j) for j in range(nj)}
        if materialize:                       # chunked gathers on the card, narrowed to host columns
            rn, rh = rows()                   # gather bases by torch (multithreaded) on the host
            tb = torch.as_tensor(np.asarray(rn)).to(torch.int64) * W8
            if np.ndim(rh) or rh:
                tb += hmul * torch.as_tensor(np.asarray(rh)).to(torch.int64)
            b = tb.numpy()
            del tb
            out = {}
            cp.get_default_memory_pool().free_all_blocks()
            free = cp.cuda.Device().mem_info[0]
            grp = max(1, min(nj, int((0.8 * free - 4 * CH * 8) // max(size * 4, 1))))   # columns per pass
            for j0 in range(0, nj, grp):
                js = range(j0, min(j0 + grp, nj))
                cols = {j: cp.zeros(size, dtype=cp.int32) for j in js}
                for s0 in range(0, len(b), CH):
                    bt = cp.asarray(b[s0:s0 + CH])
                    for j in js:
                        cols[j][s0:s0 + len(bt)] = Vf[bt + j]
                    del bt
                for j in js:
                    out[f"{nm}{j}"] = _narrow_dev(torch.from_dlpack(cols.pop(j)))
                cp.get_default_memory_pool().free_all_blocks()
            return out
        base = cp.asarray(_shape(plan, f"alg_base{W8}_{key}_{nm}", fn))
        return {f"{nm}{j}": LazyCol(Vf, base, j, size) for j in range(nj)}
    W = {}
    L, M4, M8, Bm, I, S = plan.lin, plan.mul4, plan.mul8, _bmul_rows(plan), plan.inv, plan.src
    ha = lambda: np.maximum(L[:, 6], 0)
    sz = _size(len(L))
    W["lin"] = {**lim("lin", lambda: (L[:, 2], ha()), "a", sz), **lim("lin", lambda: (L[:, 3], ha()), "b", sz),
                **lim("lin", lambda: (L[:, 0], L[:, 1]), "c", sz)}
    sz = _size(len(M4))
    W["mul4"] = {**lim("mul4", lambda: (M4[:, 1], 0), "a", sz), **lim("mul4", lambda: (M4[:, 2], 0), "b", sz),
                 **lim("mul4", lambda: (M4[:, 0], 0), "c", sz)}
    sz = _size(len(M8))
    W["mul8"] = {**lim("mul8", lambda: (M8[:, 1], 0), "a", sz, 8), **lim("mul8", lambda: (M8[:, 2], 0), "b", sz, 8),
                 **lim("mul8", lambda: (M8[:, 0], 0), "c", sz, 8)}
    sz = _size(len(Bm))
    W["bmul"] = {**lim("bmul", lambda: (Bm[:, 2], Bm[:, 1]), "a", sz), **lim("bmul", lambda: (Bm[:, 0], Bm[:, 1]), "c", sz)}
    W["bmul"]["x"] = lim("bmul", lambda: (Bm[:, 3], 0), "x", sz, 1)["x0"]
    sz = _size(len(I))
    W["inv"] = {**lim("inv", lambda: (I[:, 1], 0), "a", sz), **lim("inv", lambda: (I[:, 0], 0), "c", sz)}
    W["src"] = lim("src", lambda: (S[:, 0], S[:, 1]), "c", _size(len(S)))
    W["relay"] = {"v": relay_values(plan, draws)}
    Ar = _shape(plan, "alg_assert_rows", lambda: _assert_rows(plan))
    W["assert"] = lim("assert", lambda: (Ar[:, 0], Ar[:, 2]), "v", _size(len(Ar)))
    if plan.sel:
        Sr = np.array(sel_rows(plan, statement), dtype=np.int64).reshape(-1, 8)
        Vh = {}
        for nm, col in (("a", 2), ("b", 5), ("c", 0)):    # few rows: gathered to the host as in witness()
            base = cp.asarray(Sr[:, col] * W8 + 4 * Sr[:, 1])
            for j in range(4):
                Vh[f"{nm}{j}"] = cp.asnumpy(Vf[base + j]).astype(np.int64)
        for j in range(4):
            Vh[f"a{j}"] = Vh[f"a{j}"] * Sr[:, 3]
            Vh[f"b{j}"] = Vh[f"b{j}"] * Sr[:, 6]
        size = _size(len(Sr))
        W["sel"] = {k: np.concatenate([x, np.zeros(size - len(x), dtype=x.dtype)]) for k, x in Vh.items()}
    if jobs:
        res = _gather_multi(Vf, W8, jobs, NG, CH)
        for dct in W.values():
            for k, v in list(dct.items()):
                if isinstance(v, _Pend):
                    dct[k] = res[v.job][v.j]
    return W


class _Pend:
    def __init__(self, job, j):
        self.job, self.j = job, j


def _gather_multi(Vf, W8, jobs, NG, CH):
    """The materialized gather columns of witness_gpu by NG cards: the node values copied from card 0 to the
    others (a binary tree of peer copies), then one thread per card takes the jobs (rows, nm, size, nj, hmul)
    in turn, gathering, narrowing and copying its columns to the host.  {job: {j: host column}}."""
    import threading
    import time
    import cupy as cp
    import torch
    t_all = time.time()
    tm = {}                                       # ZK_LAYERLOG: seconds per stage, summed over the cards

    def acc(k, t0):
        with lock:
            tm[k] = tm.get(k, 0.0) + time.time() - t0
    lock = threading.Lock()
    reps = {0: Vf}
    d0 = Vf.device.id
    devs = [d0] + [d for d in range(NG) if d != d0]
    out, nxt, err = {}, [0], []
    # the copies run beside the workers: a card's worker computes its first job's rows and bases (host work) and
    # waits for its replica only to gather (ZK_ALGREP_OVERLAP=0: copies first, as before)
    ready = {d: threading.Event() for d in devs}
    ready[d0].set()
    t_rep = [0.0]

    def replicate():
        try:
            have = [d0]
            rest = devs[1:]
            while rest:                               # each round doubles the cards that hold the values
                pairs = list(zip(have, rest))

                def cp_(src, dst):                # by torch (CuPy's peer copy fails on torch-allocated buffers)
                    try:
                        with cp.cuda.Device(dst), torch.cuda.device(dst):
                            t = torch.from_dlpack(reps[src]).to(f"cuda:{dst}")
                            torch.cuda.synchronize(dst)
                            reps[dst] = cp.from_dlpack(t)
                    except BaseException as e:    # the workers stop on err (ready is set in finally)
                        err.append(e)
                    ready[dst].set()
                th = [threading.Thread(target=cp_, args=pr) for pr in pairs]
                for t in th:
                    t.start()
                for t in th:
                    t.join()
                have += [d for _, d in pairs]
                rest = rest[len(pairs):]
        except BaseException as e:                # re-raised in the caller; no worker waits forever
            err.append(e)
        finally:
            t_rep[0] = time.time() - t_all
            for e_ in ready.values():
                e_.set()
    rt = threading.Thread(target=replicate)
    rt.start()
    if os.environ.get("ZK_ALGREP_OVERLAP", "1") == "0":
        rt.join()

    def work(dev):
        try:
            with cp.cuda.Device(dev), torch.cuda.device(dev):
                V = None
                while True:
                    with lock:
                        i = nxt[0]
                        nxt[0] += 1
                    if i >= len(jobs):
                        return
                    rows, nm, size, nj, hmul = jobs[i]
                    t0 = time.time()
                    rn, rh = rows()
                    acc("rows", t0)
                    t0 = time.time()
                    tb = torch.as_tensor(np.asarray(rn)).to(torch.int64) * W8
                    if np.ndim(rh) or rh:
                        tb += hmul * torch.as_tensor(np.asarray(rh)).to(torch.int64)
                    b = tb.numpy()
                    del tb
                    acc("bases", t0)
                    if V is None:                     # this card's replica (copied beside the first job's host work)
                        t0 = time.time()
                        ready[dev].wait()
                        acc("wait for replica", t0)
                        if err:
                            return
                        V = reps[dev]
                    cp.get_default_memory_pool().free_all_blocks()
                    free = cp.cuda.Device(dev).mem_info[0]
                    grp = max(1, min(nj, int((0.8 * free - 4 * CH * 8) // max(size * 4, 1))))
                    o = {}
                    for j0 in range(0, nj, grp):
                        js = range(j0, min(j0 + grp, nj))
                        t0 = time.time()
                        cols = {j: cp.zeros(size, dtype=cp.int32) for j in js}
                        for s0 in range(0, len(b), CH):
                            bt = cp.asarray(b[s0:s0 + CH])
                            for j in js:
                                cols[j][s0:s0 + len(bt)] = V[bt + j]
                            del bt
                        cp.cuda.Device(dev).synchronize()
                        acc("upload+gather", t0)
                        t0 = time.time()
                        for j in js:
                            o[j] = _narrow_dev(torch.from_dlpack(cols.pop(j)))
                        cp.get_default_memory_pool().free_all_blocks()
                        acc("narrow+d2h", t0)
                    out[i] = o
        except BaseException as e:            # re-raised in the caller
            err.append(e)
    th = [threading.Thread(target=work, args=(d,)) for d in devs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    rt.join()
    t_rep = t_rep[0]
    for d in devs[1:]:                            # the replicas freed, and both allocators' caches on every card
        with cp.cuda.Device(d), torch.cuda.device(d):
            reps.pop(d, None)
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
    if os.environ.get("ZK_LAYERLOG"):
        print(f"    [algebra] {len(jobs)} jobs on {len(devs)} cards {time.time() - t_all:.1f}s: replicate {t_rep:.1f}s, "
              + ", ".join(f"{k} {v:.1f}s" for k, v in tm.items()) + " (card-seconds)", flush=True)
    if err:
        raise err[0]
    return out


def domains(plan, W=None, statement=None):
    on = W is not None
    g = lambda k: W[k] if on else None
    return [lin_domain(plan, g("lin")), mul4_domain(plan, g("mul4")), mul8_domain(plan, g("mul8")),
            bmul_domain(plan, g("bmul")), inv_domain(plan, g("inv")), src_domain(plan, g("src"), statement=statement)] + \
        ([sel_domain(plan, g("sel"), statement=statement)] if plan.sel else []) + [
            relay_domain(plan, g("relay")), assert_domain(plan, g("assert"))]
