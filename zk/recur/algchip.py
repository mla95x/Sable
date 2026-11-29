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
from .trxchip import _dev, _nb, _pub
from .alg import evaluate_fast
from .mrkchip import QBIT_TAG

VAL_TAG, MVAL_TAG, CHALV_TAG = 82, 83, 84
_SRC_TAG = {"m": MVAL_TAG, "x": CHALV_TAG, "q": QBIT_TAG}


def _size(n):
    return 1 << max(2, _nb(n))


def node_bound(n):
    """Node indices are the VAL memory's identifiers (n, h) as field elements: refuse a DAG of n >= p nodes, whose
    node n + p would write node n's identifier (the no-wrap bound of docs/spec-2026-11-29-k8-qwen.md section 5;
    GLM finding F3: 2.29e9 nodes at GLM 16K; Qwen3-32B at 1 x 16K has 6.4e8)."""
    if n >= P:
        raise ValueError(f"algchip: {n:,} algebra nodes: node identifiers must stay below p = {P:,} "
                         "(docs/spec-2026-11-29-k8-qwen.md, section 5)")


class APlan:
    """Rows of every domain from the op DAG g (alg.Alg, its arrays), constants merged by value.
    Row tables are arrays: lin (n, h, a, b, alpha, beta, ha; ha < 0: constant half -1 - ha), mul4 /
    mul8 / bmul (n, a, b), inv (n, a), src (n, h) with limbs (Ns, 4, 3) (kind code, key, index),
    asserts (a, b); sel: the block-sum ops (few)."""

    def __init__(self, g, lay):
        """lay: the transcript layout (its draws: every challenge coordinate is relayed).

        Memory (2026-11-27): the row tables are written into preallocated arrays (no per-kind masks of the whole DAG,
        no stacked copies, the source limbs in chunks), and the reads of message elements, challenge coordinates and
        query bits are count maps (countmap.CountMap) instead of dicts of tuples: the same rows, counts and order with
        ~40 GiB less at the peak for Qwen3-32B at 4x4K."""
        from .alg import _KIND, _SRC
        from .countmap import CountMap, pack
        self.g = g
        self.vocab = getattr(lay, "vocab", None)      # the model's vocabulary (llm.verify, recorded): stmtmap's range
        kind, Dn, A, B, S = g.ops.arrays()
        N = len(kind)
        node_bound(N)

        def of(*names):                                # the nodes of the given kinds, ascending
            m = kind == _KIND[names[0]]
            for nm in names[1:]:
                m |= kind == _KIND[nm]
            return np.flatnonzero(m)
        D = Dn.astype(np.int64)
        self.D = D
        # constants merged by (D, value)
        rep = np.arange(N)
        cn = of("const")
        if len(cn):
            pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8)
            key = np.concatenate([D[cn, None], pool[A[cn]]], axis=1)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            del key
            rep[cn] = cn[first[inv.reshape(-1)]]
            del first, inv
        self.rep = rep
        reads = np.zeros((N, 2), dtype=np.int64)

        def rd(nodes, halves=None):
            nodes = rep[np.asarray(nodes, dtype=np.int64)]
            if halves is None:
                np.add.at(reads, (nodes, 0), 1)
                h1 = nodes[D[nodes] == 8]
                np.add.at(reads, (h1, 1), 1)
            else:
                np.add.at(reads, (nodes, 0), 1)
        # lin rows (n, h, a, b, alpha, beta, ha), in the order: add, sub, neg / smul, emb, canonical constants; each
        # kind's rows for half 0 of all its nodes, then half 1 of its F8 nodes
        segs = [("add",), ("sub",), ("neg", "smul"), ("emb",)]
        cnc = cn[rep[cn] == cn]                                  # canonical constants
        nrow = 0
        for names in segs[:3]:
            n = of(*names)
            nrow += len(n) + int(np.count_nonzero(D[n] == 8))
        nrow += 2 * len(of("emb")) + len(cnc) + int(np.count_nonzero(D[cnc] == 8))
        lin = np.empty((nrow, 7), dtype=np.int64)
        off = [0]

        def put(n, h, a, b, al, be, ha):
            blk = lin[off[0]:off[0] + len(n)]
            for j, v in enumerate((n, h, a, b, al, be, ha)):
                blk[:, j] = v
            off[0] += len(n)

        def put2(n, a, b, al, be, ha_of_h):
            """Half 0 of every node, then half 1 of the F8 nodes (per_half)."""
            put(n, 0, a, b, al, be, ha_of_h(0))
            m8 = D[n] == 8
            if m8.any():
                sl = lambda x: x[m8] if isinstance(x, np.ndarray) else x
                put(n[m8], 1, sl(a), sl(b), sl(al), sl(be), ha_of_h(1))
        for kname, beta in (("add", 1), ("sub", P - 1)):
            n = of(kname)
            put2(n, rep[A[n]], rep[B[n]], 1, beta, lambda h: h)   # ha = h
            rd(A[n]), rd(B[n])
        n = of("neg", "smul")
        sv = np.where(kind[n] == _KIND["neg"], P - 1, S[n])
        ra = rep[A[n]]
        put2(n, ra, ra, sv, 0, lambda h: h)
        rd(A[n][sv != 0])
        del sv, ra
        n = of("emb")
        ra = rep[A[n]]
        put(n, 0, ra, ra, 1, 0, 0)
        put(n, 1, ra, ra, 0, 0, 0)
        rd(A[n])
        del ra
        put2(cnc, cnc, cnc, 0, 0, lambda h: -1 - h)               # constant half h
        assert off[0] == nrow
        self.lin = lin
        del lin, cnc, cn
        n = of("mul")
        for d, nm in ((4, "mul4"), (8, "mul8")):
            nd = n[D[n] == d]
            setattr(self, nm, np.stack([nd, rep[A[nd]], rep[B[nd]]], axis=1))
        del nd
        rd(A[n]), rd(B[n])
        n = of("bmul")
        self.bmul = np.stack([n, rep[A[n]], rep[B[n]]], axis=1)
        rd(A[n]), rd(B[n], [0])
        n = of("inv")
        assert (D[n] == 4).all(), "inverses in F8"
        self.inv = np.stack([n, rep[A[n]]], axis=1)
        rd(A[n])
        # sources: per (node, half) four limbs (kind code, key, index) from the limb pool; rows (n, h) for half 0 of
        # every source node, then half 1 of the F8 ones, limbs at pool start + 4 h
        n = of("src")
        n8 = n[D[n] == 8]
        src = np.empty((len(n) + len(n8), 2), dtype=np.int64)
        src[:len(n), 0], src[:len(n), 1] = n, 0
        src[len(n):, 0], src[len(n):, 1] = n8, 1
        start = np.concatenate([A[n], A[n8] + 4])
        del n8
        self.src = src
        ns = len(src)
        lk = np.frombuffer(g.ops.lk, dtype=np.int8) if len(g.ops.lk) else np.zeros(0, np.int8)
        lkey = np.frombuffer(g.ops.lkey, dtype=np.int64) if len(g.ops.lkey) else np.zeros(0, np.int64)
        lidx = np.frombuffer(g.ops.lidx, dtype=np.int64) if len(g.ops.lidx) else np.zeros(0, np.int64)
        lim = np.empty((ns, 4, 3), dtype=np.int64)
        CH, pos = 1 << 23, None
        for lo in range(0, ns, CH):
            pos = start[lo:lo + CH, None] + np.arange(4)[None]
            for j, pl in enumerate((lk, lkey, lidx)):
                lim[lo:lo + CH, :, j] = pl[pos]
        del start, pos
        self.src_lim = lim
        # block sums
        self.sel = []
        seen = set()
        for n in of("sacc", "spick").tolist():
            k, _, args = g.ops[n]
            if k == "sacc":
                prev, lid, i, skey = args
                self.sel.append((n, k, rep[prev] if prev >= 0 else -1, lid, i, skey))
                if prev >= 0:
                    rd([prev])
                if lid not in seen:                               # the chain reads its list once
                    seen.add(lid)
                    rd(g.lists[lid])
            else:
                lid, kk, skey = args
                self.sel.append((n, k, -1, lid, kk, skey))       # its reads of chain nodes: per statement
        self.asserts = rep[np.array(g.asserts, dtype=np.int64).reshape(-1, 2)]
        rd(self.asserts[:, 0]), rd(self.asserts[:, 1])
        self.reads = reads
        # fan-out (lem:logup-tuple: an identifier's read count below p): the VAL multiplicity of a node half is its
        # read count, written mod p; checked here in int64 before any reduction (writers.check bounds every tag's reads
        # over all domains at setup; docs/spec-2026-11-29-k8-qwen.md section 3)
        mx = int(reads.max()) if reads.size else 0
        self.max_reads = mx
        if mx >= P:
            n_, h_ = np.unravel_index(int(np.argmax(reads)), reads.shape)
            raise ValueError(f"algchip: node {int(n_)} half {int(h_)} is read {mx} >= p times (VAL fan-out)")
        # message elements, challenge coordinates and query bits the src rows read: {(key, index): reads}
        parts = {c: [] for c in "mxq"}
        for lo in range(0, ns, CH):
            Lc = lim[lo:lo + CH]
            for c in "mxq":
                m = Lc[:, :, 0] == _SRC[c]
                if m.any():
                    parts[c].append(pack(Lc[:, :, 1][m], Lc[:, :, 2][m]))
        maps = {}
        for c in "mxq":
            maps[c] = CountMap.count(np.concatenate(parts[c]) if parts[c] else np.zeros(0, np.int64))
            parts[c] = None
        self.mval, self.chalv, self.qbit = maps["m"], maps["x"], maps["q"]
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


def _wr(d, pub, n, h, c, mult):
    d.lookup(VAL_TAG, pub("n", n), pub("h", h), *c, num=-pub("mult", mult))


def _padded(x, size):
    out = np.zeros(size, dtype=np.int64)
    out[:len(x)] = x
    return out


def lin_domain(plan, data=None, name="alglin"):
    """Columns of the row table (n h a b alpha beta ha; constants: their offset limbs k0..k3, no operands), each
    computed when its column is made (a table of all twelve held 26 GiB at 4x4K during the capture, 2026-11-27)."""
    rows = plan.lin
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    L, n_ = rows, (len(rows) if on else 0)
    if n_:
        cst = L[:, 6] < 0                             # constants: offset limbs, no operands
        pool = np.frombuffer(plan.g.ops.cpool, dtype=np.int64).reshape(-1, 8)
        _, _, Aop, _, _ = plan.g.ops.arrays()
        crow = np.where(cst, Aop[L[:, 0]], 0)          # the constant's pool row
        hh = np.maximum(-1 - L[:, 6], 0)               # its half

    def col(j):
        """Column j of the table: 0, 1 n h; 2..6 a b alpha beta ha (0 for constants); 8..11 the constant limbs."""
        if not on:
            return None
        if j < 2:
            return _padded(L[:n_, j], size)
        if j < 7:
            return _padded(np.where(cst, 0, L[:, j]) if n_ else (), size)
        return _padded(np.where(cst, pool[crow, 4 * hh + (j - 8)], 0) if n_ else (), size)
    nz = lambda x: None if x is None else (x != 0).astype(np.int64)
    a, b, c = _limbs(d, "a", on, data), _limbs(d, "b", on, data), _limbs(d, "c", on, data)
    al, be = pub("alpha", col(4)), pub("beta", col(5))
    k = [pub(f"k{j}", col(8 + j)) for j in range(4)]
    for j in range(4):
        d.zero(c[j] - al * a[j] - be * b[j] - k[j])
    ha = pub("ha", col(6))
    d.lookup(VAL_TAG, pub("na", col(2)), ha, *a, num=pub("ra", nz(col(4))), dynamic=True)
    d.lookup(VAL_TAG, pub("nb", col(3)), ha, *b, num=pub("rb", nz(col(5))), dynamic=True)
    _wr(d, pub, col(0), col(1), c, _padded(plan.reads[L[:, 0], L[:, 1]] if n_ else (), size) if on else None)
    return d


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
    pub = _pub(d, on)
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
    d.lookup(VAL_TAG, pub("na", A[:, 1]), 0, *a, num=ac, dynamic=True)
    d.lookup(VAL_TAG, pub("nb", A[:, 2]), 0, *b, num=ac, dynamic=True)
    _wr(d, pub, A[:, 0], 0 * A[:, 0], c, A[:, 3])
    return d


def mul8_domain(plan, data=None, name="algmul8"):
    rows = plan.mul8
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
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
    na, nb_, nn = pub("na", A[:, 1]), pub("nb", A[:, 2]), pub("n", A[:, 0])
    for h in range(2):
        d.lookup(VAL_TAG, na, h, *a[4 * h:4 * h + 4], num=ac, dynamic=True)
        d.lookup(VAL_TAG, nb_, h, *b[4 * h:4 * h + 4], num=ac, dynamic=True)
        d.lookup(VAL_TAG, nn, h, *c[4 * h:4 * h + 4], num=-pub(f"mult{h}", A[:, 3 + h]))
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
    pub = _pub(d, on)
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
    d.lookup(VAL_TAG, pub("na", A[:, 2]), h, *a, num=ac, dynamic=True)
    # the base node: half 0 is (x, 0, 0, 0); read once per product (on the half-0 row)
    d.lookup(VAL_TAG, pub("nx", A[:, 3]), 0, x, 0, 0, 0, num=ac * (1 - h), dynamic=True)
    d.lookup(VAL_TAG, pub("n", A[:, 0]), h, *c, num=-pub("mult", A[:, 4]))
    return d


def inv_domain(plan, data=None, name="alginv"):
    rows = plan.inv
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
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
    d.lookup(VAL_TAG, pub("na", A[:, 1]), 0, *a, num=ac, dynamic=True)
    d.lookup(VAL_TAG, pub("n", A[:, 0]), 0, *c, num=-pub("mult", A[:, 2]))
    return d


def statement_values(plan, statement):
    """Per src row and limb: the statement bit of an ("s", key, 32 r + j) limb, or the statement element
    of a ("p", key, k) limb (public inputs), else 0.  The limb positions are per shape (cached)."""
    from .alg import _SRC
    from .p2chip import _shape
    L = plan.src_lim

    def pos():
        rows = []
        for ci, c in enumerate(("s", "p")):
            m = L[:, :, 0] == _SRC[c]
            for key in np.unique(L[:, :, 1][m]):
                mk = (m & (L[:, :, 1] == key)).reshape(-1)
                f = np.flatnonzero(mk)
                rows.append(np.stack([np.full(len(f), ci), np.full(len(f), key), f, L[:, :, 2].reshape(-1)[f]]))
        return np.concatenate(rows, axis=1) if rows else np.zeros((4, 0), np.int64)
    R_ = np.asarray(_shape(plan, "alg_sv_pos", pos))
    out = np.zeros(L.shape[:2], dtype=np.int64)
    of = out.reshape(-1)
    for ci, key in (np.unique(R_[:2], axis=1).T.tolist() if R_.shape[1] else ()):
        sel = (R_[0] == ci) & (R_[1] == key)
        f, idx = R_[2][sel], R_[3][sel]
        arr = np.asarray(statement[plan.g.ops.strkeys[key]], dtype=np.int64)
        of[f] = (arr[idx // 32] >> (idx % 32)) & 1 if ci == 0 else arr[idx] % P
    return out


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
    """Columns per limb j (tag, key, index; 0 where the limb is not read) computed when each is made (2026-11-27:
    a table of all fifteen held 16 GiB at 4x4K)."""
    rows = plan.src
    size = _size(len(rows))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    n_ = len(rows) if on else 0
    if n_:
        from .alg import _SRC
        L = plan.src_lim
        tag = np.zeros(8, dtype=np.int64)
        for c, t in _SRC_TAG.items():
            tag[_SRC[c]] = t
        SV = statement_values(plan, statement)          # public statement bits (ns, 4)

    def lcol(j, f):
        """Limb j's tag (f = 0), key (1) or index (2)."""
        if not on:
            return None
        if not n_:
            return np.zeros(size, dtype=np.int64)
        t = tag[L[:, j, 0]]
        return _padded(t if f == 0 else np.where(t != 0, L[:, j, f], 0), size)
    c = _limbs(d, "c", on, data)
    for j in range(4):
        tj = lcol(j, 0)
        rd = None if tj is None else (tj != 0).astype(np.int64)
        t = pub(f"t{j}", tj)
        del tj
        svj = None if not on else _padded(SV[:, j] if n_ else (), size)
        # limbs not read are public: statement bits (public inputs) or 0
        d.zero((1 - pub(f"r{j}", rd)) * (c[j] - pub(f"sv{j}", svj)))
        del svj
        d.lookup(t, pub(f"key{j}", lcol(j, 1)), pub(f"idx{j}", lcol(j, 2)), c[j],
                 num=pub(f"rd{j}", rd), dynamic=True)
    pc = (lambda x: _padded(x if n_ else (), size)) if on else (lambda x: None)
    _wr(d, pub, pc(rows[:, 0] if n_ else ()), pc(rows[:, 1] if n_ else ()), c,
        pc(plan.reads[rows[:, 0], rows[:, 1]] if n_ else ()))
    return d


def relay_domain(plan, data=None, name="algrelay"):
    keys = plan.coords
    size = _size(len(keys))
    d = dm.Domain(name, _nb(size), 1)
    on = data is not None
    pub = _pub(d, on)
    A = np.zeros((size, 3), dtype=np.int64)
    act = np.zeros(size, dtype=np.int64)
    if on and keys:
        kc = np.array(keys, dtype=np.int64).reshape(-1, 2)
        A[:len(keys), :2] = kc
        A[:len(keys), 2] = plan.chalv.get_many(kc[:, 0], kc[:, 1]) if hasattr(plan.chalv, "get_many") else \
            [plan.chalv.get((dr, m), 0) for dr, m in keys]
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
    d.lookup(VAL_TAG, pub("na", A[:, 2]), h, *a, num=ra, dynamic=True)
    d.lookup(VAL_TAG, pub("nb", A[:, 5]), h, *b, num=rb, dynamic=True)
    d.lookup(VAL_TAG, pub("n", A[:, 0]), h, *c, num=-pub("mult", A[:, 7]))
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
    d.lookup(VAL_TAG, pub("na", A[:, 0]), h, *v, num=ac, dynamic=True)
    d.lookup(VAL_TAG, pub("nb", A[:, 1]), h, *v, num=ac, dynamic=True)
    return d


# ------------------------------------------------------------------ witness
def witness(plan, V, draws, statement=None):
    """V: node values (N, 8) (node_values); draws: challenge values per draw."""
    Vf = V.reshape(-1)

    def lim(rows_n, rows_h, nm):                  # limbs j of half rows_h of nodes rows_n
        base = rows_n * V.shape[1] + 4 * rows_h
        return {f"{nm}{j}": np.take(Vf, base + j) for j in range(4)}

    def pad(W, size):
        return {k: np.concatenate([v, np.zeros(size - len(v), dtype=v.dtype)]) for k, v in W.items()}
    W = {}
    L = plan.lin
    ha = np.maximum(L[:, 6], 0)
    W["lin"] = pad({**lim(L[:, 2], ha, "a"), **lim(L[:, 3], ha, "b"), **lim(L[:, 0], L[:, 1], "c")}, _size(len(L)))
    M4 = plan.mul4
    W["mul4"] = pad({**lim(M4[:, 1], 0 * M4[:, 0], "a"), **lim(M4[:, 2], 0 * M4[:, 0], "b"),
                     **lim(M4[:, 0], 0 * M4[:, 0], "c")}, _size(len(M4)))
    M8 = plan.mul8
    W["mul8"] = pad({**{f"{nm}{j}": V[M8[:, i], j] for i, nm in ((1, "a"), (2, "b"), (0, "c")) for j in range(8)}},
                    _size(len(M8)))
    Bm = _bmul_rows(plan)
    W["bmul"] = pad({**lim(Bm[:, 2], Bm[:, 1], "a"), **lim(Bm[:, 0], Bm[:, 1], "c"), "x": V[Bm[:, 3], 0]},
                    _size(len(Bm)))
    I = plan.inv
    W["inv"] = pad({**lim(I[:, 1], 0 * I[:, 0], "a"), **lim(I[:, 0], 0 * I[:, 0], "c")}, _size(len(I)))
    S = plan.src
    W["src"] = pad(lim(S[:, 0], S[:, 1], "c"), _size(len(S)))
    W["relay"] = {"v": relay_values(plan, draws)}
    Aa = _assert_rows(plan)[:, [0, 2]]
    W["assert"] = pad(lim(Aa[:, 0], Aa[:, 1], "v"), _size(len(Aa)))
    if plan.sel:
        Sr = np.array(sel_rows(plan, statement), dtype=np.int64).reshape(-1, 8)
        ws = {**lim(Sr[:, 2], Sr[:, 1], "a"), **lim(Sr[:, 5], Sr[:, 1], "b"), **lim(Sr[:, 0], Sr[:, 1], "c")}
        for j in range(4):                        # operands not read are 0
            ws[f"a{j}"] = ws[f"a{j}"] * Sr[:, 3]
            ws[f"b{j}"] = ws[f"b{j}"] * Sr[:, 6]
        W["sel"] = pad(ws, _size(len(Sr)))
    return W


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


def witness_gpu(plan, dV, draws, statement=None):
    """witness() with the gather columns as LazyCols over the device node values dV ((N, 8) int32 cupy,
    dagdev.evaluate_gpu(keep=True)): the same column values, generated on the GPU when the prover reads
    them.  The small statement- and draw-dependent columns (relay, sel) stay host arrays as in witness()."""
    import cupy as cp
    from .lazycol import LazyCol
    from .p2chip import _shape
    Vf = dV.reshape(-1)
    W8 = dV.shape[1]

    def lim(key, rows, nm, size, nj=4, hmul=4):
        """LazyCols nm0.. over the gather bases node * W8 + hmul * half, per shape (rows() -> (nodes, halves),
        computed once and kept with the per-shape arrays, int32 while they fit)."""
        def fn():
            rn, rh = rows()
            b = np.asarray(rn, dtype=np.int64) * W8 + hmul * np.asarray(rh, dtype=np.int64)
            return b.astype(np.int32) if b.size == 0 or b.max() < 2**31 else b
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
    return W


def domains(plan, W=None, statement=None):
    node_bound(len(plan.D))                     # also for a plan loaded from a cache (no-wrap, section 5 of the spec)
    on = W is not None
    g = lambda k: W[k] if on else None
    return [lin_domain(plan, g("lin")), mul4_domain(plan, g("mul4")), mul8_domain(plan, g("mul8")),
            bmul_domain(plan, g("bmul")), inv_domain(plan, g("inv")), src_domain(plan, g("src"), statement=statement)] + \
        ([sel_domain(plan, g("sel"), statement=statement)] if plan.sel else []) + [
            relay_domain(plan, g("relay")), assert_domain(plan, g("assert"))]
