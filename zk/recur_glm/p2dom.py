"""Poseidon2 permutation rows as domains (zk/poseidon2.py), for the recursive verifier of a main proof
built with ZK_HASH=poseidon2.  A permutation takes one row in each of len(SEGS) segments, each its own
domain (a domain's round kernel grows with its monomials: one domain of a whole permutation takes
NVRTC hours to compile).  The permutation's steps, in order:
  e      the initial external linear layer
  f r    full round r: the 16 S-boxes, then the external linear layer
  p q    partial round q: the S-box on slot 0, then the internal linear layer
Segment 0 takes the input state x0..x15; segment k > 0 takes the state m0..m15 that segment k - 1
outputs; the last segment outputs the permutation's outputs.  Outputs are linear forms in the
segment's cells.  Cells, each with one constraint:
  y{r}_{i}  M4 output i of the external layer after full round r ("e": the initial one) = 4-term form
  u_<c>     the S-box input of cell c when it is not a single column plus a constant
  f{r}_{j}  S-box output of full round r, slot j = (input + rc)^3
  p{q}      S-box output of partial round q
  sg{q}     the sum of the state after partial round q's S-box (internal layer: s_j' = sg + V_j s_j)
so every constraint has few terms.  The same forms evaluate on Poly columns (the domain) and on numpy
columns (witness)."""
import numpy as np
from ..field import P
from .. import poseidon2 as P2

W = 16
NF, NP = 8, 20
OPS = [("e", 0)] + [("f", r) for r in range(4)] + [("p", q) for q in range(NP)] + \
      [("f", r) for r in range(4, NF)]
CUTS = [3, 5, 15, 25, 27]               # segment boundaries in OPS
SEGS = [OPS[a:b] for a, b in zip([0] + CUTS, CUTS + [len(OPS)])]


# ------------------------------------------------------------------ linear forms {col: coef, None: const}
def _add(a, b, cb=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = (out.get(k, 0) + cb * v) % P
    return {k: v for k, v in out.items() if v}


def _scale(a, c):
    return {k: (v * c) % P for k, v in a.items() if (v * c) % P}


def _plan(k):
    """Segment k: (input columns, [(kind, cell, form)] in order, output forms); kind "lin": cell =
    form, "cube": cell = form^3 with form one column plus a constant."""
    ins = [f"x{j}" if k == 0 else f"m{j}" for j in range(W)]
    steps = []

    def lin(name, f):
        steps.append(("lin", name, f))
        return {name: 1}

    def cube(name, f):
        if len([c for c in f if c is not None]) > 1:
            f = lin(f"u_{name}", f)
        steps.append(("cube", name, f))
        return {name: 1}

    def ext(s, r):
        y = [lin(f"y{r}_{4 * b + i}", _sum(_scale(s[4 * b + j], int(P2.M4[i, j])) for j in range(4)))
             for b in range(4) for i in range(4)]
        return [_add(y[i], _sum(y[i % 4 + 4 * c] for c in range(4))) for i in range(W)]

    s = [{c: 1} for c in ins]
    for op, r in SEGS[k]:
        if op == "e":
            s = ext(s, "e")
        elif op == "f":
            rc = P2.RC16_EXT_INITIAL[r] if r < 4 else P2.RC16_EXT_FINAL[r - 4]
            s = ext([cube(f"f{r}_{j}", _add(s[j], {None: int(rc[j])})) for j in range(W)], r)
        else:
            c = cube(f"p{r}", _add(s[0], {None: int(P2.RC16_INTERNAL[r])}))
            sg = lin(f"sg{r}", _sum([c] + s[1:]))
            s = [_add(sg, _scale(c, int(P2.V16[0])))] + [_add(sg, _scale(s[j], int(P2.V16[j]))) for j in range(1, W)]
    return ins, steps, s


def _sum(fs):
    out = {}
    for f in fs:
        out = _add(out, f)
    return out


PLANS = [_plan(k) for k in range(len(SEGS))]


def cols(k):
    ins, steps, _ = PLANS[k]
    return ins + [c for _, c, _ in steps]


def _ev(form, V):
    """form on Poly columns or numpy int64 columns (reduced mod p)."""
    const = form.get(None, 0) % P
    terms = [(k, v) for k, v in form.items() if k is not None]
    first = V[next(iter(V))]
    if isinstance(first, np.ndarray):
        acc = np.full(first.shape, const, dtype=np.int64)
        for k, v in terms:
            acc = (acc + (V[k] % P) * v) % P
        return acc
    acc = None
    for k, v in terms:
        t = V[k] * v
        acc = t if acc is None else acc + t
    return acc + const if const else acc


def exprs(V, k):
    """Constraints cell - form and cell - form^3 of segment k (Poly), or their values (numpy)."""
    cons = []
    for kind, cell, form in PLANS[k][1]:
        f = _ev(form, V)
        if isinstance(f, np.ndarray):
            cons.append((V[cell] - (f if kind == "lin" else f * f % P * f)) % P)
        else:
            cons.append(V[cell] - (f if kind == "lin" else f * f * f))
    return cons


def outputs(V, k):
    """The 16 outputs of segment k's row: the next segment's input state, or the permutation's outputs."""
    return [_ev(f, V) for f in PLANS[k][2]]


def _prog(k):
    """Segment k as p2w_seg_c's arrays (zk/b3s.py)."""
    ins, steps, outs = PLANS[k]
    idx = {c: i for i, c in enumerate(cols(k))}
    tc = []

    def terms(f):
        t0 = len(tc)
        tc.extend((idx[c], v) for c, v in f.items() if c is not None)
        return [t0, len(tc) - t0, f.get(None, 0) % P]

    st = [[kind == "cube", idx[cell]] + terms(form) for kind, cell, form in steps]
    of = [terms(f) for f in outs]
    return [np.array(a, dtype=np.int64).reshape(-1, w) for a, w in ((st, 5), (tc, 2), (of, 3))]


PROGS = [_prog(k) for k in range(len(SEGS))]


def witness(x):
    """x (N, 16) input states -> ([columns of each segment], outputs (N, 16))."""
    from ..b3s import p2w_seg
    s = np.ascontiguousarray(np.asarray(x) % P, dtype=np.uint32)
    Ws = []
    for k in range(len(SEGS)):
        c, s = p2w_seg(s, *PROGS[k], len(cols(k)))
        Ws.append(dict(zip(cols(k), c)))                            # (values below p < 2^31)
    return Ws, s.astype(np.int64)
