"""The main verifier's extension-field algebra as an op DAG for the recursive verifier (layer 1).

During trx.record, hooks() makes fe.FE (the verifier's scalar F4/F8 arithmetic) return traced values:
tuples carrying a node id, with every primitive (add, sub, neg, smul by a public scalar, mul, inv) an
op.  Values enter as sources: F.c() of a numpy view of a sent message or a challenge array is traced
back to the message elements or challenge coordinates it holds (pointer arithmetic, as in mrk.py);
comparisons of traced values become assertions.  Anything else entering an op is a constant, and
Alg.audit counts constants by call site: a proof-dependent value computed outside fe (numpy array code)
shows up there, and must be covered by its own gadget before layer 1 is sound."""
import collections
import contextlib
import sys
import numpy as np
from ..field import P


_TRACE_CONST = tuple(int(x) for x in __import__("os").environ["ZK_TRACE_CONST"].split(",")) if __import__("os").environ.get("ZK_TRACE_CONST") else None


def _random(val):
    """Values worth linking by value: not small structured ones (at least two limbs or a large limb)."""
    nz = [x for x in val if x]
    return len(nz) >= 2 or (len(nz) == 1 and 1 << 20 < nz[0] < P - (1 << 20))


_LINKAUDIT = __import__("os").environ.get("ZK_LINKAUDIT") == "1"
_LINKFIX = __import__("os").environ.get("ZK_LINKFIX", "1") != "0"
_SITES = bool(int(__import__("os").environ.get("ALG_SITES", "0")))
_SITECOUNT = bool(int(__import__("os").environ.get("ALG_SITECOUNT", "0")))


class V(tuple):
    """A traced F4 / F8 value; n is its node."""


_KIND = {"const": 0, "src": 1, "emb": 2, "add": 3, "sub": 4, "neg": 5, "smul": 6, "mul": 7, "inv": 8, "bmul": 9,
         "sacc": 10, "spick": 11}
_KNAME = {v: k for k, v in _KIND.items()}
_SRC = {"k": 0, "m": 1, "x": 2, "q": 3, "s": 4, "p": 5}
_SNAME = {v: k for k, v in _SRC.items()}


class OpStore:
    """The op DAG in typed arrays (a few dozen bytes per op instead of a tuple of tuples): kind, D,
    operands a, b, scalar s; constants' limbs in a pool (a: offset / 8); source limbs (kind, key, index)
    in a pool (a: offset, b: count); block sums: sacc (a prev, b list, s position), spick (a list, s
    block), with their statement keys per list.  Indexing gives the (kind, D, args) tuple view."""

    def __init__(self):
        from array import array
        self.k, self.d = array("b"), array("b")
        self.a, self.b, self.s = array("q"), array("q"), array("q")
        self.cpool = array("q")
        self.lk, self.lkey, self.lidx = array("b"), array("q"), array("q")
        self.lskey = {}                    # list -> statement key of its block sums
        self.strkeys = []                  # statement array names ("s" and "p" source keys)

    def __len__(self):
        return len(self.k)

    def _key(self, key):
        if isinstance(key, str):
            if key not in self.strkeys:
                self.strkeys.append(key)
            return self.strkeys.index(key)
        return int(key)

    def append(self, op):
        kind, D, args = op
        a = b = s = 0
        if kind == "const":
            a = len(self.cpool) // 8
            self.cpool.extend(list(args) + [0] * (8 - len(args)))
        elif kind == "src":
            a, b = len(self.lk), len(args)
            for c, key, idx in args:
                self.lk.append(_SRC[c]); self.lkey.append(self._key(key)); self.lidx.append(int(idx))
        elif kind == "smul":
            a, s = args
        elif kind in ("emb", "neg", "inv"):
            a = args[0]
        elif kind == "sacc":
            a, b, s, skey = args
            self.lskey[b] = skey
        elif kind == "spick":
            a, s, skey = args
            self.lskey[a] = skey
        else:
            a, b = args
        self.k.append(_KIND[kind]); self.d.append(D)
        self.a.append(int(a)); self.b.append(int(b)); self.s.append(int(s))

    def __getitem__(self, i):
        kind, D, a, b, s = _KNAME[self.k[i]], self.d[i], self.a[i], self.b[i], self.s[i]
        if kind == "const":
            return kind, D, tuple(self.cpool[8 * a:8 * a + D])
        if kind == "src":
            return kind, D, [(_SNAME[self.lk[j]], self.strkeys[self.lkey[j]] if self.lk[j] >= 4 else self.lkey[j],
                              self.lidx[j]) for j in range(a, a + b)]
        if kind == "smul":
            return kind, D, (a, s)
        if kind in ("emb", "neg", "inv"):
            return kind, D, (a,)
        if kind == "sacc":
            return kind, D, (a, b, s, self.lskey[b])
        if kind == "spick":
            return kind, D, (a, s, self.lskey[a])
        return kind, D, (a, b)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def arrays(self):
        f = lambda x, t: np.frombuffer(x, dtype=t) if len(x) else np.zeros(0, dtype=t)
        return (f(self.k, np.int8), f(self.d, np.int8), f(self.a, np.int64), f(self.b, np.int64),
                f(self.s, np.int64))


class Alg:
    def __init__(self, rt):
        self.rt = rt
        self.ops = OpStore()               # the op DAG (kind, D, args) per node
        self.asserts = []                  # (a, b): nodes asserted equal
        self.audit = collections.Counter() # (kind, call site) -> count of untracked inputs
        self.nconst = 0
        self.byval = {}                    # value -> node, for linking copies made by numpy code
        self.sites = []                    # call site per node (ALG_SITES=1, for debugging)
        self.sitecount = collections.Counter()   # (kind, call site) -> ops (ALG_SITECOUNT=1)
        self.nprov = {}                    # id(result array) -> (array, D, {element group: node})
        self.lists = []                    # node lists of the block sums (sacc / spick operands)

    # -------------------------------------------------------------- nodes
    def _new(self, val, kind, D, args):
        if _TRACE_CONST and kind == "const" and tuple(val) == _TRACE_CONST:     # (debug: ZK_TRACE_CONST)
            import traceback
            print(f"[trace-const] _new node {len(self.ops)}:\n" + "".join(traceback.format_stack()),
                  file=sys.stderr, flush=True)
        v = V(val)
        v.n = len(self.ops)
        self.ops.append((kind, D, args))
        if _SITECOUNT:
            f = sys._getframe(1)
            while f is not None and f.f_code.co_filename.endswith(("alg.py", "fe.py", "mlepub.py")):
                f = f.f_back
            self.sitecount[(kind, f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}" if f else "?")] += 1
        if _SITES:
            f = sys._getframe(1)
            while f is not None and f.f_code.co_filename.endswith(("alg.py", "fe.py")):
                f = f.f_back
            self.sites.append(f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}" if f else "?")
        if kind == "src" and _random(val):
            self.index(tuple(val), v.n)            # link candidates: sources and exported results
        return v

    def index(self, val, n):
        """byval[val] = n (link candidates by value)."""
        self.byval[val] = n

    def assert_eq(self, a, b, D):
        """Record a == b.  A plain copy (no provenance) resolves by value to the newest node of that value, which
        for an honest proof can be the other operand's own node: (n, n) binds nothing.
        Refused unless the single node is a constant or a challenge draw (copies of one draw, e.g. a claim point
        taken twice: a true structural equality); the call site must then compare values that keep their
        provenance (proto._fev, field.fred)."""
        na, nb = self.node(a, D), self.node(b, D)
        ph = getattr(self, "slotph", ())     # segment placeholders (zk/recur/segrec.py): traced values of other segments
        if na != nb and self.ops[na][0] == "const" and self.ops[nb][0] == "const" and na not in ph and nb not in ph:
            raise RuntimeError(f"recorded equality between two constants (both operands lost provenance): {na}, {nb}")
        if na == nb:
            kind, _, args = self.ops[na]
            if (kind == "const" and na not in ph) or (kind == "src" and all(isinstance(x, tuple) and x[0] == "x" for x in args)):
                return
            raise RuntimeError("recorded equality binds nothing (a plain copy of a traced value compared: "
                               f"compare the traced value itself): node {na} {kind} {str(args)[:80]}")
        self.asserts.append((na, nb))

    def ref(self, val, n):
        """A traced value for node n (with value val)."""
        v = V(val)
        v.n = n
        return v

    def link(self, val, D):
        """A traced node with value val (a copy made outside fe), or None."""
        if not _random(val):
            return None
        if sum(1 for x in val if x) < 2:
            # a single-limb value (a base-field element) is not linked by value: about 2^-31 per pair, a public
            # constant (a twiddle factor, an offset in a domain's constant term) could be rewired to a message
            # element of the recorded proof that happened to equal it.  Values with provenance never come here; the
            # cross-proof constant comparison (scripts/l1_unresolved_compare.py) catches a value that becomes a
            # constant this way.
            return None
        n = self.byval.get(val)
        if n is not None:
            if _LINKAUDIT:                    # (ZK_LINKAUDIT=1: where copies without provenance are linked by value)
                f, st = sys._getframe(1), []
                while f is not None and len(st) < 3:
                    if not f.f_code.co_filename.endswith(("alg.py", "fe.py")):
                        st.append(f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}")
                    f = f.f_back
                k0, _, ar = self.ops[n]
                shp = k0 + ("(" + ",".join(self.ops[x][0] for x in ar[:2] if isinstance(x, int) and 0 <= x < n) + ")"
                            if k0 in ("add", "sub", "mul") else "")
                self.audit[("link", " < ".join(st) + " -> " + shp)] += 1
            v = V(val)
            v.n = n
            return v
        if D == 8 and not any(val[4:]) and _random(val[:4]) and val[:4] in self.byval:
            return self._new(val, "emb", 8, (self.byval[val[:4]],))
        src = self._msgval(D).get(val)
        if src is not None:
            kind, key, ks = src
            return self._new(val, "src", D, [(kind, key, k) for k in ks])
        return None

    def _msgval(self, D):
        """value -> (kind, message or draw, flat indices) for the D-element rows and columns of sent
        messages and challenge arrays (indexed incrementally as they appear)."""
        if not hasattr(self, "_mv"):
            self._mv = {}
        idx, done = self._mv.setdefault(D, ({}, [0]))
        vs = self.rt.vsrc
        if len(vs) == done[0]:              # nothing sent or drawn since the last call
            return idx
        new = vs.values_from(done[0]) if hasattr(vs, "values_from") else list(vs.values())[done[0]:]
        for arr, kind, key, mp in new:
            if arr.ndim == 1 and arr.size % D == 0:
                arr = arr.reshape(-1, D)
            if arr.ndim != 2:
                continue
            a = arr % P
            fl = np.arange(arr.size).reshape(arr.shape) if mp is None else mp.reshape(arr.shape)
            groups = []
            if arr.shape[1] == D:
                groups += [(a[r], fl[r]) for r in range(arr.shape[0])]
            if arr.shape[0] == D:
                groups += [(a[:, c], fl[:, c]) for c in range(arr.shape[1])]
            for v, f in groups:
                v = tuple(int(x) for x in v)
                if _random(v):
                    idx.setdefault(v, (kind, key, [int(x) for x in f]))
        done[0] = len(vs)
        return idx

    def _site(self, kind):
        f = sys._getframe(2)
        while f is not None and f.f_code.co_filename.endswith(("alg.py", "fe.py")):
            f = f.f_back
        if f is not None:
            self.audit[(kind, f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}")] += 1

    def node(self, a, D):
        """The node of a value entering an op (a constant if untracked)."""
        if isinstance(a, V):
            return a.n
        a = tuple(int(x) % P for x in a)
        lk = self.link(a, D)
        if lk is not None:
            return lk.n
        if _random(a):
            self._site("const")
            if _TRACE_CONST and a == _TRACE_CONST:          # (debug: ZK_TRACE_CONST=v0,v1,...)
                import traceback
                print("[trace-const] created here:\n" + "".join(traceback.format_stack(limit=14)), file=sys.stderr,
                      flush=True)
            if sum(1 for x in a if x) >= 2:
                self._refuse_const(a)
        self.nconst += 1
        return self._new(a, "const", D, a).n

    def _refuse_const(self, a):
        """An extension value with no provenance and no node of its value: a value of the recorded proof would be a
        constant of the circuit (a bug of the call site: e.g. a device copy or a numpy product of a traced value).
        Refused; ZK_ALG_CONST_OK=1 records it (debugging only)."""
        if __import__("os").environ.get("ZK_ALG_CONST_OK") == "1":
            return
        f = sys._getframe(2)
        st = []
        while f is not None and len(st) < 4:
            if not f.f_code.co_filename.endswith(("alg.py", "fe.py")):
                st.append(f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}")
            f = f.f_back
        raise RuntimeError(f"recorder: an untracked extension value would be a constant of the circuit, at "
                           f"{' < '.join(st)} (value {a[:4]}...): give the verifier's value its provenance")

    def source(self, arr, D):
        """F.c of a numpy array: its elements' sources if it views a sent message or a challenge."""
        rt = self.rt
        if isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.shape[0] == D:
            nodes = lookup(self, arr, D)
            if nodes is not None:
                return self.ref(tuple(int(x) % P for x in arr), nodes[0])
        o = arr
        while o is not None and id(o) not in rt.vsrc:
            o = getattr(o, "base", None)
        val = tuple(int(x) % P for x in np.asarray(arr).reshape(-1))
        if o is None or not isinstance(arr, np.ndarray) or arr.ndim != 1:
            lk = self.link(val, D)
            if lk is not None:
                return lk
            self._site("untracked" if _random(val) else "small")
            if _random(val) and sum(1 for x in val if x) >= 2:
                self._refuse_const(val)
            return self._new(val, "const", D, val)
        base, kind, key, mp = rt.vsrc[id(o)]
        it = base.itemsize
        idx = [(arr.ctypes.data + j * arr.strides[0] - base.ctypes.data) // it for j in range(arr.shape[0])]
        srcs = [(kind, key, int(i) if mp is None else int(mp[i])) for i in idx]
        return self._new(val, "src", D, srcs)

_HOOK = [None]
_PAUSE = [None]                            # while hooks() is active: toggle(on) (set_tracing)


def set_tracing(on):
    """Pause (False) or resume (True) the algebra tracing of a recording in progress (segrec)."""
    if _PAUSE[0] is not None:
        _PAUSE[0](on)                             # while hooks() is active: the Alg being recorded (a callable)


@contextlib.contextmanager
def hooks(seen):
    """Trace fe.fe(4) and fe.fe(8) into seen[0].alg (the RecTranscript)."""
    from .. import fe as fm
    saved = {}

    def A():
        rt = seen[0]
        if not hasattr(rt, "alg"):
            rt.alg = Alg(rt)
        return rt.alg

    for D in (4, 8):
        F = fm.fe(D)
        saved[D] = {k: getattr(F, k) for k in ("c", "base", "add", "sub", "neg", "smul", "mul", "inv",
                                                "eq1", "eq", "lagrange", "dot")}
        S = saved[D]

        def c(a, D=D, S=S):
            if isinstance(a, V):
                return a
            if isinstance(a, np.ndarray):
                return A().source(a, D)
            if isinstance(a, tuple):
                return a
            return A().source(np.asarray(a), D)

        def base(v, D=D, S=S):
            r = S["base"](v)
            if _LINKAUDIT and _random(r):           # (ZK_LINKAUDIT: where random-looking base values are made)
                g = A()
                f, st = sys._getframe(1), []
                while f is not None and len(st) < 3:
                    if not f.f_code.co_filename.endswith(("alg.py", "fe.py")):
                        st.append(f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}")
                    f = f.f_back
                lk = g.link(tuple(r), D) if g is not None else None
                g.audit[("base", " < ".join(st) + (" -> linked " + g.ops[lk.n][0] if lk is not None else " -> new"))] += 1
            return r

        def bin_(kind, D=D, S=S):
            def f(a, b):
                g = A()
                r = S[kind](a, b)
                return g._new(r, kind, D, (g.node(a, D), g.node(b, D)))
            return f

        def neg(a, D=D, S=S):
            g = A()
            return g._new(S["neg"](a), "neg", D, (g.node(a, D),))

        def smul(a, s, D=D, S=S):
            g = A()
            return g._new(S["smul"](a, s), "smul", D, (g.node(a, D), int(s) % P))

        def inv(a, D=D, S=S):
            g = A()
            return g._new(S["inv"](a), "inv", D, (g.node(a, D),))

        F.c, F.base, F.neg, F.smul, F.inv = c, base, neg, smul, inv
        F.add, F.sub, F.mul = bin_("add"), bin_("sub"), bin_("mul")

        def eq1(a, b, F=F):
            ab = F.mul(a, b)
            return F.add(F.sub(F.sub(F.smul(ab, 2), a), b), F.one)

        def eq(al, bl, F=F):
            r = F.one
            for a, b in zip(al, bl):
                r = F.mul(r, F.eq1(a, b))
            return r

        def lagrange(vals, x, F=F, S=S):
            d = len(vals) - 1
            S["lagrange"]([F.zero] * (d + 1), F.zero)          # fills the weight cache
            w = fm._LW[d]
            xm = [F.sub(x, F.base(j)) for j in range(d + 1)]
            pre = [F.one]
            for j in range(d):
                pre.append(F.mul(pre[-1], xm[j]))
            res, suf = F.zero, F.one
            for i in range(d, -1, -1):
                res = F.add(res, F.smul(F.mul(F.mul(pre[i], suf), vals[i]), w[i]))
                suf = F.mul(suf, xm[i])
            return res

        def dot(al, bl, F=F):
            r = F.zero
            for a, b in zip(al, bl):
                r = F.add(r, F.mul(a, b))
            return r
        F.eq1, F.eq, F.lagrange, F.dot = eq1, eq, lagrange, dot

    def v_eq(a, b):
        r = tuple.__eq__(a, b)
        if r is True and isinstance(b, tuple) and seen and hasattr(seen[0], "alg"):
            g = seen[0].alg
            D = len(a)
            if isinstance(a, V) and isinstance(b, V) and a.n == b.n:
                return r                    # one traced value compared with itself: nothing to record
            g.assert_eq(a, b, D)
        return r

    def v_ne(a, b):
        r = v_eq(a, b)
        return r if r is NotImplemented else not r
    V.__eq__, V.__ne__, V.__hash__ = v_eq, v_ne, tuple.__hash__
    _HOOK[0] = A
    hooked = {D: {k: getattr(fm.fe(D), k) for k in saved[D]} for D in (4, 8)}
    parked = {}

    def toggle(on):
        """Tracing on / paused (segrec: a segmented recording traces only its own regions)."""
        rt = seen[0] if seen else None
        for D in (4, 8):
            F = fm.fe(D)
            for k in saved[D]:
                setattr(F, k, hooked[D][k] if on else saved[D][k])
        if rt is not None:
            if on and "alg" in parked:
                rt.alg = parked.pop("alg")
            elif not on and "alg" in rt.__dict__:
                parked["alg"] = rt.__dict__.pop("alg")
        _HOOK[0] = A if on else None
    _PAUSE[0] = toggle
    try:
        yield
    finally:
        _PAUSE[0] = None
        if "alg" in parked and seen:
            seen[0].alg = parked.pop("alg")
        _HOOK[0] = None
        for D in (4, 8):
            F = fm.fe(D)
            for k, f in saved[D].items():
                setattr(F, k, f)
        del V.__eq__, V.__ne__, V.__hash__


# ------------------------------------------------------------------ shadows of array code
# The verifier's array routines run unchanged; a shadow recomputes each result with traced fe ops on
# its inputs and registers the result array with the nodes of its values (provenance), so later reads
# of the result or of any view of it (F.c, other shadows) find the nodes; copies made by other numpy
# code are linked by value.
_ALG = [None]


def _host(t):
    import torch
    if torch.is_tensor(t):
        return t.detach().cpu().contiguous().numpy().view(np.uint32).astype(np.int64) if t.dtype == torch.int32 \
            else t.detach().cpu().numpy().astype(np.int64) % P
    return np.asarray(t, dtype=np.int64) % P


def _addr(a):
    """(data pointer, element strides, item size, base object) of a numpy array or torch tensor."""
    import torch
    if torch.is_tensor(a):
        b = a._base if a._base is not None else a
        return a.data_ptr(), list(a.stride()), a.element_size(), b
    o = a
    while getattr(o, "base", None) is not None and isinstance(o.base, np.ndarray):
        o = o.base
    return a.ctypes.data, [x // a.itemsize for x in a.strides], a.itemsize, o


def _groups(a, D):
    """Flat element addresses (relative, in items) of each value of a: the columns of a (D, m) array,
    or the single value of a (D,) array."""
    ptr, st, it, base = _addr(a)
    if len(st) == 1:
        return [[ptr // it + i * st[0] for i in range(D)]] if a.shape[0] == D else None, base
    if len(st) == 2 and a.shape[0] == D:
        return [[ptr // it + j * st[1] + i * st[0] for i in range(D)] for j in range(a.shape[1])], base
    return None, base


def register(g, res, outs, D):
    """Record that the values of result array res (columns, or one (D,) value) are the nodes outs."""
    if res is None or outs is None:
        return
    gs, base = _groups(res, D)
    if gs is None or len(gs) != len(outs):
        return
    ptr, _, it, _ = _addr(base)
    e = g.nprov.setdefault(id(base), (base, D, {}))
    if e[1] != D:                          # keys do not carry D: a base's table holds one D (lookup checks it too;
        return                             # a second D would overwrite the first D's links)
    tab = e[2]
    for grp, v in zip(gs, outs):
        tab[tuple(x - ptr // it for x in grp)] = v.n
        if _random(tuple(v)):
            g.index(tuple(int(x) % P for x in v), v.n)


def lookup(g, a, D):
    """Nodes of the values of a (columns / one value) if a is (a view of) a registered result."""
    try:
        gs, base = _groups(a, D)
    except Exception:
        return None
    if gs is None or id(base) not in g.nprov:
        return None
    b, Db, tab = g.nprov[id(base)]
    if b is not base or Db != D:
        return None
    ptr, _, it, _ = _addr(base)
    out = []
    for grp in gs:
        n = tab.get(tuple(x - ptr // it for x in grp))
        if n is None:
            return None
        out.append(n)
    return out


def colnodes(g, x, D):
    """Nodes of the columns of a (D, n) numpy array (or one (D,) value): a registered result, or a view
    of a message / challenge (source nodes); None if a column has no provenance."""
    if not isinstance(x, np.ndarray) or x.dtype != np.int64 or x.shape[0] != D or x.ndim not in (1, 2):
        return None
    nodes = lookup(g, x, D)
    if nodes is not None:
        return nodes
    o = x
    while o is not None and id(o) not in g.rt.vsrc:
        o = getattr(o, "base", None)
    from .. import fe as fm
    F = fm.fe(D)
    x2 = x.reshape(D, 1) if x.ndim == 1 else x
    if o is not None:
        return [F.c(x2[:, j]).n for j in range(x2.shape[1])]
    if x.ndim == 1:
        return None
    # columns of different origins (e.g. a point padded with zero columns): per column, when one has
    # provenance (the others are linked by value or constants)
    cols = [lookup(g, x2[:, j], D) for j in range(x2.shape[1])]
    if all(c is None for c in cols):
        return None
    return [c[0] if c is not None else F.c(np.ascontiguousarray(x2[:, j])).n for j, c in enumerate(cols)]


def _cols(F, a):
    """(D, n) array -> traced values per column; a 1-D array of another length is base-field values."""
    g, D = _ALG[0], len(F.zero)
    h = _host(a)
    if h.ndim == 1 and h.shape[0] != D:
        return [F.base(int(v)) for v in h]
    nodes = lookup(g, a, D)
    if h.ndim == 1:
        h = h.reshape(D, 1)
    if nodes is not None:
        return [g.ref(tuple(int(x) for x in h[:, j]), n) for j, n in enumerate(nodes)]
    if isinstance(a, np.ndarray) and a.dtype == np.int64:      # views of messages keep their sources
        a2 = a.reshape(D, 1) if a.ndim == 1 else a
        return [F.c(a2[:, j]) for j in range(a2.shape[1])]
    return [F.c(np.ascontiguousarray(h[:, j])) for j in range(h.shape[1])]


def _eq_tab(F, rs):
    t = [F.one]
    for r in rs:
        one_r = F.sub(F.one, r)
        t = [F.mul(x, one_r) for x in t] + [F.mul(x, r) for x in t]
    return t


def _fold(F, vals, r):
    return [F.add(lo, F.mul(r, F.sub(hi, lo))) for lo, hi in zip(vals[0::2], vals[1::2])]


def _mle(F, vals, rs):
    cur = list(vals)
    for r in rs:
        cur = _fold(F, cur, r)
    return cur[0]


def _shadows(fm):
    """(object, method name, traced recomputation(self, result, *args) -> traced result values or
    None) for the verifier's array code."""
    from .. import cpuops, gpcs
    from ..field import Ext

    def Fd(D):
        return fm.fe(D)

    def t_eq_rows(self, res, r):
        F = Fd(self.D)
        return _eq_tab(F, _cols(F, r))

    def t_eq_segments(self, res, r, segs, offs, total):
        F = Fd(self.D)
        import torch
        rr = _host(r).T if torch.is_tensor(r) else _host(r)
        rc = _cols(F, rr) if rr.shape[1] else []
        out = [F.zero] * total
        for (st, ln), off in zip(segs, offs):
            out[off:off + (1 << ln)] = _eq_tab(F, rc[st:st + ln])
        return out

    def t_fold(self, res, t, r, out=None):
        F = Fd(self.D)
        return _fold(F, _cols(F, t), F.c(_host(r).reshape(-1)))

    def t_base_fold(self, res, t, r):
        F = Fd(self.D)
        return _fold(F, _cols(F, _host(t).reshape(-1)), F.c(_host(r).reshape(-1)))

    def t_mul(self, res, a, b, out=None):
        F = Fd(self.D)
        return [F.mul(x, y) for x, y in zip(_cols(F, a), _cols(F, b))]

    def t_scale(self, res, a, s):
        F = Fd(self.D)
        sv = F.c(_host(s).reshape(-1))
        return [F.mul(x, sv) for x in _cols(F, a)]

    def t_add(self, res, a, b):
        F = Fd(self.D)
        return [F.add(x, y) for x, y in zip(_cols(F, a), _cols(F, b))]

    def t_dot(self, res, a, b):
        F = Fd(self.D)
        return [F.dot(_cols(F, a), _cols(F, b))]

    def t_dots(self, res, pairs):
        F = Fd(self.D)
        out = [F.dot(_cols(F, a), _cols(F, b)) for a, b in pairs]
        register(_ALG[0], res.T, out, self.D) if len(out) else None
        return None

    def t_sum(self, res, t):
        F = Fd(self.D)
        s = F.zero
        for x in _cols(F, t):
            s = F.add(s, x)
        return [s]

    def t_mle(self, res, t, r):
        F = Fd(self.D)
        k = r.shape[1]
        h = _host(t)
        if h.ndim == 1:
            return [_mle(F, [F.base(int(v)) for v in h[:1 << k]], _cols(F, r))]
        return [_mle(F, _cols(F, t)[:1 << k], _cols(F, r))]

    def t_to_dev(self, res, a):
        """CPUOps.to_dev / const: a (D, n) host array copied to a tensor keeps its columns' nodes (resolved by
        value, the zeros of a message, e.g. a one-hot table's empty blocks in blockcomb over more than 16 blocks,
        would become constants of the recorded proof)."""
        if not isinstance(a, np.ndarray) or a.ndim not in (1, 2) or a.shape[0] != self.D or a.dtype != np.int64:
            return None
        return _cols(Fd(self.D), a)

    def t_to_host(self, res, t):
        g = _ALG[0]
        nodes = lookup(g, t, self.D)
        if nodes is None:
            return None
        h = _host(res).reshape(self.D, -1)
        return [g.ref(tuple(int(x) for x in h[:, j]), n) for j, n in enumerate(nodes)]

    E_ops = {}
    for nm in ("add", "sub", "mul"):
        def t_e(self, res, a, b, nm=nm):
            F = Fd(self.D)
            A, Bv = np.asarray(a), np.asarray(b)
            if A.shape == Bv.shape:
                ca, cb = _cols(F, a), _cols(F, b)
            else:
                ca, cb = _cols(F, A), _cols(F, Bv)
                if len(ca) == 1:
                    ca = ca * len(cb)
                if len(cb) == 1:
                    cb = cb * len(ca)
            f = getattr(F, nm)
            return [f(x, y) for x, y in zip(ca, cb)]
        E_ops[nm] = t_e

    def t_e_inv(self, res, a):
        F = Fd(self.D)
        return [F.inv(x) for x in _cols(F, a)]

    def t_e_mle(self, res, vals, r):
        F = Fd(self.D)
        v = _host(vals)
        if v.ndim == 1:
            return [_mle(F, [F.base(int(x)) for x in v], _cols(F, r))]
        return [_mle(F, _cols(F, vals), _cols(F, r))]

    def t_acc_leaves(res, acc, coef, vals):
        """sum_k coef_k vals[q, k, s] (base message values times Fo) added to acc."""
        g = _ALG[0]
        F = Fd(8)
        cs = _cols(F, coef)
        i, arr = g.rt.recs[id(vals)] if id(vals) in g.rt.recs else (None, None)
        A = np.asarray(acc, dtype=np.int64)
        Q, n, _ = vals.shape
        for q in range(Q):
            for s in range(4):
                v = F.c(A[q, :, s])                # the previous accumulator (registered) or zeros
                for k in range(n):
                    x = int(vals[q, k, s]) % P
                    if i is None:                   # opened leaves without their message: they would be constants
                        raise RuntimeError("recorder: query-opening leaves without provenance (a copy of the message)")
                    b = g._new((x,) + (0,) * 7, "src", 8, [("m", i, (q * n + k) * 4 + s)] + [("k", 0, 0)] * 7)
                    v = F.add(v, g._new(tuple(y * x % P for y in cs[k]), "bmul", 8, (g.node(cs[k], 8), g.node(b, 8))))
                register(g, res[q, :, s], [v], 8)
        return None

    def t_emb(res, a):
        """gpcs._emb: F4 columns padded to F8."""
        g = _ALG[0]
        A = np.asarray(a)
        if A.ndim not in (1, 2) or A.shape[0] != 4:
            return None
        F4 = Fd(4)
        ins = _cols(F4, A if A.dtype == np.int64 else _host(A))
        return [g._new(tuple(x) + (0,) * 4, "emb", 8, (g.node(x, 4),)) for x in ins]

    def t_scatter(res, src, idx, K):
        """llm.scatter_cols: columns idx of a (D, K) zero table are src's columns."""
        F = Fd(src.shape[0])
        ins = _cols(F, src)
        out = [F.zero] * K
        for j, i in enumerate(idx.cpu().numpy().tolist()):
            out[i] = ins[j]
        return out

    def t_group_sum(res, src, dst, n):
        """llm.group_sum: column j sums the columns t of src with dst[t] = j."""
        F = Fd(src.shape[0])
        ins = _cols(F, src)
        out = [F.zero] * n
        for t, j in enumerate(dst.cpu().numpy().tolist()):
            out[j] = F.add(out[j], ins[t])
        return out

    def t_canon(res, a):
        """fe.canon: the same values (provenance of a's columns)."""
        g = _ALG[0]
        if isinstance(a, V) and _LINKFIX:
            # a traced value copied to numpy (e.g. a claimed value, _host / canon): its own node.  Linked by
            # value instead, it would take the last node of an equal value, which another node can share in
            # the recorded proof only (two claims equal there): wired so, layer 1 rejects other proofs
            return [g.ref(tuple(int(x) for x in np.asarray(res).reshape(-1)), a.n)]
        A = np.asarray(a)
        if A.ndim not in (1, 2) or A.shape[0] not in (4, 8):
            return None
        nodes = colnodes(g, A if A.dtype == np.int64 else A.astype(np.int64), A.shape[0])
        if nodes is None:
            return None
        R = np.asarray(res).reshape(A.shape[0], -1)
        return [g.ref(tuple(int(x) for x in R[:, j]), n) for j, n in enumerate(nodes)]

    from .. import llm, proto, fe as fem
    C = cpuops.CPUOps
    out = [(fem, "canon", t_canon), (gpcs, "canon", t_canon), (proto, "_host", t_canon), (llm, "group_sum", t_group_sum), (llm, "scatter_cols", t_scatter), (gpcs, "_emb", t_emb), (gpcs, "_acc_leaves", t_acc_leaves), (C, "eq_rows", t_eq_rows), (C, "eq_table", t_eq_rows),
           (C, "eq_segments", t_eq_segments), (C, "fold", t_fold), (C, "base_fold", t_base_fold),
           (C, "mul", t_mul), (C, "scale", t_scale), (C, "add", t_add), (C, "dot", t_dot),
           (C, "dots", t_dots), (C, "sum", t_sum), (C, "mle", t_mle), (C, "to_host", t_to_host), (C, "to_dev", t_to_dev), (C, "const", t_to_dev),
           (Ext, "inv", t_e_inv), (Ext, "mle_eval", t_e_mle)]
    out += [(Ext, nm, f) for nm, f in E_ops.items()]
    return out


@contextlib.contextmanager
def shadows(seen):
    from .. import fe as fm
    depth = [0]
    saved = []
    for obj, nm, tf in _shadows(fm):
        orig = getattr(obj, nm)
        saved.append((obj, nm, orig))

        def w(*a, _o=orig, _t=tf, _m=isinstance(obj, type), **k):
            depth[0] += 1
            try:
                res = _o(*a, **k)
            finally:
                depth[0] -= 1
            if depth[0] == 0 and seen and hasattr(seen[0], "alg"):
                g = _ALG[0] = seen[0].alg
                depth[0] += 1
                try:
                    outs = _t(a[0], res, *a[1:], **k) if _m else _t(res, *a, **k)
                    if outs:
                        register(g, res, outs, len(outs[0]))
                finally:
                    depth[0] -= 1
            return res
        setattr(obj, nm, w)
    import torch
    from .. import gpcs
    o_iadd, o_aeq, o_fold = torch.Tensor.index_add_, np.array_equal, gpcs._fold_checks

    def fold_checks(*a, **k):
        if seen and hasattr(seen[0], "alg"):
            _ALG[0] = seen[0].alg
            depth[0] += 1
            try:
                return fold_checks_traced(*a, **k)
            finally:
                depth[0] -= 1
        return o_fold(*a, **k)
    gpcs._fold_checks = fold_checks
    from .. import mlepub
    o_vi = mlepub.vocab_indicator

    def vocab_indicator(*a, **k):
        if seen and hasattr(seen[0], "alg"):
            _ALG[0] = seen[0].alg
            return vocab_indicator_traced(*a, **k)
        return o_vi(*a, **k)
    mlepub.vocab_indicator = vocab_indicator
    o_array = np.array

    def array(obj, *a, **k):
        res = o_array(obj, *a, **k)
        g = seen[0].alg if seen and hasattr(seen[0], "alg") else None
        if g is not None and isinstance(res, np.ndarray):
            if isinstance(obj, V):
                register(g, res, [obj], len(obj))
            elif isinstance(obj, (list, tuple)) and obj and all(isinstance(x, V) for x in obj) \
                    and res.ndim == 2 and res.shape[0] == len(obj):
                register(g, res.T, list(obj), res.shape[1])
        return res
    np.array = array
    o_cat, o_stack, o_hstack, o_acont = np.concatenate, np.stack, np.hstack, np.ascontiguousarray

    def _prop(res, parts, axis_cols):
        """Register res's columns as the parts' column nodes (parts joined along the column axis)."""
        g = seen[0].alg if seen and hasattr(seen[0], "alg") else None
        if g is None or not isinstance(res, np.ndarray) or res.ndim != 2 or res.shape[0] not in (4, 8) \
                or not axis_cols:
            return
        D = res.shape[0]
        nodes, any_ = [], False
        from .. import fe as fm
        for p_ in parts:
            x = np.asarray(p_)
            ns = colnodes(g, x, D) if isinstance(p_, np.ndarray) else None
            if ns is None:                  # (e.g. zero padding: constants, or values linked by value)
                if x.ndim not in (1, 2) or x.shape[0] != D:
                    return
                x2 = (x.reshape(D, 1) if x.ndim == 1 else x).astype(np.int64)
                ns = [fm.fe(D).c(np.ascontiguousarray(x2[:, j])).n for j in range(x2.shape[1])]
            else:
                any_ = True
            nodes += ns
        if not any_:
            return
        if len(nodes) == res.shape[1]:
            register(g, res, [g.ref(tuple(int(v) for v in res[:, j]), n) for j, n in enumerate(nodes)], D)

    def concatenate(arrs, axis=0, *a, **k):
        arrs = list(arrs)
        res = o_cat(arrs, axis, *a, **k)
        _prop(res, arrs, axis in (1, -1))
        return res

    def hstack(arrs, *a, **k):
        arrs = list(arrs)
        res = o_hstack(arrs, *a, **k)
        _prop(res, arrs, True)
        return res

    def stack(arrs, axis=0, *a, **k):
        arrs = list(arrs)
        res = o_stack(arrs, axis, *a, **k)
        if axis in (1, -1) and all(isinstance(x, np.ndarray) and x.ndim == 1 for x in arrs):
            _prop(res, arrs, True)
        return res

    def ascontiguousarray(x, *a, **k):
        res = o_acont(x, *a, **k)
        if res is not x and isinstance(x, np.ndarray):
            _prop(res, [x], True)
        return res
    np.concatenate, np.stack, np.hstack, np.ascontiguousarray = concatenate, stack, hstack, ascontiguousarray
    o_to = torch.Tensor.to

    def to(self, *a, **k):
        res = o_to(self, *a, **k)
        g = seen[0].alg if seen and hasattr(seen[0], "alg") else None
        if g is not None and res is not self and res.dim() in (1, 2) and res.shape[0] in (4, 8):
            D = res.shape[0]
            nodes = lookup(g, self, D)
            if nodes is not None:
                h = _host(res % P if res.dtype == torch.int64 else res).reshape(D, -1)
                register(g, res, [g.ref(tuple(int(x) for x in h[:, j]), n) for j, n in enumerate(nodes)], D)
        return res
    torch.Tensor.to = to

    def index_add_(self, dim, index, source, *a, **k):
        g = seen[0].alg if seen and hasattr(seen[0], "alg") else None
        traced = g is not None and depth[0] == 0 and dim == 1 and self.dim() == 2 and self.shape[0] in (4, 8)
        pre = self.detach().cpu().numpy().astype(np.int64) % P if traced else None
        res = o_iadd(self, dim, index, source, *a, **k)
        if traced:
            _ALG[0] = g
            F = fm.fe(self.shape[0])
            depth[0] += 1
            try:
                acc = {}
                sc = _cols(F, source)
                for t, j in enumerate(index.cpu().numpy().tolist()):
                    if j not in acc:
                        acc[j] = F.c(np.ascontiguousarray(pre[:, j]))
                    acc[j] = F.add(acc[j], sc[t])
            finally:
                depth[0] -= 1
        return res

    def array_equal(a, b, *x, **k):
        r = o_aeq(a, b, *x, **k)
        g = seen[0].alg if seen and hasattr(seen[0], "alg") else None
        if r and g is not None and depth[0] == 0:
            A, Bv = np.asarray(a), np.asarray(b)
            if A.ndim == 1 and A.size in (4, 8) and A.shape == Bv.shape:
                D = A.size
            elif A.ndim == 2 and A.shape[0] in (4, 8) and A.shape == Bv.shape:
                D = A.shape[0]
            else:
                return r
            _ALG[0] = g
            F = fm.fe(D)
            la, lb = lookup(g, a, D), lookup(g, b, D)
            if la is not None and lb is not None and list(la) == list(lb):
                return r                    # the same traced columns (e.g. one claim point taken twice)
            depth[0] += 1
            try:
                for u, v in zip(_cols(F, a), _cols(F, b)):
                    g.assert_eq(u, v, D)
            finally:
                depth[0] -= 1
        return r
    torch.Tensor.index_add_, np.array_equal = index_add_, array_equal
    # a column gather (t[:, idx]) and .contiguous() of a registered (D, n) tensor keep its columns' nodes: a gathered
    # copy resolved by value could wire the wrong one of two equal columns of the recorded proof (duplicate key
    # tiles, e.g. llm.py's score reduction G.to_dev(kv)[:, src])
    o_gi, o_ct = torch.Tensor.__getitem__, torch.Tensor.contiguous

    def _carry(res, nodes, D):
        h = _host(res).reshape(D, -1)
        register(_ALG[0], res, [_ALG[0].ref(tuple(int(x) for x in h[:, j]), n) for j, n in enumerate(nodes)], D)

    def getitem(self, key):
        res = o_gi(self, key)
        if seen and hasattr(seen[0], "alg") and depth[0] == 0 and isinstance(key, tuple) and len(key) == 2 \
                and key[0] == slice(None) and torch.is_tensor(key[1]) and key[1].dtype in (torch.int64, torch.int32) \
                and self.dim() == 2 and self.shape[0] in (4, 8):
            g = _ALG[0] = seen[0].alg
            nodes = lookup(g, self, self.shape[0])
            if nodes is not None:
                depth[0] += 1
                try:
                    _carry(res, [nodes[i] for i in key[1].tolist()], self.shape[0])
                finally:
                    depth[0] -= 1
        return res

    def contiguous(self, *a, **k):
        res = o_ct(self, *a, **k)
        if res is not self and seen and hasattr(seen[0], "alg") and depth[0] == 0 and res.dim() == 2 \
                and res.shape[0] in (4, 8):
            g = _ALG[0] = seen[0].alg
            nodes = lookup(g, self, res.shape[0])
            if nodes is not None:
                depth[0] += 1
                try:
                    _carry(res, nodes, res.shape[0])
                finally:
                    depth[0] -= 1
        return res
    torch.Tensor.__getitem__, torch.Tensor.contiguous = getitem, contiguous
    try:
        yield
    finally:
        torch.Tensor.__getitem__, torch.Tensor.contiguous = o_gi, o_ct
        for obj, nm, orig in saved:
            setattr(obj, nm, orig)
        torch.Tensor.index_add_, np.array_equal, gpcs._fold_checks = o_iadd, o_aeq, o_fold
        mlepub.vocab_indicator = o_vi
        np.array = o_array
        np.concatenate, np.stack, np.hstack, np.ascontiguousarray = o_cat, o_stack, o_hstack, o_acont
        torch.Tensor.to = o_to


# ------------------------------------------------------------------ evaluation
def evaluate(g, msgs, draws, qs=None, statement=None):
    """Values of every node for messages msgs and challenge draws (lists of base values), with the
    plain fe arithmetic; returns (values, indices of failing assertions)."""
    from .. import fe as fm
    val = [None] * len(g.ops)
    flat = {}
    so = sel_operands(g, statement or g.rt.statement)

    def src(s):
        kind, key, k = s
        if kind == "x":
            return int(draws[key][k]) % P
        if kind == "k":
            return key
        if kind == "q":
            return (int(qs[key]) >> k) & 1
        if kind == "s":
            return (int((statement or g.rt.statement)[key][k // 32]) >> (k % 32)) & 1
        if kind == "p":
            return int((statement or g.rt.statement)[key][k]) % P
        if key not in flat:
            flat[key] = np.asarray(msgs[key], dtype=np.int64).reshape(-1) % P
        return int(flat[key][k])
    for n, (kind, D, args) in enumerate(g.ops):
        F = fm.fe(D)
        if kind == "const":
            v = tuple(args)
        elif kind == "src":
            v = tuple(src(s) for s in args)
        elif kind == "emb":
            v = tuple(val[args[0]]) + (0,) * 4
        elif kind == "smul":
            v = F.smul(val[args[0]], args[1])
        elif kind == "bmul":
            v = F.smul(val[args[0]], val[args[1]][0])
        elif kind in ("sacc", "spick"):
            c, bn = so[n]
            prev = val[args[0]] if kind == "sacc" and args[0] >= 0 else F.zero
            v = F.add(F.smul(prev, c), val[bn] if bn >= 0 else F.zero)
        elif kind in ("neg", "inv"):
            v = getattr(F, kind)(val[args[0]])
        else:
            v = getattr(F, kind)(val[args[0]], val[args[1]])
        val[n] = v
    bad = [i for i, (a, b) in enumerate(g.asserts) if val[a] != val[b]]
    return val, bad


# ------------------------------------------------------------------ BaseFold query checks
def fold_checks_traced(F8, qs, NV, FL, olv, join, chal, M, odata, inj):
    """gpcs._fold_checks with no branch on the query positions (the trace has the same shape for every
    proof): a position (q >> a) << b + s is tracked symbolically, so window offsets, twiddle indices
    and domain points are bit products over traced query bits ("q", qi, b) or constants; twiddle
    inverses use the bits' inverse factors (tw[L][s] is multiplicative over the bits of s)."""
    from .. import rs
    g = _ALG[0]
    inv2 = (P + 1) // 2
    tw = rs.twiddles(NV + 1)
    n2 = NV - FL + 1
    xd = rs.domain_points(n2)
    one = F8.one
    bits = {}

    def qbit(qi, b):
        if (qi, b) not in bits:
            v = (int(qs[qi]) >> b) & 1
            bits[(qi, b)] = g._new((v,) + (0,) * 7, "src", 8, [("q", qi, b)] + [("k", 0, 0)] * 7)
        return bits[(qi, b)]

    def bmul(a, x):
        return g._new(tuple(y * x[0] % P for y in a), "bmul", 8, (g.node(a, 8), x.n))

    def select(vals, ib):
        """vals[index] for index bits ib (low first; ints or bit nodes)."""
        cur = list(vals)
        for b in ib:
            if isinstance(b, int):
                cur = cur[b::2]
            else:
                cur = [F8.add(x, bmul(F8.sub(y, x), b)) for x, y in zip(cur[0::2], cur[1::2])]
        assert len(cur) == 1
        return cur[0]

    def bitprod(qi, ib, fac, k0=1):
        """k0 prod_p (fac_p if bit p) as a traced base value; ib: bits (ints or nodes)."""
        k = k0
        for p, b in enumerate(ib):
            if isinstance(b, int) and b:
                k = k * fac[p] % P
        # 1 * k (an smul, k its scalar), not a constant node: a random-looking value, as F8.base or as a
        # constant node, is linked to a node of equal value (by the recorder, or by a segmented recording's
        # merge, segrec.merge_alg_vec), e.g. a message element equal to this twiddle factor in the recorded
        # proof (45 layers: every query check then failed for other proofs); the merge links constants only
        one = g.node((1,) + (0,) * 7, 8)
        node = g._new((k % P,) + (0,) * 7, "smul", 8, (one, k % P))
        for p, b in enumerate(ib):
            if not isinstance(b, int):
                node = F8.add(node, bmul(F8.smul(node, (fac[p] - 1) % P), b))
        return node

    def ibits(qi, a, b, s, width):
        """Bits of (q >> a) << b + s (s < 2^b), width bits."""
        return [(s >> p) & 1 if p < b else qbit(qi, a + p - b) for p in range(width)]

    for qi in range(len(qs)):
        a, b = 0, 2                                    # base = (q >> a) << b, held has 2^b values
        held = [F8.zero] * 4
        for c in join.get(0, []):
            held = [F8.add(h, F8.c(inj[c][qi, :, s])) for s, h in enumerate(held)]
        for L in range(FL):
            W = NV - L                                 # tw[L] has 2^W entries
            tinv = [pow(int(tw[L][1 << p]), P - 2, P) for p in range(W)]
            nh = []
            for t in range(len(held) // 2):
                x0, x1 = held[2 * t], held[2 * t + 1]
                f0 = F8.smul(F8.add(x0, x1), inv2)
                k = bitprod(qi, ibits(qi, a, b - 1, t, W), tinv, inv2)
                f1 = bmul(F8.sub(x0, x1), k)
                nh.append(F8.add(f0, F8.mul(chal[L], F8.sub(f1, f0))))
            held, b = nh, b - 1
            Ln = L + 1
            assert a + 2 - b == Ln or b < 0
            if Ln in olv:
                ov = odata[Ln][qi]
                sel = select([F8.c(ov[:, s]) for s in range(4)], ibits(qi, a, b, 0, 2))
                if sel != held[0]:
                    raise ValueError("pcs: fold consistency")
                held, a, b = [F8.c(ov[:, s]) for s in range(4)], Ln, 2
            for c in join.get(Ln, []):
                sym = [F8.c(inj[c][qi, :, s]) for s in range(4)]
                held = [F8.add(h, select(sym, ibits(qi, a, b, s, 2))) for s, h in enumerate(held)]
        Mc = [F8.c(M[:, k]) for k in range(M.shape[1])]
        for s, h in enumerate(held):
            x = bitprod(qi, ibits(qi, a, b, s, n2), [int(xd[1 << p]) for p in range(n2)])
            v = Mc[-1]
            for k in range(len(Mc) - 2, -1, -1):
                v = F8.add(bmul(v, x), Mc[k])
            if v != h:
                raise ValueError("pcs: final codeword consistency")


# ------------------------------------------------------------------ public inputs (outer layers)
def tracing():
    """The Alg being recorded, or None."""
    return _HOOK[0]() if _HOOK[0] is not None else None


def publish(vals, key="pub"):
    """Make the F4 values vals public inputs: value i is asserted equal to a source whose limbs are the
    statement elements ("p", key, 4 i + j) (outer layers: what the verified layer outputs)."""
    from .. import fe as fm
    g, F = tracing(), fm.fe(4)
    for i, v in enumerate(vals):
        v = F.c(v)
        s = g._new(tuple(v), "src", 4, [("p", key, 4 * i + j) for j in range(4)])
        g.asserts.append((g.node(v, 4), s.n))


def msg_base(arr, k):
    """Element k of the flat field message arr as a traced base value (limbs 1..3 zero)."""
    from .. import fe as fm
    g, F = tracing(), fm.fe(4)
    x = int(np.asarray(arr).reshape(-1)[k]) % P
    if g is None:
        return F.base(x)
    o = arr
    while o is not None and id(o) not in g.rt.vsrc:
        o = getattr(o, "base", None)
    assert o is not None and o is arr, "msg_base of an array that is not a message"
    _, kind, key, _ = g.rt.vsrc[id(o)]
    assert kind == "m"
    return g._new((x, 0, 0, 0), "src", 4, [("m", key, k)] + [("k", 0, 0)] * 3)


# ------------------------------------------------------------------ statement-dependent closed forms
def block_order(statement, skey):
    """The rows sorted by block (statement[key][r] >> cb): (permutation, keep flags, last sorted index of
    every block or -1).  Public: derived from the statement alone."""
    key, cb, Kv = skey
    blk = np.asarray(statement[key], dtype=np.int64) >> cb
    perm = np.argsort(blk, kind="stable")
    sb = blk[perm]
    keep = np.concatenate([[0], (sb[1:] == sb[:-1]).astype(np.int64)])
    end = np.full(Kv, -1, dtype=np.int64)
    end[sb[np.r_[sb[1:] != sb[:-1], True]]] = np.flatnonzero(np.r_[sb[1:] != sb[:-1], True])
    return perm, keep, end


def block_sums(g, F, xs, skey):
    """sum of xs[r] over the rows r of each block, with no branch on the statement: a chain over the
    rows sorted by block (sacc: acc_i = keep_i acc_(i-1) + xs[perm_i]) and one pick per block (spick:
    the chain at the block's last row, or 0); the trace records list positions, the statement gives
    perm, keep and the block ends."""
    perm, keep, end = block_order(g.rt.statement, skey)
    D = len(F.zero)
    lid = len(g.lists)
    g.lists.append([g.node(x, D) for x in xs])
    accs, prev = [], None
    for i in range(len(xs)):
        pv = tuple(prev) if prev is not None else F.zero
        val = tuple((int(keep[i]) * a + b) % P for a, b in zip(pv, xs[int(perm[i])]))
        prev = g._new(val, "sacc", D, (prev.n if prev is not None else -1, lid, i, skey))
        accs.append(prev)
    alid = len(g.lists)
    g.lists.append([a.n for a in accs])
    out = []
    for k in range(skey[2]):
        val = tuple(accs[int(end[k])]) if end[k] >= 0 else F.zero
        out.append(g._new(val, "spick", D, (alid, k, skey)))
    return out
def vocab_indicator_traced(pt, ys, cb, Kv, kind):
    """mlepub.vocab_indicator with no branch on the statement: each row's target enters as its bits
    (public-input sources ("s", key, 32 r + j), key naming the statement array), the low bits through
    the eq / lt closed form, the block index through a selector table over its high bits."""
    from .. import fe as fm
    from .. import mlepub
    g = _ALG[0]
    D = pt.shape[0]
    F = fm.fe(D)
    st = g.rt.statement or {}
    keys = [k for k, v in st.items() if v == list(ys)]
    assert len(keys) == 1, "vocabulary indicator of an unknown or ambiguous statement array"
    key = keys[0]
    lo = [F.c(pt[:, j]) for j in range(cb)]
    rbits = [F.c(pt[:, cb + j]) for j in range(pt.shape[1] - cb)]
    R = len(ys)
    assert R == 1 << len(rbits)
    er = mlepub.eq_rows(F, rbits, R)
    kb = max(1, (Kv - 1).bit_length())

    def sbit(r, j):
        v = (ys[r] >> j) & 1
        return g._new((v,) + (0,) * (D - 1), "src", D, [("s", key, 32 * r + j)] + [("k", 0, 0)] * (D - 1))
    ws = []
    for r in range(R):
        yl = [sbit(r, j) for j in range(cb)]
        if kind == "eq":
            f = F.one
            for x, b in zip(lo, yl):
                xb = F.mul(x, b)
                f = F.mul(f, F.add(F.sub(F.sub(F.smul(xb, 2), x), b), F.one))
        else:
            f = mlepub._cmp(F, lo, yl)[0]
        ws.append(F.mul(er[r], f))
    skey = (key, cb, Kv)
    out = block_sums(g, F, ws, skey)                     # out[k] = sum of the rows of block k
    if kind != "eq":
        above = block_sums(g, F, er, skey)
        run = F.zero
        for k in range(Kv - 1, -1, -1):
            out[k] = F.add(out[k], run)
            run = F.add(run, above[k])
    res = np.array(out, dtype=np.int64).T.copy()
    register(g, res, out, D)
    return res


def sel_operands(g, statement, ops=None):
    """Per sacc / spick op i: (coefficient, operand node) from the statement: sacc: keep_i and the
    perm_i-th node of its list; spick: 0 and the block's last chain node (or -1 for an empty block)."""
    out = {}
    cache = {}
    kk = g.ops.arrays()[0]
    for i in np.flatnonzero((kk == _KIND["sacc"]) | (kk == _KIND["spick"])).tolist():
        k, D, args = g.ops[i]
        skey = args[-1]
        if skey not in cache:
            cache[skey] = block_order(statement, skey)
        perm, keep, end = cache[skey]
        if k == "sacc":
            _, lid, j, _ = args
            out[i] = (int(keep[j]), g.lists[lid][int(perm[j])])
        else:
            lid, kk, _ = args
            out[i] = (0, g.lists[lid][int(end[kk])] if end[kk] >= 0 else -1)
    return out


def _dag_arrays(g):
    """Per-shape arrays of the op DAG (cached on g): kinds, D, operands, scalars, the constants (node,
    pool row), the source limbs per kind (node, limb, key, index), the assertions.  The source rows are gathered
    in chunks of source nodes into arrays of their final size (two passes: counts, then rows), and no whole-DAG kind
    masks are kept: the same arrays with less host memory at the peak (whole-pool index arrays are ~45 GiB at
    Qwen3-32B 4x4K)."""
    if hasattr(g, "_arr"):
        return g._arr
    kind, Dn, A, B, S = g.ops.arrays()

    def is_(*names):
        m = kind == _KIND[names[0]]
        for nm in names[1:]:
            m |= kind == _KIND[nm]
        return m
    a = A.copy()
    a[is_("const", "src", "spick")] = 0                            # sacc: previous chain node (-1: none)
    b = B.copy()
    b[~is_("add", "sub", "mul", "bmul")] = 0
    sc = S.copy()
    sc[~is_("smul")] = 0
    cn = np.flatnonzero(is_("const"))
    consts = (cn, A[cn])
    sn = np.flatnonzero(is_("src"))
    lk = np.frombuffer(g.ops.lk, dtype=np.int8) if len(g.ops.lk) else np.zeros(0, dtype=np.int8)
    lkey = np.frombuffer(g.ops.lkey, dtype=np.int64) if len(g.ops.lkey) else np.zeros(0, dtype=np.int64)
    lidx = np.frombuffer(g.ops.lidx, dtype=np.int64) if len(g.ops.lidx) else np.zeros(0, dtype=np.int64)

    def chunks(ch=1 << 22):
        """(node, limb, pool position) of every source limb, in node order, per chunk of source nodes."""
        for lo in range(0, len(sn), ch):
            s_ = sn[lo:lo + ch]
            cnt = B[s_]
            node = np.repeat(s_, cnt)
            limb = np.arange(len(node)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            yield node, limb, np.repeat(A[s_], cnt) + limb
    count = dict.fromkeys(_SRC, 0)
    for _, _, pool in chunks():
        k = lk[pool]
        for c, code in _SRC.items():
            count[c] += int(np.count_nonzero(k == code))
    srcs = {c: np.empty((count[c], 4), dtype=np.int64) for c in _SRC}
    off = dict.fromkeys(_SRC, 0)
    for node, limb, pool in chunks():
        k = lk[pool]
        for c, code in _SRC.items():
            m = k == code
            r = int(np.count_nonzero(m))
            if r:
                o = off[c]
                srcs[c][o:o + r, 0], srcs[c][o:o + r, 1] = node[m], limb[m]
                srcs[c][o:o + r, 2], srcs[c][o:o + r, 3] = lkey[pool[m]], lidx[pool[m]]
                off[c] += r
    assert off == count
    asr = np.array(g.asserts, dtype=np.int64).reshape(-1, 2)
    g._arr = (kind, Dn, a, b, sc, consts, srcs, asr)
    return g._arr


def source_scatter(g, msgs, draws, qs=None, statement=None):
    """eval_inputs' per-proof values without the (n, 8) array: (flat indices node * 8 + limb, values) of every
    source (messages, draws, query bits, statement bits and words, keys), and the selector operands
    {node: (sc, b)} of this statement (dagdev builds the node values on the card from these and the
    constants)."""
    kind, Dn, a, b, sc, _, srcs, asr = _dag_arrays(g)
    I, Vs = [], []

    def put(r, v):
        I.append(np.asarray(r[:, 0], dtype=np.int64) * 8 + np.asarray(r[:, 1], dtype=np.int64))
        Vs.append(np.asarray(v, dtype=np.int64))
    m = srcs["m"]
    if len(m):                              # one gather from all the messages' words (msgflat, shared with p2chip)
        from .msgflat import words
        Wm, off = words(msgs)
        put(m, Wm[off[m[:, 2]] + m[:, 3]])
    x = srcs["x"]
    if len(x):
        flat, off = flat_draws(draws)
        put(x, flat[off[x[:, 2]] + x[:, 3]])
    q = srcs["q"]
    if len(q):
        put(q, (np.asarray(qs, dtype=np.int64)[q[:, 2]] >> q[:, 3]) & 1)
    st = statement or g.rt.statement
    s = srcs["s"]
    for key in (np.unique(s[:, 2]) if len(s) else []):
        r = s[s[:, 2] == key]
        arr = np.asarray(st[g.ops.strkeys[key]], dtype=np.int64)
        put(r, (arr[r[:, 3] // 32] >> (r[:, 3] % 32)) & 1)
    s = srcs["p"]
    for key in (np.unique(s[:, 2]) if len(s) else []):
        r = s[s[:, 2] == key]
        put(r, np.asarray(st[g.ops.strkeys[key]], dtype=np.int64)[r[:, 3]] % P)
    k = srcs["k"]
    if len(k):
        put(k, k[:, 2])
    idx = np.concatenate(I) if I else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(Vs) if Vs else np.zeros(0, dtype=np.int64)
    return idx, vals, sel_operands(g, st)


def const_values(g):
    """(n, 8) node values with the constants filled (the rest 0)."""
    kind, Dn, a, b, sc, (cn, crow), srcs, asr = _dag_arrays(g)
    val = np.zeros((len(kind), 8), dtype=np.int64)
    pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8) if len(g.ops.cpool) else np.zeros((0, 8), np.int64)
    val[cn] = pool[crow]
    return val


def evaluate_fast(g, msgs, draws, qs=None, statement=None):
    """evaluate() with the sources gathered by numpy and the arithmetic in the compiled core (vcore):
    returns (values (n, 8), indices of failing assertions)."""
    from .. import vcore
    kind, Dn, a, b, sc, val, asr = eval_inputs(g, msgs, draws, qs, statement)
    vcore.eval_dag(kind, Dn, a, b, sc, val)
    bad = np.flatnonzero((val[asr[:, 0]] != val[asr[:, 1]]).any(axis=1)) if len(asr) else np.zeros(0, dtype=np.int64)
    return val, list(bad)


class Draws:
    """A proof's challenge draws as one flat array: draw i is flat[off[i]:off[i + 1]] (reshaped to shp[i]).  Indexes
    like the list of draws (draws[i][m]); the vectorized consumers read flat and off (flat_draws)."""

    def __init__(self, flat, off, shp):
        self.flat, self.off, self._shp = flat, off, shp      # shp: a list, or a function returning it

    @property
    def shp(self):
        if callable(self._shp):
            self._shp = self._shp()
        return self._shp

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        return self.flat[self.off[i]:self.off[i + 1]].reshape(self.shp[i])

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def flat_draws(draws):
    """(flat values int64, offsets) of a list of draws or a Draws."""
    if isinstance(draws, Draws):
        return draws.flat, draws.off
    off = np.concatenate([[0], np.cumsum([len(v) for v in draws])]).astype(np.int64)
    flat = np.concatenate([np.asarray(v, dtype=np.int64).reshape(-1) for v in draws]) if len(draws) else np.zeros(0, np.int64)
    return flat, off


def eval_inputs(g, msgs, draws, qs=None, statement=None):
    """The inputs of a DAG evaluation for one proof: (kind, Dn, a, b, sc, val, asr) with val (n, 8) int64
    holding the constants and sources, and b, sc carrying this statement's selector operands."""
    kind, Dn, a, b, sc, _, srcs, asr = _dag_arrays(g)
    val = const_values(g)
    m = srcs["m"]
    if len(m):
        m = m[np.argsort(m[:, 2], kind="stable")]
        keys, starts = np.unique(m[:, 2], return_index=True)
        for key, r in zip(keys, np.split(m, starts[1:])):
            flat = np.asarray(msgs[key], dtype=np.int64).reshape(-1) % P
            val[r[:, 0], r[:, 1]] = flat[r[:, 3]]
    x = srcs["x"]
    if len(x):
        flat, off = flat_draws(draws)
        val[x[:, 0], x[:, 1]] = flat[off[x[:, 2]] + x[:, 3]]
    q = srcs["q"]
    if len(q):
        val[q[:, 0], q[:, 1]] = (np.asarray(qs, dtype=np.int64)[q[:, 2]] >> q[:, 3]) & 1
    s = srcs["s"]
    if len(s):
        st = statement or g.rt.statement
        for key in np.unique(s[:, 2]):
            r = s[s[:, 2] == key]
            arr = np.asarray(st[g.ops.strkeys[key]], dtype=np.int64)
            val[r[:, 0], r[:, 1]] = (arr[r[:, 3] // 32] >> (r[:, 3] % 32)) & 1
    s = srcs["p"]
    if len(s):
        st = statement or g.rt.statement
        for key in np.unique(s[:, 2]):
            r = s[s[:, 2] == key]
            val[r[:, 0], r[:, 1]] = np.asarray(st[g.ops.strkeys[key]], dtype=np.int64)[r[:, 3]] % P
    k = srcs["k"]
    if len(k):
        val[k[:, 0], k[:, 1]] = k[:, 2]
    so = sel_operands(g, statement or g.rt.statement)
    if so:
        b, sc = b.copy(), sc.copy()
        idx = np.fromiter(so.keys(), dtype=np.int64)
        sc[idx] = [v[0] for v in so.values()]
        b[idx] = [v[1] for v in so.values()]
    return kind, Dn, a, b, sc, val, asr
