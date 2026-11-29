"""REFERENCE COPY (tests only): writers.py as of glm53-zk dc64692, the sequential check that writers.check replaced
(2026-11-27 speedup); tests/test_k8_wfast.py compares the two.  Not used by setup.

Setup-time check of the hypothesis of the per-tuple LogUp lemma (paper-zk, lem:logup-tuple; 2026-11-24 audit K8;
docs/spec-2026-11-26-k8-writer-ids.md).

The lemma gives "every read of an identifier returns the value its writer wrote" only when each (tag, id) of a memory is
written by at most one row whose numerator is not forced to zero.  A second writer of the same (tag, id), with a
multiplicity the prover chooses (committed) or a fixed one, lets the reads of that identifier return either value, and
the LogUp identity still holds.  check() refuses such a circuit before its verification key is made.

Terms (one LogUp identity: every domain of a layer):
  known      a column whose values the verifier has: role "public" (fixed columns, which the key commits, and statement
             columns, which the verifier computes from the statement)
  read       a lookup without a numerator (a table lookup), or one whose numerator is 0 or 1 on every row for every
             satisfying witness (known values, or Boolean committed columns: _read01).  dynamic=True only keeps a
             lookup out of the main proof's global table; it never makes a lookup a read
  writer     every other lookup with a numerator (the chips write with -m)
  live row   a writer row whose numerator is not forced to zero: its numerator with the known columns substituted is
             a nonzero constant, or contains a committed column that no constraint forces to zero on that row (a
             constraint that reduces on the row to c w^k, c != 0, forces w = 0; repeated until nothing changes, as
             zkl._inert).  A padding row is exempt only this way: its multiplicity is zero by a known selector, or a
             constraint forces it to zero
  memory tag a tag in ID_ARITY.  Its identifier is the first ID_ARITY[tag] components after the tag, which must be
             fixed columns or constants (or statement columns in LAYOUT_STMT)
  table tag  a tag in TABLE_TAGS: every writer's tuple known, no dynamic read (lemma part (b): numerator-1 lookups
             into fixed rows with arbitrary multiplicities; equal rows are harmless)
Refused: a writer whose tag is not known; a written tag in neither list; a table writer with a committed component or
a table tag read dynamically; a dynamic read whose tag is not known; an identifier that is not made of fixed columns;
a memory (tag, id) with two or more live writer rows (in any domains).  Statement columns are taken with the setup
statement's values (trusted: spec finding F2).

Cost: setup time only (the known columns, the writer rows' identifiers, one sort per memory tag); no proof message,
verifier step or soundness term changes.  No setting skips it (a key made without it would carry the same code identity);
only the BLAKE3 layer-1 tests call layer.setup(..., writer_check=False) (finding F1)."""
import numpy as np
from ..field import P
from ..sumcheck import FULL, ROW, COL

NSHOW = 5          # duplicates listed per refused tag


class WriterError(ValueError):
    pass


def _host(a):
    import torch
    if torch.is_tensor(a):
        a = a.cpu().numpy()
    return np.asarray(a).astype(np.int64, copy=False) % P


class Support:
    """A statement column that the statement fills on rows (indices into the rows of the unsplit domain: a domain
    "name#i" split by big.split holds rows [i 2^n, (i + 1) 2^n)), with values in values there (None: any field
    element; (0, 1): Boolean); on every other row it holds the same value for every statement (the setup domains'
    value).  Support(()) is a layout column.  stmtmap.StatementMap.support() declares layer 1's."""

    def __init__(self, rows=(), values=None):
        self.rows = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
        assert values in (None, (0, 1)), values
        self.values = values

    def __repr__(self):
        return f"Support({len(self.rows)} rows, values {self.values})"


class _Rows:
    """Column values of a domain over its K 2^n rows (block-major), computed on demand.  known(dom, col): "known"
    (the verifier has the values, the same for every proof under the key), "unknown", or a Support whose rows are
    this domain's (the statement fills them; the others are known)."""

    def __init__(self, dom, known):
        self.dom, self.known, self.cache, self.st = dom, known, {}, {}
        self.N = int(dom.K) << int(dom.n)

    def status(self, i):
        if i < 0:
            return "unknown"
        if i not in self.st:
            st = self.known(self.dom, self.dom.cols[i])
            if isinstance(st, Support) and not len(st.rows):
                st = "known"
            self.st[i] = st
        return self.st[i]

    def is_known(self, i):
        st = self.status(i)
        return isinstance(st, str) and st == "known"

    def mask(self, i):
        """1 on the rows the statement fills (Support status), int64 (N,)."""
        key = ("mask", i)
        if key not in self.cache:
            c = self.dom.cols[i]
            assert c.kind == FULL and int(self.dom.K) == 1, (self.dom.name, c.name, "statement support: FULL columns")
            m = np.zeros(self.N, dtype=np.int64)
            m[self.status(i).rows] = 1
            self.cache[key] = m
        return self.cache[key]

    def col(self, i):
        if i not in self.cache:
            d, c = self.dom, self.dom.cols[i]
            n, K = int(d.n), int(d.K)
            a = _host(c.data).reshape(-1)
            if c.kind == FULL:
                v = a
            else:
                w = n - c.c if c.kind == ROW else c.c            # in-block entries of the column: 2^w
                kb = 1 if c.shared else K
                a = a.reshape(kb, 1 << w)
                if c.kind == ROW:                                # row x reads entry x >> c
                    a = np.repeat(a, 1 << c.c, axis=1)
                else:                                            # row x reads entry x mod 2^c
                    a = np.tile(a, (1, 1 << (n - c.c)))
                v = np.broadcast_to(a, (K, 1 << n)).reshape(-1)
            assert v.shape[0] == self.N, (d.name, c.name, v.shape, self.N)
            self.cache[i] = v
        return self.cache[i]

    def split(self, poly):
        """poly = sum_m coef_m(rows) m over monomials m of unknown columns: {m: coef array or int}."""
        out = {}
        for mono, coef in poly.t.items():
            if any(i < 0 for i in mono):
                raise WriterError(f"writers: {self.dom.name}: layer parameters in a lookup or constraint")
            terms = [(int(coef) % P, ())]
            for i in mono:
                st = self.status(i)
                if isinstance(st, str) and st == "known":
                    terms = [(c * self.col(i) % P, u) for c, u in terms]
                elif isinstance(st, str):
                    terms = [(c, u + (i,)) for c, u in terms]
                else:                        # x = (its value off the statement's rows) + mask * (the statement's x)
                    mk = self.mask(i)
                    kp = self.col(i) * (1 - mk) % P
                    terms = [t for c, u in terms for t in ((c * kp % P, u), (c * mk % P, u + (i,)))]
            for c, u in terms:
                u = tuple(sorted(u))
                out[u] = (out[u] + c) % P if u in out else c
        return {u: c for u, c in out.items() if np.any(np.asarray(c) != 0)}

    def known_value(self, poly):
        """poly's values (N,) if it has only known columns, else None."""
        s = self.split(poly)
        if any(m for m in s):
            return None
        return np.broadcast_to(np.asarray(s.get((), 0), dtype=np.int64), (self.N,))


def _nz(v, N):
    return np.broadcast_to(np.asarray(v) != 0, (N,))


def _forced_zero(R, nums):
    """Rows on which each numerator in nums (split form) is forced to zero: {index: bool (N,)}."""
    d, N = R.dom, R.N
    need = {i for s in nums.values() for m in s for i in m}
    if not need:                     # known numerators: zero exactly where their value is zero
        return {k: ~_nz(s.get((), 0), N) for k, s in nums.items()}
    # the constraints that can force a needed column, closed under their other unknown columns
    unk = [{i for i in c.vars() if i < 0 or not R.is_known(i)} for c in d.constraints]
    use, V = set(), set(need)
    while True:
        add = {k for k, u in enumerate(unk) if k not in use and u & V}
        if not add:
            break
        use |= add
        V |= {i for k in add for i in unk[k]}
    cons = {k: R.split(d.constraints[k]) for k in use}
    zero = {i: np.zeros(N, dtype=bool) for i in V}

    def alive(m, coef):
        a = _nz(coef, N).copy()
        for i in set(m):
            a &= ~zero[i]
        return a
    while True:
        changed = False
        for k in sorted(use):
            al = {m: alive(m, c) for m, c in cons[k].items()}
            cnt = sum(a.astype(np.int32) for a in al.values()) if al else np.zeros(N, dtype=np.int32)
            for m, a in al.items():
                if m and len(set(m)) == 1:
                    w = m[0]
                    new = a & (cnt == 1) & ~zero[w]
                    if new.any():
                        zero[w] |= new
                        changed = True
        if not changed:
            break
    out = {}
    for k, s in nums.items():
        live = np.zeros(N, dtype=bool)
        for m, c in s.items():
            live |= alive(m, c) if m else _nz(c, N)
        out[k] = ~live
    return out


def status_of(stmt=None):
    """The column status function of check() (2026-11-26 review round 3, L2).  Fixed columns are known, witness
    columns unknown.  A statement column is known only as its declaration says: stmt[(domain, column)] (the exact
    name, or the unsplit domain's name for a "name#i" piece) is a Support (layer 1: stmtmap's declaration), an
    array (the outer layers' and zkl's spec: the same for every proof of the shape; zkl's key binds it), or (rows, k)
    (the spec's public-input map: the statement fills rows); a statement column without a declaration is unknown on
    every row."""
    stmt = stmt or {}

    def f(dom, col):
        from .layer import _role
        r = _role(dom, col)
        if r != "s":
            return "known" if r == "f" else "unknown"
        sd = stmt.get((dom.name, col.name))
        off = 0
        if sd is None and "#" in dom.name:
            base, i = dom.name.split("#", 1)
            sd = stmt.get((base, col.name))
            off = int(i) << int(dom.n)
        if sd is None:
            return "unknown"
        if isinstance(sd, tuple):
            sd = Support(sd[0])
        if not isinstance(sd, Support):
            return "known"
        r = sd.rows[(sd.rows >= off) & (sd.rows < off + (int(dom.K) << int(dom.n)))] - off
        return Support(r, sd.values)
    return f


# identifier arity of every memory tag of the layer chips (tuple after the tag: identifier, then value); a memory tag
# that is not listed is refused (a value position must never be taken for part of the identifier)
ID_ARITY = {
    64: 1, 65: 1,                                    # b3dom MEM, OUT (word id)
    70: 2, 71: 2, 72: 1, 73: 2, 74: 2,               # trxchip MEMC (c, local), OUTW (c, w), STREAM (pos), CNT (draw, i),
                                                     # CHAL (draw, m) (also p2chip's)
    75: 2, 76: 2, 77: 2, 78: 2, 79: 2, 80: 2, 81: 2,  # mrkchip MMEMC, MOUTW, MEL, MWD, QBIT (qi, b) (also p2chip's), QSH,
                                                     # CAPW
    82: 2, 83: 2, 84: 2,                             # algchip VAL (n, h), MVAL (msg, k), CHALV (Qwen: no F3 split)
    90: 1, 92: 2, 93: 2, 94: 2,                      # p2chip VAL (cid), QSH (qi, s), CAPW (msg, j), MID (t, 16 k + j)
}
# tags of fixed tables (lemma part (b)): every writer's tuple fixed, read only by table lookups.  A written tag in neither
# ID_ARITY nor TABLE_TAGS is refused (2026-11-26 review round 3, L3: the kind was inferred from the dynamic flag)
TABLE_TAGS = frozenset({7, 8, 32, 33, 34})           # 7- and 8-bit ranges (p2chip, trxchip, b3dom), b3dom XOR tables
assert not TABLE_TAGS & set(ID_ARITY)
MAX_BOOL = 8               # committed Boolean columns enumerated to show a read numerator is in {0, 1}


def _boolean(R, i):
    """Column i is Boolean: a constraint c (w - w^2) = 0, or a statement declaration with values (0, 1) (its other
    rows are known)."""
    st = R.status(i)
    if isinstance(st, Support) and st.values == (0, 1):
        return True
    for c in R.dom.constraints:
        t = c.t
        if set(t) == {(i,), (i, i)} and (t[(i,)] + t[(i, i)]) % P == 0:
            return True
    return False


def _read01(R, s):
    """The numerator (split form s) is in {0, 1} on every row for every satisfying witness: known values in {0, 1},
    or a polynomial in Boolean committed columns whose values over their cube are in {0, 1}."""
    U = sorted({i for m in s for i in m})
    if len(U) > MAX_BOOL or not all(_boolean(R, i) for i in U):
        return False
    N = R.N
    for x in range(1 << len(U)):
        a = {u: (x >> k) & 1 for k, u in enumerate(U)}
        v = np.zeros(N, dtype=np.int64)
        for m, c in s.items():
            if all(a[i] for i in m):
                v = (v + c) % P
        if np.any((v != 0) & (v != 1)):
            return False
    return True


def _pack(cols, r):
    """Identifier components (known arrays) at rows r as one exact int64 key (arity <= 2: components < p < 2^31), or
    a (len(r), a) uint32 array (arity > 2: packed per tag by _radix_pack, 4 bytes per component until then)."""
    if not cols:
        return np.zeros(len(r), dtype=np.int64)
    if len(cols) == 1:
        return np.ascontiguousarray(cols[0][r], dtype=np.int64)
    if len(cols) == 2:
        return cols[0][r] * P + cols[1][r]
    return np.stack([c[r].astype(np.uint32) for c in cols], axis=1)


def _radices(parts):
    """Per component of a tag's (n, a) keys: max + 1 over every part, if their product is below 2^62 (an exact
    mixed-radix int64 key), else None (lexsort)."""
    mx = np.zeros(parts[0].shape[1], dtype=object)
    for k in parts:
        if len(k):
            mx = np.maximum(mx, k.max(axis=0).astype(object))
    rad = [int(x) + 1 for x in mx]
    prod = 1
    for x in rad:
        prod *= x
    return rad if prod < 1 << 62 else None


def _radix_pack(k, rad):
    out = np.zeros(len(k), dtype=np.int64)
    for j, x in enumerate(rad):
        out = out * x + k[:, j].astype(np.int64)
    return out


def _radix_unpack(v, rad):
    v, out = int(v), []
    for x in reversed(rad):
        out.append(v % x)
        v //= x
    return tuple(reversed(out))


def check(doms, stmt=None, known=None, arity=None, tables=(), log=None):
    """Refuse (WriterError) a circuit whose LogUp memories have a (tag, id) with two live writer rows.  Returns a
    summary {tag: (kind, id arity, live writer rows)}, also kept in LAST with its digest.  stmt: the statement columns'
    declaration (status_of); known: another column status function (tests); arity, tables: memory and table tags
    beyond ID_ARITY and TABLE_TAGS (tests).

    Memory: per live writer row 8 bytes of key (one int64 for identifiers of arity <= 2) and 4 bytes of row index,
    kept until its tag is sorted; a domain's expanded known columns only while that domain is read."""
    known = known or status_of(stmt)
    ar = {**ID_ARITY, **(arity or {})}
    tabs = set(TABLE_TAGS) | set(tables)
    keys = {}               # memory tag -> [(domain index, lookup index, key array, live rows (int32/int64))]
    tab_written = set()
    dyn_tags, dyn_any = set(), False
    for di, d in enumerate(doms):
        R = _Rows(d, known)
        wl, nums = [], {}
        for l, (tag, vals, num) in enumerate(d.lookups):
            if num is not None:
                s = R.split(num)
                if not _read01(R, s):                    # a writer: its numerator can be other than 0 or 1
                    wl.append(l)                         # (the dynamic flag is not a security claim)
                    nums[l] = s
                    continue
            if not d.dyn[l]:                             # a table lookup (numerator 1, or gated by a 0/1 numerator)
                continue
            tv = R.known_value(tag)                      # a dynamic read, with or without a numerator (round 3, L1)
            if tv is None:
                dyn_any = True                           # a read whose tag the prover sets
            else:
                dyn_tags |= set(np.unique(tv).tolist())
        if not wl:
            continue
        fz = _forced_zero(R, nums)
        del nums
        rdt = np.int32 if R.N < 2 ** 31 else np.int64
        for l in wl:
            tag, vals, _ = d.lookups[l]
            tv = R.known_value(tag)
            if tv is None:
                raise WriterError(f"writers: {d.name} lookup {l}: the writer's tag is not a known column")
            live = np.flatnonzero(~fz[l])
            if not len(live):
                continue
            tl = tv[live]
            for t in np.unique(tl).tolist():
                r = live[tl == t]
                if t in tabs:
                    if any(R.known_value(v) is None for v in vals):
                        raise WriterError(f"writers: table tag {t} has a writer with a committed component "
                                          f"({d.name} lookup {l})")
                    tab_written.add(t)
                    continue
                a = ar.get(t)
                if a is None:
                    raise WriterError(f"writers: tag {t} is neither a declared memory (writers.ID_ARITY) nor a declared "
                                      f"table (writers.TABLE_TAGS) ({d.name} lookup {l})")
                comps = [R.known_value(v) for v in vals[:a]]
                if len(vals) < a or any(c is None for c in comps) or \
                        not all(R.is_known(i) for v in vals[:a] for i in v.vars()):
                    raise WriterError(f"writers: memory tag {t}: {d.name} lookup {l} writes an identifier whose "
                                      f"first {a} components are not all fixed (or declared layout) columns")
                keys.setdefault(t, []).append((di, l, _pack(comps, r), r.astype(rdt)))
                del comps
        del R, fz
    if dyn_any and (keys or tab_written):
        raise WriterError("writers: a dynamic read's tag is not a fixed column")
    summary = {}
    for t in sorted(tab_written):
        if t in dyn_tags:
            raise WriterError(f"writers: table tag {t} is read as a memory (dynamic read)")
        summary[t] = ("table", None, 0)
    for t in sorted(keys):
        a, parts = ar[t], keys.pop(t)
        rad = None
        if parts[0][2].ndim == 2:                       # arity > 2: an exact int64 key per tag when it fits
            rad = _radices([k for _, _, k, _ in parts])
            if rad is not None:                         # one part at a time: its uint32 components freed at once
                for i, (di, l, k, r) in enumerate(parts):
                    parts[i] = (di, l, _radix_pack(k, rad), r)
                    del k
        K = np.concatenate([k for _, _, k, _ in parts])
        summary[t] = ("memory", a, len(K))
        if len(K) < 2:
            continue
        if K.ndim == 1:
            Ks = np.sort(K)
            dv = np.unique(Ks[1:][Ks[1:] == Ks[:-1]])
            ndup = int(np.count_nonzero(Ks[1:] == Ks[:-1]))
        else:
            Ks = K[np.lexsort(K.T[::-1])]
            eq = np.all(Ks[1:] == Ks[:-1], axis=1)
            dv = np.unique(Ks[1:][eq], axis=0)
            ndup = int(np.count_nonzero(eq))
        del K, Ks
        if not ndup:
            continue
        ex, show = [], dv[:NSHOW]
        for x in show:
            where = []
            for di, l, k, r in parts:
                hit = np.flatnonzero(k == x) if k.ndim == 1 else np.flatnonzero(np.all(k == x, axis=1))
                where += [f"{doms[di].name}[lookup {l}, row {int(r[h])}]" for h in hit[:3]]
            xs = (x // P, x % P) if a == 2 else ((int(x),) if a == 1 else
                                                 _radix_unpack(x, rad) if rad is not None else tuple(int(y) for y in np.atleast_1d(x)))
            ex.append(f"id {tuple(int(y) for y in xs)}: " + " and ".join(where[:3]))
        raise WriterError(f"writers: memory tag {t}: {ndup} writer rows repeat a (tag, id) of another live writer "
                          f"(identifier arity {a}); the LogUp lemma needs one live writer per id: " + "; ".join(ex))
    if log is not None:
        mem = {t: s for t, s in summary.items() if s[0] == "memory"}
        log(f"[writers] {len(mem)} memory tags ({sum(s[2] for s in mem.values())} live writer rows, ids unique), "
            f"{len(summary) - len(mem)} table tags")
    LAST[:] = [summary, digest(summary)]
    return summary


LAST = [None, None]         # the last check's summary and digest (a kept key records the digest: scripts/outer_cached)


def digest(summary):
    """sha256 (hex) of a check's summary: what a kept verification key records to show the check ran when it was made."""
    import hashlib
    return hashlib.sha256(repr(sorted(summary.items())).encode()).hexdigest()
