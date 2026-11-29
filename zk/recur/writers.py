"""Setup-time check of the hypotheses (H5) of the per-tuple LogUp lemma (paper-zk, lem:logup-tuple; 2026-11-24 audit
K8): one live writer per memory identifier, and fewer than p reads per identifier (docs/spec-2026-11-29-k8-qwen.md;
port of origin/glm53-zk's writers.py, docs/spec-2026-11-26-k8-writer-ids.md and part F of
docs/spec-2026-11-28-coverage-pad.md, to the Qwen chips).

The lemma gives "every read of an identifier returns the value its writer wrote" only when each (tag, id) of a memory is
written by at most one row whose numerator is not forced to zero, and each identifier is read fewer than p times.  A
second writer of the same (tag, id), with a multiplicity the prover chooses (committed) or a fixed one, lets the reads
of that identifier return either value, and the LogUp identity still holds; p reads of one tuple contribute
p / (alpha - t) = 0.  check() refuses such a circuit before its verification key is made (layer.setup, zkl.setup).

Terms (one LogUp identity: every domain of a layer):
  known      a fixed column (role "public", not a statement column: the key commits it), or a statement column on the
             rows where its declaration (status_of; stmtmap.StatementMap.support() for layer 1, the spec for the outer
             and final layers) says it holds the same value for every statement
  read       a lookup without a numerator (a table lookup), or one whose numerator is 0 or 1 on every row for every
             satisfying witness (known values, or Boolean committed columns: _read01).  dynamic=True only keeps a
             lookup out of the main proof's global table; it never makes a lookup a read
  writer     every other lookup with a numerator (the chips write with -m)
  live row   a writer row whose numerator is not forced to zero: its numerator with the known columns substituted is
             a nonzero constant, or contains a committed column that no constraint forces to zero on that row (a
             constraint that reduces on the row to c w^k, c != 0, forces w = 0; repeated until nothing changes, as
             zkl._inert).  A padding row is exempt only this way: its multiplicity is zero by a known selector, or a
             constraint forces it to zero.  A read's live rows: those where its numerator is not forced to zero
             (_read_live: the same forcing analysis over the domain's read numerators)
  memory tag a tag in ID_ARITY.  Its identifier is the first ID_ARITY[tag] components after the tag, which must be
             known columns or constants on every row of the writer
  table tag  a tag in TABLE_TAGS: every writer's tuple known, no dynamic read (lemma part (b): numerator-1 lookups
             into fixed rows with arbitrary multiplicities; equal rows are harmless)
Refused: a writer whose tag is not known; a written tag in neither list; a table writer with a committed component or
a table tag read dynamically; a dynamic read whose tag is not known; an identifier that is not made of known columns;
a memory (tag, id) with two or more live writer rows (in any domains); a read whose tag is not known on a live row; an
identifier that may be read p or more times; a table tag with p or more live lookup rows (_fanout).

Identifier values are the columns' values mod p: an identifier the recorder allocated at or above p would alias another
one, which this check cannot see.  The allocators assert their bounds instead (algchip.node_bound, p2chip.Plan; spec
section 5).

Cost: setup time only (the known columns, the writer rows' identifiers, one sort per memory tag: domains scanned on
threads, each tag's keys searched by a bucketed parallel sort, with the results and messages of the sequential check
kept in writers_ref.py, tests/test_k8_wfast.py; a tag whose live read rows reach p gets one more pass for its exact
largest read count); no proof message, verifier step, key or soundness term changes.  No setting skips it (a key made
without it would carry the same code identity); only the BLAKE3 layer-1 tests call layer.setup(..., writer_check=False)
(GLM finding F1: trxchip's draw writer, not used by the Poseidon2 pipeline)."""
import os
import time
import numpy as np
from ..field import P
from ..sumcheck import FULL, ROW, COL

NSHOW = 5          # duplicates listed per refused tag


class WriterError(ValueError):
    pass


def _host(a):
    """a's values mod p as int64 (the reduction only when some value is outside [0, p): host columns are narrowed and
    reduced already; the result is never written)."""
    import torch
    if torch.is_tensor(a):
        a = a.cpu().numpy()
    a = np.asarray(a)
    if a.dtype == np.bool_ or (a.dtype.kind == "u" and a.dtype.itemsize <= 2):
        return a.astype(np.int64)
    a = a.astype(np.int64, copy=False)
    if a.size and (int(a.min()) < 0 or int(a.max()) >= P):
        a = a % P
    return a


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
                    terms = [(self.col(i) if _one(c) else c * self.col(i) % P, u) for c, u in terms]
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


def _one(c):
    return isinstance(c, int) and c == 1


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


ARRAY_REFUSED = frozenset({"algsel", "algsrc"})     # statement columns an array may not declare (status_of)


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
        if isinstance(sd, tuple) or (not isinstance(sd, Support)):
            _spec_agrees(dom, col, sd, off)
        if isinstance(sd, tuple):
            sd = Support(sd[0])
        if not isinstance(sd, Support):
            # an array declares the column known on every row: only for columns that hold the same values for every
            # proof of the shape (outer layers' p2pub).  algsrc and algsel are statement data in every layer that has
            # them (outer layers declare algsrc as (rows, k)); an array there would be one statement's values taken
            # as layout (review 2026-11-29 round 2, item 3: layer 1's own statement_cols passed as its declaration)
            if (dom.name.split("#", 1)[0]) in ARRAY_REFUSED:
                raise WriterError(f"writers: statement column {dom.name}.{col.name} declared by an array: "
                                  "declare it by a Support (stmtmap.StatementMap.support()) or (rows, k)")
            return "known"
        r = sd.rows[(sd.rows >= off) & (sd.rows < off + (int(dom.K) << int(dom.n)))] - off
        return Support(r, sd.values)
    return f


def _spec_agrees(dom, col, sd, off):
    """The check reads a declared statement column from the domain, the verifier from the key-bound spec
    (zkl.verify / layer.verify: an array's values, or for (rows, k) the public input on rows and 0 elsewhere).
    Refuses (WriterError) a domain whose column differs from what the verifier uses, so the check sees exactly the
    key's circuit (review 2026-11-29 of the kept final-layer check, item 1; docs/spec-2026-11-29-zkl-kept-check.md).
    off: the first row of a split piece "name#i" in the unsplit column."""
    a = _host(col.data).reshape(-1) % P
    N = a.shape[0]
    if isinstance(sd, tuple):
        rows = np.asarray(sd[0], dtype=np.int64).reshape(-1)
        rows = rows[(rows >= off) & (rows < off + N)] - off
        b = a.copy()
        b[rows] = 0
        if b.any():
            raise WriterError(f"writers: statement column {dom.name}.{col.name}: nonzero off the rows its (rows, k) "
                              f"declaration fills ({int(np.count_nonzero(b))} rows); the verifier takes 0 there")
        return
    ref = np.asarray(_host(sd), dtype=np.int64).reshape(-1) % P
    if ref.shape[0] < off + N or not np.array_equal(ref[off:off + N], a):
        raise WriterError(f"writers: statement column {dom.name}.{col.name}: the domain's values differ from its "
                          f"array declaration (the spec the key binds and the verifier uses)")


# identifier arity of every memory tag of the layer chips (tuple after the tag: identifier, then value); a memory tag
# that is not listed is refused (a value position must never be taken for part of the identifier)
ID_ARITY = {
    64: 1, 65: 1,                                    # b3dom MEM, OUT (word id)
    70: 2, 71: 2, 72: 1, 73: 2, 74: 2,               # trxchip MEMC (c, local), OUTW (c, w), STREAM (pos), CNT (draw, i),
                                                     # CHAL (draw, m) (also p2chip's)
    75: 2, 76: 2, 77: 2, 78: 2, 79: 2, 80: 2, 81: 2,  # mrkchip MMEMC, MOUTW, MEL, MWD, QBIT (qi, b) (also p2chip's), QSH,
                                                     # CAPW
    82: 2, 83: 2, 84: 2,                             # algchip VAL (n, h) (node ids < p: algchip.node_bound), MVAL
                                                     # (msg, k), CHALV (draw, m)
    90: 1, 92: 2, 93: 2, 94: 2,                      # p2chip VAL (cid), QSH (qi, s), CAPW (msg, j), MID (t, 16 k + j)
}
# tags of fixed tables (lemma part (b)): every writer's tuple fixed, read only by table lookups.  A written tag in neither
# ID_ARITY nor TABLE_TAGS is refused (2026-11-26 review round 3, L3: the kind was inferred from the dynamic flag)
TABLE_TAGS = frozenset({7, 8, 32, 33, 34})           # 7- and 8-bit ranges (p2chip, trxchip, b3dom), b3dom XOR tables
assert not TABLE_TAGS & set(ID_ARITY)
# the range tables' contents: every live table row of tag t is (v, 0, ...) with v < TABLE_RANGE[t] (review 2026-11-29
# round 1, item 4: a fixed tuple outside the range written under a table tag with a numerator outside {0, 1} would
# otherwise become a table row; lemma part (b) takes the table as given)
TABLE_RANGE = {7: 1 << 7, 8: 1 << 8}
KEYBITS = 62               # an arity > 2 identifier as one int64 key when its fields fit (else the reference search)
BUCKET_ROWS = 1 << 24      # _dups: keys per bucket of the parallel search (one sort below this)
CHUNK = 1 << 22            # _dups: keys per presorted chunk
MAX_BUCKETS = 1 << 14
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
    if not U:                        # known values (s's coefficients are below p)
        v = np.asarray(s.get((), 0))
        return not np.any((v != 0) & (v != 1))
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


ROW_BYTES = 640            # transient host memory of one domain's scan per row (measured: 562 B/row for a p2perm piece)
MEM_SHARE = 0.25           # share of MemAvailable the concurrent domain scans may take


def _mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) << 10
    except OSError:
        pass
    return None


def _threads(doms=None):
    """ZK_WRITERS_THREADS, else min(64, cores), capped so that the concurrent scans of the largest domains fit in
    MEM_SHARE of the available memory (the layer-1 build holds most of the host's memory at setup: Qwen3-32B 1 x 16K
    peaks at 130-150 GiB of 214).  The result does not depend on the thread count (tests/test_k8_wfast.py)."""
    if os.environ.get("ZK_WRITERS_THREADS"):
        return max(1, int(os.environ["ZK_WRITERS_THREADS"]))
    nt = min(64, os.cpu_count() or 1)
    ma = _mem_available()
    if doms and ma:
        rows = max(int(d.K) << int(d.n) for d in doms)
        nt = min(nt, max(1, int(MEM_SHARE * ma // (ROW_BYTES * rows))))
    return nt


def _pmap(f, items, nt):
    """[f(x) for x in items] on nt threads (numpy releases the GIL in its loops), in items' order; an exception is
    returned in its item's place (the caller raises the first in order, as a sequential loop would)."""
    def g(x):
        try:
            return f(x)
        except Exception as e:     # noqa: BLE001 (re-raised by the caller, in order)
            return _Err(e)
    if nt <= 1 or len(items) <= 1:
        return [g(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(nt, len(items))) as ex:
        return list(ex.map(g, items))


class _Err:
    def __init__(self, e):
        self.e = e


def _raise_first(res):
    for x in res:
        if isinstance(x, _Err):
            raise x.e


def _by_tag(tv, live):
    """(tag, writer rows) per tag value of the live rows, tags ascending."""
    if tv.strides[0] == 0:                       # a constant tag (a broadcast scalar)
        return [(int(tv[0]), live)]
    tl = tv[live]
    return [(t, live[tl == t]) for t in np.unique(tl).tolist()]


def _uniq(tv):
    return {int(tv[0])} if tv.strides[0] == 0 else set(np.unique(tv).tolist())


def _bits(comps, r):
    """Identifier components (known arrays, values below p) at rows r as one int64 key with a bit field per component
    (widths: the components' bit lengths over these rows), or (None, (len(r), a) uint32 components) when they need
    more than KEYBITS bits.  Fields in component order (first most significant): keys compare as the tuples do."""
    xs = [np.ascontiguousarray(c[r], dtype=np.int64) for c in comps]
    w = tuple(int(x.max()).bit_length() if len(x) else 0 for x in xs)
    if sum(w) > KEYBITS:
        return None, np.stack([x.astype(np.uint32) for x in xs], axis=1)
    key = xs[0]
    for x, wj in zip(xs[1:], w[1:]):
        key <<= wj
        key |= x
    return w, key


def _scan(d, known, ar, tabs, only=None, legacy=False, fanout=True):
    """One domain of check(): (dynamic-read tags, a dynamic read with an unknown tag, written table tags, memory parts
    [(tag, lookup, key, widths, rows)]).  Keys: arity <= 2 one int64 (c0 P + c1), arity > 2 _bits (widths None:
    uint32 components); legacy: _pack's keys (the reference path).  only: the memory tag whose parts to keep (with
    their rows); otherwise rows are dropped (check recomputes them for an error message).  Raises what check raised
    on this domain, in the same order."""
    R = _Rows(d, known)
    wl, nums = [], {}
    dyn_tags, dyn_any, tabw, parts = set(), False, set(), []
    rc = {}                 # fan-out: per tag, [reader rows whose numerator may be nonzero, those with an unknown id]
    rl = _read_live(R, d) if fanout and only is None else {}
    for l, (tag, vals, num) in enumerate(d.lookups):
        s = None
        if num is not None:
            s = R.split(num)
            if not _read01(R, s):
                wl.append(l)
                nums[l] = s
                continue
        if fanout and only is None:
            _reads(R, tag, vals, rl[l], ar, rc)
        if not d.dyn[l]:
            continue
        tv = R.known_value(tag)
        if tv is None:
            dyn_any = True
        else:
            dyn_tags |= _uniq(tv)
    if not wl:
        return dyn_tags, dyn_any, tabw, parts, rc
    fz = _forced_zero(R, nums)
    del nums
    for l in wl:
        tag, vals, _ = d.lookups[l]
        tv = R.known_value(tag)
        if tv is None:
            raise WriterError(f"writers: {d.name} lookup {l}: the writer's tag is not a known column")
        live = np.flatnonzero(~fz[l])
        if not len(live):
            continue
        for t, r in _by_tag(tv, live):
            if t in tabs:
                vv = [R.known_value(v) for v in vals]
                if any(x is None for x in vv):
                    raise WriterError(f"writers: table tag {t} has a writer with a committed component "
                                      f"({d.name} lookup {l})")
                if t in TABLE_RANGE and not (len(vv) and np.all(vv[0][r] < TABLE_RANGE[t]) and
                                             all(not np.any(x[r]) for x in vv[1:])):
                    raise WriterError(f"writers: table tag {t} has a live row outside its range [0, {TABLE_RANGE[t]}) "
                                      f"({d.name} lookup {l})")
                tabw.add(t)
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
            if only is not None and t != only:
                continue
            if legacy:
                w, k = None, _pack(comps, r)
            elif a <= 2:
                w, k = None, _pack(comps, r)
            else:
                w, k = _bits(comps, r)
            parts.append((t, l, k, w, r if only is not None else None))
    return dyn_tags, dyn_any, tabw, parts, rc


def _live_mask(R, s):
    """(N,) bool, or None for every row: the rows of a read (numerator split form s, None: no numerator, i.e. 1)
    whose numerator may be nonzero: some coefficient of s (its known part or a monomial's) is nonzero there."""
    if s is None:
        return None
    out = np.zeros(R.N, dtype=bool)
    for c in s.values():
        out |= _nz(c, R.N)
    return out


def _read_tag(R, tag, live):
    """(tag values (N,), refused): a read's tag, refused when it is not a known column on some live row."""
    tv, tu = _known_rows(R, tag)
    bad = tv is None or (tu is not None and (live is None or (tu & live).any()))
    return tv, bad


def _known_rows(R, poly):
    """(values (N,), unknown (N,) bool or None): poly's values on the rows where it is known (its committed and
    statement-filled parts vanish there: a Support column is known off the statement's rows), and the rows where it
    is not.  None, None if poly holds layer parameters."""
    try:
        s = R.split(poly)
    except WriterError:
        return None, None
    unk = None
    for m, c in s.items():
        if m:
            z = _nz(c, R.N)
            unk = z.copy() if unk is None else unk | z
    return np.broadcast_to(np.asarray(s.get((), 0), dtype=np.int64), (R.N,)), unk


def _read_live(R, d):
    """{lookup: live rows (N,) bool, or None for every row} of domain d's reads (lookups without a numerator, or with a
    numerator _read01 shows to be 0 or 1): the rows where the numerator is not forced to zero (_forced_zero over the
    domain's read numerators, all at once, so that _reads and _read_keys see the same rows; e.g. p2perm's (VAL, aid,
    x) read with numerator bit, which (1 - hassel) bit = 0 forces to zero off the Merkle rows).  If the forcing
    analysis meets layer parameters, the rows where some coefficient of the numerator is nonzero (_live_mask)."""
    nums, out = {}, {}
    for l, (_, _, num) in enumerate(d.lookups):
        if num is None:
            out[l] = None
            continue
        s = R.split(num)
        if _read01(R, s):
            nums[l] = s
    if nums:
        try:
            fz = _forced_zero(R, nums)
            out.update({l: ~fz[l] for l in nums})
        except WriterError:
            out.update({l: _live_mask(R, s) for l, s in nums.items()})
    return out


def _reads(R, tag, vals, live, ar, rc):
    """Fan-out counts of one read lookup (live: its live rows, _read_live) into rc {tag: [rows, rows with an unknown
    identifier]} (tag None: a read whose tag is not a known column on some live row: _fanout refuses it)."""
    tv, bad = _read_tag(R, tag, live)
    if bad:
        rc.setdefault(None, [0, 0])[0] += R.N if live is None else int(np.count_nonzero(live))
        return
    if tv.strides[0] == 0:                        # a constant tag: counts without row lists
        groups = [(int(tv[0]), live)]
    else:
        r = np.arange(R.N) if live is None else np.flatnonzero(live)
        groups = []
        for t, rr in _by_tag(tv, r):
            m = np.zeros(R.N, dtype=bool)
            m[rr] = True
            groups.append((t, m))
    for t, m in groups:
        n_ = R.N if m is None else int(np.count_nonzero(m))
        if not n_:
            continue
        e = rc.setdefault(t, [0, 0])
        e[0] += n_
        a = ar.get(t)
        if a is None:
            continue
        if len(vals) < a:
            e[1] += n_
            continue
        unk = None
        for v in vals[:a]:
            kv, ku = _known_rows(R, v)
            if kv is None:
                unk = np.ones(R.N, dtype=bool)
                break
            if ku is not None:
                unk = ku.copy() if unk is None else unk | ku
        if unk is not None:
            e[1] += int(np.count_nonzero(unk if m is None else unk & m))


def _read_keys(d, known, ar, t):
    """The identifier keys of domain d's reads of memory tag t with known identifiers, at their rows whose numerator
    may be nonzero: [(key array, bit widths)] as _scan's writer keys (arity <= 2: widths None)."""
    R = _Rows(d, known)
    a, out = ar[t], []
    rl = _read_live(R, d)
    for l, (tag, vals, num) in enumerate(d.lookups):
        if l not in rl:                             # a writer
            continue
        live = rl[l]
        tv, bad = _read_tag(R, tag, live)           # the same rows and tags as _reads
        if bad or len(vals) < a:
            continue                                # (counted by _reads: refused, or all rows unknown ids)
        ok = np.ones(R.N, dtype=bool) if live is None else live.copy()
        ok &= np.broadcast_to(tv == t, (R.N,))
        comps = []
        for v in vals[:a]:
            kv, ku = _known_rows(R, v)
            if kv is None:
                ok[:] = False
                break
            if ku is not None:
                ok &= ~ku                           # rows where the identifier is unknown: counted by _reads
            comps.append(kv)
        rr = np.flatnonzero(ok)
        if len(rr):
            out.append((None, _pack(comps, rr)) if a <= 2 else _bits(comps, rr))
    return out


def _maxcount(ks, nt):
    """(the largest multiplicity of a key, that key) over the int64 arrays ks (released from ks), by the bucketed
    sort of _dups (equal keys share a bucket)."""
    def one(seg):
        seg.sort()
        if not len(seg):
            return 0, None
        st = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
        run = np.diff(np.r_[st, len(seg)])
        j = int(np.argmax(run))
        return int(run[j]), int(seg[st[j]])
    res = _bucketed(ks, nt, one)
    best = max(res, key=lambda x: x[0]) if res else (0, None)
    return best


def _repack(k, w, W):
    """Keys with bit fields of widths w as keys with widths W (W >= w componentwise)."""
    if tuple(w) == tuple(W):
        return k
    out = np.zeros(len(k), dtype=np.int64)
    sh = sum(w)
    for wj, Wj in zip(w, W):
        sh -= wj
        out <<= Wj
        if wj:
            out |= (k >> sh) & ((1 << wj) - 1)
    return out


def _unbits(x, W):
    x, out = int(x), []
    for wj in reversed(W):
        out.append(x & ((1 << wj) - 1))
        x >>= wj
    return tuple(reversed(out))


def _dups(ks, nt):
    """(number of keys that repeat an earlier one, the repeated keys ascending) over the int64 arrays ks (sorted in
    place and released from ks).  Small inputs: one sort.  Large: each chunk sorted, the keys range-partitioned
    into buckets of about BUCKET_ROWS keys by splitters drawn from the sorted chunks (equal keys share a bucket),
    each bucket sorted; the same counts and keys as the one sort."""
    n = sum(len(k) for k in ks)
    if n <= BUCKET_ROWS:
        K = np.concatenate(ks) if len(ks) > 1 else ks[0]
        ks.clear()
        K.sort()
        eq = K[1:] == K[:-1]
        return int(np.count_nonzero(eq)), np.unique(K[1:][eq])

    def dup(seg):
        seg.sort()
        eq = seg[1:] == seg[:-1]
        nd = int(np.count_nonzero(eq))
        return nd, (np.unique(seg[1:][eq]) if nd else None)
    res = _bucketed(ks, nt, dup)
    dv = [v for _, v in res if v is not None]
    return sum(nd for nd, _ in res), (np.concatenate(dv) if dv else np.zeros(0, np.int64))


def _bucketed(ks, nt, fn):
    """[fn(bucket)] over the keys of the int64 arrays ks (released from ks), range-partitioned into buckets of about
    BUCKET_ROWS keys (equal keys share a bucket; each bucket a writable array fn may sort in place)."""
    n = sum(len(k) for k in ks)
    if n <= BUCKET_ROWS:
        K = np.concatenate(ks) if len(ks) > 1 else (ks[0] if ks else np.zeros(0, np.int64))
        ks.clear()
        return [fn(np.array(K, dtype=np.int64))]
    ch = [k[s:s + CHUNK] for k in ks for s in range(0, len(k), CHUNK)]
    ks.clear()                                   # the chunks keep their arrays alive until copied
    _raise_first(_pmap(lambda c: c.sort(), ch, nt))
    B = min(MAX_BUCKETS, -(-n // BUCKET_ROWS))
    step = max(1, n // (B * 256))
    smp = np.sort(np.concatenate([c[step // 2::step] for c in ch]))
    spl = np.unique(smp[(np.arange(1, B) * len(smp)) // B])
    del smp
    B = len(spl) + 1
    cut = _pmap(lambda c: np.concatenate([[0], np.searchsorted(c, spl), [len(c)]]), ch, nt)
    _raise_first(cut)
    cnt = np.diff(np.stack(cut), axis=1)                     # (chunks, B)
    start = np.concatenate([[0], np.cumsum(cnt.sum(axis=0))])
    off = start[:-1] + np.concatenate([np.zeros((1, B), np.int64), np.cumsum(cnt, axis=0)[:-1]])
    buf = np.empty(n, dtype=np.int64)

    def put(j):
        c, cu, o = ch[j], cut[j], off[j]
        for b in np.flatnonzero(cnt[j]).tolist():
            buf[o[b]:o[b] + cnt[j, b]] = c[cu[b]:cu[b + 1]]
        ch[j] = None
    _raise_first(_pmap(put, list(range(len(ch))), nt))

    res = _pmap(lambda b: fn(buf[start[b]:start[b + 1]]), list(range(B)), nt)
    _raise_first(res)
    del buf
    return res


def _legacy_tag(doms, t, a, parts):
    """check()'s per-tag search before the speedup (identifiers that need more than KEYBITS bits): parts
    [(domain index, lookup, _pack key, rows)]."""
    rad = None
    if parts[0][2].ndim == 2:
        rad = _radices([k for _, _, k, _ in parts])
        if rad is not None:
            for i, (di, l, k, r) in enumerate(parts):
                parts[i] = (di, l, _radix_pack(k, rad), r)
                del k
    K = np.concatenate([k for _, _, k, _ in parts])
    if len(K) < 2:
        return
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
        return
    ex, show = [], dv[:NSHOW]
    for x in show:
        where = []
        for di, l, k, r in parts:
            hit = np.flatnonzero(k == x) if k.ndim == 1 else np.flatnonzero(np.all(k == x, axis=1))
            where += [f"{doms[di].name}[lookup {l}, row {int(r[h])}]" for h in hit[:3]]
        xs = (x // P, x % P) if a == 2 else ((int(x),) if a == 1 else
                                             _radix_unpack(x, rad) if rad is not None else tuple(int(y) for y in np.atleast_1d(x)))
        ex.append(f"id {tuple(int(y) for y in xs)}: " + " and ".join(where[:3]))
    raise WriterError(_dupmsg(t, ndup, a, ex))


def _dupmsg(t, ndup, a, ex):
    return (f"writers: memory tag {t}: {ndup} writer rows repeat a (tag, id) of another live writer "
            f"(identifier arity {a}); the LogUp lemma needs one live writer per id: " + "; ".join(ex))


def _scan_all(doms, known, ar, tabs, nt):
    res = _pmap(lambda d: _scan(d, known, ar, tabs), doms, nt)
    _raise_first(res)
    return res


def check(doms, stmt=None, known=None, arity=None, tables=(), log=None):
    """Refuse (WriterError) a circuit whose LogUp memories have a (tag, id) with two live writer rows, or whose reads
    of one identifier, or lookups of one table tag, may reach p (_fanout).  Returns a summary {tag: (kind, id arity,
    live writer rows)}, also kept in LAST with its digest; the read bounds in FANOUT, counts and time in STATS (log:
    one line).  stmt: the statement columns'
    declaration (status_of); known: another column status function (tests); arity, tables: memory and table tags
    beyond ID_ARITY and TABLE_TAGS (tests).

    The domains are scanned on ZK_WRITERS_THREADS threads (default min(64, cores)) and each memory tag's keys are
    searched for repeats by a bucketed parallel sort (_dups); the result, the summary and every error message are
    those of the sequential search (writers_ref.py, tests/test_k8_wfast.py): domain errors are raised in domain
    order, tags in ascending order, and the rows an error lists are recomputed for the refused tag.

    Memory: per live writer row 8 bytes of key until its tag is searched, and 8 more while it is; a domain's
    expanded known columns only while that domain is scanned (one domain per thread)."""
    t0 = time.time()
    LAST[:] = [None, None]
    known = known or status_of(stmt)
    ar = {**ID_ARITY, **(arity or {})}
    tabs = set(TABLE_TAGS) | set(tables)
    nt = _threads(doms)
    res = _scan_all(doms, known, ar, tabs, nt)
    keys = {}               # memory tag -> [(domain index, lookup index, key array, bit widths)]
    tab_written, dyn_tags, dyn_any = set(), set(), False
    rcount = {}
    for di in range(len(res)):
        dt, da, tw, parts, rc = res[di]
        res[di] = None
        for t, (n_, u_) in rc.items():
            e = rcount.setdefault(t, [0, 0])
            e[0] += n_
            e[1] += u_
        dyn_tags |= dt
        dyn_any |= da
        tab_written |= tw
        for t, l, k, w, _ in parts:
            keys.setdefault(t, []).append((di, l, k, w))
    del res
    if dyn_any and (keys or tab_written):
        raise WriterError("writers: a dynamic read's tag is not a fixed column")
    summary = {}
    for t in sorted(tab_written):
        if t in dyn_tags:
            raise WriterError(f"writers: table tag {t} is read as a memory (dynamic read)")
        summary[t] = ("table", None, 0)
    for t in sorted(keys):
        a, parts = ar[t], keys.pop(t)
        summary[t] = ("memory", a, sum(len(p[2]) for p in parts))
        if summary[t][2] < 2:
            continue
        dis = sorted({di for di, _, _, _ in parts})
        W = None
        if a > 2:
            ws = [w for _, _, _, w in parts]
            if all(w is not None for w in ws):
                W = tuple(max(w[j] for w in ws) for j in range(a))
            if W is None or sum(W) > KEYBITS:          # the reference search, on recomputed rows
                del parts, ws
                lp = _pmap(lambda di: _scan(doms[di], known, ar, tabs, only=t, legacy=True)[3], dis, nt)
                _raise_first(lp)
                _legacy_tag(doms, t, a, [(di, l, k, r) for di, p in zip(dis, lp) for _, l, k, _, r in p])
                continue
            ks = _pmap(lambda p: _repack(p[2], p[3], W), parts, nt)
            _raise_first(ks)
        else:
            ks = [p[2] for p in parts]
        del parts
        ndup, dv = _dups(ks, nt)
        del ks
        if not ndup:
            continue
        show = dv[:NSHOW]

        def hits(di):                                   # the rows of domain di's writers of the shown ids
            out = []
            for _, l, k, w, r in _scan(doms[di], known, ar, tabs, only=t)[3]:
                if W is not None:
                    k = _repack(k, w, W)
                out.append((l, [r[np.flatnonzero(k == x)[:3]] for x in show]))
            return out
        hs = _pmap(hits, dis, nt)
        _raise_first(hs)
        ex = []
        for j, x in enumerate(show):
            where = [f"{doms[di].name}[lookup {l}, row {int(h)}]" for di, hl in zip(dis, hs) for l, hx in hl
                     for h in hx[j]]
            xs = (x // P, x % P) if a == 2 else (int(x),) if a < 2 else _unbits(x, W)
            ex.append(f"id {tuple(int(y) for y in xs)}: " + " and ".join(where[:3]))
        raise WriterError(_dupmsg(t, ndup, a, ex))
    fo = _fanout(doms, known, ar, tabs, rcount, nt)
    FANOUT[:] = [fo]
    mem = {t: s for t, s in summary.items() if s[0] == "memory"}
    tab = {t: fo.get(t, (0, False))[0] for t in sorted((set(fo) | set(summary)) & tabs)}
    STATS.clear()
    STATS.update(memory_tags=len(mem), writer_ids=sum(s[2] for s in mem.values()), table_tags=len(tab),
                 fanout=dict(fo), table_lookups=tab, table_total=sum(tab.values()), seconds=time.time() - t0,
                 domains=len(doms), threads=nt)
    if log is not None:
        log(f"[writers] {len(doms)} domains: {len(mem)} memory tags, {STATS['writer_ids']:,} writer identifiers "
            f"(live writer rows), each written once; max reads of one identifier per tag (bound, * exact): " +
            ", ".join(f"{t}: {b:,}{'*' if e else ''}" for t, (b, e) in fo.items() if t not in tab) +
            f"; table-tag lookups: " + ", ".join(f"{t}: {n:,}" for t, n in tab.items()) +
            f" (total {STATS['table_total']:,}); all < p = {P:,}; {STATS['seconds']:.1f}s on {nt} threads")
    LAST[:] = [summary, digest(summary)]
    return summary


STATS = {}                  # the last check's counts and time (the setup log line; tests)


FANOUT = [None]             # the last check's fan-out bounds {tag: (bound, exact)}
FAN_LIMIT = [P]             # read counts must stay below it (p; tests/test_fanout.py lowers it to exercise the paths)
EXACT = [os.environ.get("ZK_FANOUT_EXACT") == "1"]     # count every memory tag's exact maximum (log), not only above p


def _fanout(doms, known, ar, tabs, rcount, nt):
    """lem:logup-tuple needs every identifier's read count below p (a read count k >= p of a tuple no row writes, or
    one that differs from its writer's multiplicity by a multiple of p, vanishes from the LogUp sum mod p).  A read's
    numerator is in {0, 1} (that is what makes it a read), so an identifier of tag t is read at most once per reader
    row of tag t whose numerator may be nonzero, over every domain of the identity.  Per tag: that row count (plus
    reads whose tag is not a known column, counted against every tag) when it is below p; else, for a memory tag,
    the exact largest count of a known identifier over the reader rows with known identifiers, plus every reader row
    with an unknown identifier (it can name any identifier); a table tag above p is refused (its read values are
    witness).  Refuses (WriterError) a bound >= p.  Returns {tag: (bound, exact)} (docs/spec-2026-11-28-coverage-pad.md)."""
    anyr = rcount.pop(None, [0, 0])[0]
    if anyr:                # a read whose tag is witness can name any tag, also one no other read names: refused
        raise WriterError(f"writers: fan-out: {anyr} read rows whose tag is not a known column (each could read any "
                          f"tag; lem:logup-tuple needs every tag's read counts bounded)")
    out = {}
    for t in sorted(rcount):
        n_, u_ = rcount[t]
        if n_ < FAN_LIMIT[0] and not (EXACT[0] and t in ar and t not in tabs):
            out[t] = (n_, False)
            continue
        if t in tabs or t not in ar:
            raise WriterError(f"writers: fan-out: tag {t} has {n_} >= p ({FAN_LIMIT[0]}) reader rows and is not a memory with known "
                              f"identifiers (lem:logup-tuple needs each read count below p)")
        a = ar[t]
        rk = _pmap(lambda d: _read_keys(d, known, ar, t), doms, nt)    # domains on threads (the memory cap)
        _raise_first(rk)
        parts = [x for r in rk for x in r]
        del rk
        if a > 2:
            ws = [w for w, _ in parts]
            if any(w is None for w in ws):
                raise WriterError(f"writers: fan-out: tag {t}: identifiers wider than {KEYBITS} bits")
            W = tuple(max(w[j] for w in ws) for j in range(a)) if ws else ()
            if sum(W) > KEYBITS:
                raise WriterError(f"writers: fan-out: tag {t}: identifiers wider than {KEYBITS} bits")
            ks = []
            while parts:                            # repacked one part at a time, the original released
                w, k = parts.pop(0)
                ks.append(_repack(k, w, W))
                del k
        else:
            ks = [k for _, k in parts]
        del parts
        mx, _ = _maxcount(ks, nt)
        b = mx + u_
        if b >= FAN_LIMIT[0]:
            raise WriterError(f"writers: fan-out: tag {t}: an identifier read up to {mx} times by known reads plus {u_} "
                              f"reads of unknown identifiers ({b} >= the limit {FAN_LIMIT[0]} = p; lem:logup-tuple needs each read count below p)")
        out[t] = (b, True)
    return out


LAST = [None, None]         # the last check's summary and digest (a kept key records the digest: scripts/outer_cached)


def digest(summary):
    """sha256 (hex) of a check's summary: what a kept verification key records to show the check ran when it was made."""
    import hashlib
    return hashlib.sha256(repr(sorted(summary.items())).encode()).hexdigest()
