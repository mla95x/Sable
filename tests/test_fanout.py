"""Fan-out of the LogUp memories and tables (lem:logup-tuple needs every identifier's read count below p, and fewer than
p lookups per table tag; docs/spec-2026-11-29-k8-qwen.md section 3; port of origin/glm53-zk's test).  writers.check bounds, per tag and over every domain of one
identity, how often one identifier can be read: the reader rows whose numerator may be nonzero when that is below p,
else the exact largest count over reads with known identifiers plus every read with an unknown identifier.

Why it is needed (the forgery): k reads of a tuple t contribute k / (alpha - t) to the LogUp sum, which is 0 when
k = p, so p reads of a tuple nobody writes (a read returning a value no writer wrote) balance.  Checked below in the
field; a circuit with p reader rows is too large to build, so the check's paths are exercised with the limit lowered
to L = 6 (writers.FAN_LIMIT), the same comparisons:
  many     8 reads of one identifier (known): refused (8 >= L)
  spread   8 reader rows over 4 identifiers (2 each): the per-tag row count 8 >= L, the exact count 2: accepted
  unknown  the spread reads plus 4 reads of a committed identifier: 2 + 4 = 6 >= L: refused
  tagless  8 reads of identifier 1 whose tag is a committed column (review 2026-11-28, item 1: they were counted
           only against tags some known-tag read had): refused
  mixedtag 8 reads of identifier 1 whose tag is known (210) on the live rows and a witness column elsewhere (review
           round 2, item 1: those rows reached neither a key nor the unknown count on the exact path): refused
  forced   8 rows reading identifier 1 with a Boolean numerator that a constraint forces to zero on 4 of them:
           4 < L: accepted (with all 8 live: refused)
  table    a table tag (211) looked up 8 times without a numerator (padding rows count): 8 >= L: refused; 4 lookups
           accepted
  honest   the layer chips of tests/test_p2layer1 with the real limit p: accepted, the bounds logged
Controls: FANOUT_CONTROL=1 (this code with the fan-out pass removed) and K8_CONTROL=1 (the code before the change,
6518d47, which has no writer check: each circuit is given to layer.setup, which goes on to commit the fixed columns,
and stops there without a GPU): every circuit accepted.
Host only:  CUDA_VISIBLE_DEVICES= ZK_HASH=poseidon2 python -m tests.test_fanout"""
import os
import numpy as np

TAG = 210
TTAG = 211          # a table tag (registered as one in _check)
L = 6
CONTROL = os.environ.get("FANOUT_CONTROL") == "1"
OLD = os.environ.get("K8_CONTROL") == "1"


def _writer(ids, mult):
    from zk import domain as dm
    n = max(2, (len(ids) - 1).bit_length())
    d = dm.Domain("w", n, 1)
    a = np.zeros(1 << n, dtype=np.int64)
    a[:len(ids)] = ids
    m = np.zeros(1 << n, dtype=np.int64)
    m[:len(ids)] = mult
    live = (np.arange(1 << n) < len(ids)).astype(np.int64)
    # padding rows: identifier 1000 + row (distinct), multiplicity 0
    a[len(ids):] = 1000 + np.arange(len(ids), 1 << n)
    d.lookup(TAG, d.col("id", a, role="public"), d.col("v", np.arange(1 << n, dtype=np.int64)),
             num=-d.col("m", m, role="public"))
    del live
    return d


def _reader(ids, committed=False, name="r"):
    from zk import domain as dm
    n = max(2, (len(ids) - 1).bit_length())
    d = dm.Domain(name, n, 1)
    a = np.zeros(1 << n, dtype=np.int64)
    a[:len(ids)] = ids
    act = (np.arange(1 << n) < len(ids)).astype(np.int64)
    rid = d.col("rid", a) if committed else d.col("rid", a, role="public")
    d.lookup(TAG, rid, d.col("x", np.zeros(1 << n, dtype=np.int64)), num=d.col("act", act, role="public"),
             dynamic=True)
    return d


def _reader_tagless(n_reads):
    from zk import domain as dm
    n = max(2, (n_reads - 1).bit_length())
    d = dm.Domain("ru", n, 1)
    act = (np.arange(1 << n) < n_reads).astype(np.int64)
    d.lookup(d.col("tg", np.full(1 << n, TAG, dtype=np.int64)), d.col("rid", np.ones(1 << n, dtype=np.int64),
             role="public"), d.col("x", np.zeros(1 << n, dtype=np.int64)), num=d.col("act", act, role="public"))
    return d


def _reader_mixedtag(n_reads):
    from zk import domain as dm
    n = max(3, (n_reads - 1).bit_length() + 1)
    d = dm.Domain("rm", n, 1)
    act = (np.arange(1 << n) < n_reads).astype(np.int64)
    a = d.col("act", act, role="public")
    w = d.col("w", np.zeros(1 << n, dtype=np.int64))
    d.lookup(a * TAG + (1 - a) * w, d.col("rid", np.ones(1 << n, dtype=np.int64), role="public"),
             d.col("x", np.zeros(1 << n, dtype=np.int64)), num=a)
    return d


def _reader_forced(n_reads, n_live):
    """n_reads rows reading identifier 1 with numerator bit (Boolean), and (1 - sel) bit = 0 with sel 1 on the first
    n_live rows: only those can read (the others' numerator is forced to zero), as p2perm's (VAL, aid, x) reads."""
    from zk import domain as dm
    n = max(2, (n_reads - 1).bit_length())
    d = dm.Domain("rf", n, 1)
    sel = (np.arange(1 << n) < n_live).astype(np.int64)
    sc = d.col("sel", sel, role="public")
    bit = d.col("bit", sel.copy())
    d.zero(bit * (1 - bit))
    d.zero((1 - sc) * bit)
    d.lookup(TAG, d.col("rid", np.ones(1 << n, dtype=np.int64), role="public"),
             d.col("x", np.zeros(1 << n, dtype=np.int64)), num=bit, dynamic=True)
    return d


def _table(n_reads):
    """The table domain of tag TTAG (values 0..3, committed multiplicities) and a reader domain of n_reads rows that
    looks up (TTAG, 0) without a numerator on every row (the last rows are padding)."""
    from zk import domain as dm
    t = dm.Domain("tab", 2, 1)
    t.lookup(TTAG, t.col("v", np.arange(4, dtype=np.int64), role="public"),
             num=-t.col("m", np.array([n_reads, 0, 0, 0], dtype=np.int64)))
    n = max(2, (n_reads - 1).bit_length())
    assert 1 << n == n_reads
    r = dm.Domain("tr", n, 1)
    r.lookup(TTAG, r.col("x", np.zeros(1 << n, dtype=np.int64)))
    return [t, r]


def _old_setup(doms):
    """K8_CONTROL: the code before the change: layer.setup goes on to commit the fixed columns (CUDA here)."""
    from zk.recur import layer
    try:
        layer.setup(doms, queries=6, grind=2)
        return "accepted"
    except (RuntimeError, AssertionError, AttributeError) as e:
        if "CUDA" in str(e) or "cuda" in str(e) or "GPU" in str(e):
            return "accepted"
        raise


def _check(doms):
    if OLD:
        try:
            import zk.recur.writers  # noqa: F401
            raise AssertionError("K8_CONTROL=1 on code that has zk/recur/writers.py")
        except ImportError:
            return _old_setup(doms)
    from zk.recur import writers
    if CONTROL:
        o = writers._fanout
        writers._fanout = lambda *a, **k: {}
    try:
        writers.check(doms, arity={TAG: 1}, tables=(TTAG,), log=print)
        return "accepted"
    except writers.WriterError as e:
        return f"refused: {e}"
    finally:
        if CONTROL:
            writers._fanout = o


def run():
    from zk.field import P
    writers = None
    if not OLD:
        from zk.recur import writers
    # the forgery in the field: p copies of 1 / (alpha - t) sum to zero
    alpha, t = 123456789, 999
    inv = pow((alpha - t) % P, P - 2, P)
    assert (P * inv) % P == 0 and ((P - 1) * inv) % P != 0
    print("p reads of an unwritten tuple contribute p / (alpha - t) = 0 to the LogUp sum: they balance")
    if writers is not None:
        writers.FAN_LIMIT[0] = L
    try:
        res = {
            "many": _check([_writer([1, 2], [8, 0]), _reader([1] * 8)]),
            "spread": _check([_writer([1, 2, 3, 4], [2, 2, 2, 2]), _reader([1, 1, 2, 2, 3, 3, 4, 4])]),
            "_spread_bounds": dict(writers.FANOUT[0]) if writers is not None and not CONTROL else None,
            "unknown": _check([_writer([1, 2, 3, 4], [3, 2, 3, 2]), _reader([1, 1, 2, 2, 3, 3, 4, 4]),
                               _reader([1, 3, 1, 3], committed=True, name="rc")]),
            "tagless": _check([_writer([1, 2], [8, 0]), _reader_tagless(8)]),
            "mixedtag": _check([_writer([1, 2, 3, 4], [8, 0, 0, 0]), _reader_mixedtag(8),
                                _reader([2, 3, 4, 2, 3, 4], name="r2")]),
            "forced": _check([_writer([1, 2], [4, 0]), _reader_forced(8, 4)]),
            "forced8": _check([_writer([1, 2], [8, 0]), _reader_forced(8, 8)]),
            "table": _check(_table(8)),
            "table4": _check(_table(4)),
        }
        ex = res.pop("_spread_bounds")
    finally:
        if writers is not None:
            writers.FAN_LIMIT[0] = P
    for k, v in res.items():
        print(f"{k}: {v[:150]}")
    if CONTROL or OLD:
        assert all(v == "accepted" for v in res.values()), res
        print("CONTROL (" + ("code before the change: layer.setup" if OLD else "fan-out pass removed") +
              "): every circuit accepted")
        return
    assert res["many"].startswith("refused") and "fan-out" in res["many"], res
    assert res["spread"] == "accepted" and ex[TAG] == (2, True), (res, ex)
    assert res["unknown"].startswith("refused") and "unknown" in res["unknown"], res
    assert res["tagless"].startswith("refused") and "not a known column" in res["tagless"], res
    assert res["mixedtag"].startswith("refused") and "read up to 8 times" in res["mixedtag"], res
    assert res["table"].startswith("refused") and f"tag {TTAG} has 8" in res["table"], res
    assert res["table4"] == "accepted", res
    # read rows whose numerator a constraint forces to zero do not count (4 live of 8 rows; all 8 live: refused)
    assert res["forced"] == "accepted" and res["forced8"].startswith("refused"), res
    # honest: the Poseidon2 layer-1 chips with the algebra chip, real limit
    from zk.recur import trxchip as X
    X.HOST[0] = True
    from tests.test_p2layer1 import build
    doms = build()[0]
    from tests.test_p2layer1 import stmt_decl
    writers.check(doms, stmt=stmt_decl(doms), log=print)
    b = writers.FANOUT[0]
    assert b and all(x < P for x, _ in b.values())
    print(f"honest layer-1 chips: accepted, fan-out bounds {b}")
    print(f"random read lookups: per-tag bounds and exact counts equal the direct counts on {random_counts()} instances")


def random_counts(n=150, seed=0):
    """The fan-out counts against a direct count (review 2026-11-29 round 2, item 6): random read lookups of tag TAG
    with the numerator kinds of the Qwen chips (none; a known 0/1 column; a Boolean committed column gated by a known
    selector through (1 - sel) b = 0, as p2perm's bit; a Boolean committed column alone), known or committed
    identifiers, over several domains.  Expected: the per-tag bound = live rows (gated rows live where sel = 1), the
    exact count = the most live rows naming one known identifier + the live rows with a committed identifier."""
    from zk import domain as dm
    from zk.recur import writers
    from zk.recur.writers import Support
    T2 = (212, 213)                     # arity-2 memory tags, read through a tag column that varies per row
    for it in range(n):
        rng = np.random.default_rng([seed, it])
        doms, live_ids, unk = [_writer(list(range(1, 9)), [1] * 8)], [], 0
        ids2, unk2, stmt = {t: [] for t in T2}, {t: 0 for t in T2}, {}
        for di in range(int(rng.integers(1, 4))):
            nn = int(rng.integers(2, 6))
            N = 1 << nn
            sname = "algsel" if rng.random() < 0.3 else f"r{di}"     # algsel: its public columns are statement data
            d = dm.Domain(sname if sname not in [x.name for x in doms] else f"r{di}", nn, 1)
            for l in range(int(rng.integers(1, 4))):
                if rng.random() < 0.3:          # arity 2, with a tag column that varies per row (212 or 213)
                    i0, i1 = rng.integers(1, 5, N), rng.integers(0, 3, N)
                    tg = rng.choice(T2, N)
                    a = rng.integers(0, 2, N)
                    d.lookup(d.col(f"tg{l}", tg, role="public"), d.col(f"i0{l}", i0, role="public"),
                             d.col(f"i1{l}", i1, role="public"), d.col(f"y{l}", np.zeros(N, dtype=np.int64)),
                             num=d.col(f"a2{l}", a, role="public"), dynamic=True)
                    if d.name == "algsel":      # declared: i0 filled by the statement on some rows (unknown there)
                        fr = np.flatnonzero(rng.random(N) < 0.4)
                        stmt[("algsel", f"i0{l}")] = Support(fr)
                        for nm in (f"tg{l}", f"i1{l}", f"a2{l}"):
                            stmt[("algsel", nm)] = Support()
                        unkr = np.zeros(N, dtype=bool)
                        unkr[fr] = True
                    else:
                        unkr = np.zeros(N, dtype=bool)
                    for t in T2:
                        m = (a != 0) & (tg == t)
                        unk2[t] += int((m & unkr).sum())
                        ids2[t].append((i0 * 3 + i1)[m & ~unkr])
                    continue
                ids = rng.integers(1, 9, N)
                committed = rng.random() < 0.2 or d.name == "algsel"     # undeclared statement column: unknown
                rid = d.col(f"rid{l}", ids) if committed else d.col(f"rid{l}", ids, role="public")
                kind = int(rng.integers(0, 4))
                if kind == 0:
                    num, live = None, np.ones(N, dtype=bool)
                elif kind == 1:
                    a = rng.integers(0, 2, N)
                    num, live = d.col(f"act{l}", a, role="public"), a != 0
                    if d.name == "algsel":
                        stmt[("algsel", f"act{l}")] = Support()
                else:
                    sel = rng.integers(0, 2, N)
                    b = d.col(f"b{l}", sel.copy())
                    d.zero(b * (1 - b))
                    if kind == 2:
                        d.zero((1 - d.col(f"sel{l}", sel, role="public")) * b)
                        if d.name == "algsel":
                            stmt[("algsel", f"sel{l}")] = Support()
                        live = sel != 0
                    else:
                        live = np.ones(N, dtype=bool)
                    num = b
                d.lookup(TAG, rid, d.col(f"x{l}", np.zeros(N, dtype=np.int64)), num=num, dynamic=True)
                if committed:
                    unk += int(live.sum())
                else:
                    live_ids.append(ids[live])
            doms.append(d)
        known = np.concatenate(live_ids) if live_ids else np.zeros(0, np.int64)
        tot = len(known) + unk
        mx = int(np.bincount(known).max()) if len(known) else 0
        for exact in (False, True):
            writers.EXACT[0] = exact
            try:
                writers.check(doms, stmt=stmt, arity={TAG: 1, T2[0]: 2, T2[1]: 2})
            finally:
                writers.EXACT[0] = False
            got = writers.FANOUT[0].get(TAG, (0, exact))
            want = (mx + unk, True) if exact else (tot, False)
            assert got == want or (not tot and TAG not in writers.FANOUT[0]), (it, exact, got, want)
            for t in T2:
                k2 = np.concatenate(ids2[t]) if ids2[t] else np.zeros(0, np.int64)
                mx2 = int(np.bincount(k2).max()) if len(k2) else 0
                want2 = (mx2 + unk2[t], True) if exact else (len(k2) + unk2[t], False)
                got2 = writers.FANOUT[0].get(t)
                assert got2 == want2 or (got2 is None and not len(k2) and not unk2[t]), (it, exact, t, got2, want2)
    return n


def test_fanout():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "tests.test_fanout"], check=True,
                   env=dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES=""))


if __name__ == "__main__":
    run()
