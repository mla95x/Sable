"""Fan-out of the LogUp memories (the per-tuple LogUp lemma needs every identifier's read count below p;
docs/zk/setup-checks.md).  writers.check bounds, per tag and over every domain of one
identity, how often one identifier can be read: the reader rows whose numerator may be nonzero when that is below p,
else the exact largest count over reads with known identifiers plus every read with an unknown identifier.

Why it is needed (the forgery): k reads of a tuple t contribute k / (alpha - t) to the LogUp sum, which is 0 when
k = p, so p reads of a tuple nobody writes (a read returning a value no writer wrote) balance.  Checked below in the
field; a circuit with p reader rows is too large to build, so the check's paths are exercised with the limit lowered
to L = 6 (writers.FAN_LIMIT), the same comparisons:
  many     8 reads of one identifier (known): refused (8 >= L)
  spread   8 reader rows over 4 identifiers (2 each): the per-tag row count 8 >= L, the exact count 2: accepted
  unknown  the spread reads plus 4 reads of a committed identifier: 2 + 4 = 6 >= L: refused
  tagless  8 reads of identifier 1 whose tag is a committed column (counted not only against tags
           some known-tag read has): refused
  mixedtag 8 reads of identifier 1 whose tag is known (210) on the live rows and a witness column elsewhere
           (those rows must reach a key or the unknown count on the exact path): refused
  forced   8 rows reading identifier 1 with a Boolean numerator that a constraint forces to zero on 4 of them:
           4 < L: accepted (with all 8 live: refused)
  table    8 lookups of the 8-bit range tag (a table tag) for the value 300, which no table row holds, against the
           real range table (p2chip.table_domain; the per-tuple LogUp lemma, part (b): fewer
           than p numerator-1 lookups per table tag): refused (8 >= L)
  tablelow 5 such lookups (5 < L): accepted by the writer check (the LogUp sum then refuses the value)
  honest   the layer chips of tests/test_p2layer1 with the real limit p: accepted, the bounds logged
Control (FANOUT_CONTROL=1, the check without its fan-out pass): 'many', 'unknown' and 'table'
accepted.
Host only:  CUDA_VISIBLE_DEVICES= ZK_HASH=poseidon2 python -m tests.glm.test_fanout"""
import os
import numpy as np

TAG = 210
L = 6
CONTROL = os.environ.get("FANOUT_CONTROL") == "1"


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


def _range_reader(n_reads, value=300, name="rr"):
    """n_reads lookups (numerator 1, a public activity column) of (RANGE8, value) under a table tag."""
    from zk import domain as dm
    from zk.recur_glm.p2chip import RANGE8
    n = max(2, (n_reads - 1).bit_length())
    d = dm.Domain(name, n, 1)
    act = (np.arange(1 << n) < n_reads).astype(np.int64)
    d.lookup(RANGE8, d.col("x", np.full(1 << n, value, dtype=np.int64), role="public"),
             num=d.col("act", act, role="public"))
    return d


def _range_table():
    from zk.recur_glm import trxchip as X
    from zk.recur_glm.p2chip import table_domain
    X.HOST[0] = True                            # host arrays (no card needed)
    return table_domain(np.zeros(512, dtype=np.int64))


def _check(doms):
    from zk.recur_glm import writers
    if CONTROL:
        o = writers._fanout
        writers._fanout = lambda *a, **k: {}
    try:
        writers.check(doms, arity={TAG: 1}, log=print)
        return "accepted"
    except writers.WriterError as e:
        return f"refused: {e}"
    finally:
        if CONTROL:
            writers._fanout = o


def run():
    from zk.field import P
    from zk.recur_glm import writers
    # the forgery in the field: p copies of 1 / (alpha - t) sum to zero
    alpha, t = 123456789, 999
    inv = pow((alpha - t) % P, P - 2, P)
    assert (P * inv) % P == 0 and ((P - 1) * inv) % P != 0
    print("p reads of an unwritten tuple contribute p / (alpha - t) = 0 to the LogUp sum: they balance")
    writers.FAN_LIMIT[0] = L
    try:
        res = {
            "many": _check([_writer([1, 2], [8, 0]), _reader([1] * 8)]),
            "spread": _check([_writer([1, 2, 3, 4], [2, 2, 2, 2]), _reader([1, 1, 2, 2, 3, 3, 4, 4])]),
            "_ex_spread": None if CONTROL else dict(writers.FANOUT[0]),
            "unknown": _check([_writer([1, 2, 3, 4], [3, 2, 3, 2]), _reader([1, 1, 2, 2, 3, 3, 4, 4]),
                               _reader([1, 3, 1, 3], committed=True, name="rc")]),
            "tagless": _check([_writer([1, 2], [8, 0]), _reader_tagless(8)]),
            "mixedtag": _check([_writer([1, 2, 3, 4], [8, 0, 0, 0]), _reader_mixedtag(8),
                                _reader([2, 3, 4, 2, 3, 4], name="r2")]),
            "forced": _check([_writer([1, 2], [4, 0]), _reader_forced(8, 4)]),
            "forced8": _check([_writer([1, 2], [8, 0]), _reader_forced(8, 8)]),
            "table": _check([_range_table(), _range_reader(8)]),
            "tablelow": _check([_range_table(), _range_reader(5)]),
        }
        ex = res.pop("_ex_spread")
        ex_low = writers.FANOUT[0] if not CONTROL else None
    finally:
        writers.FAN_LIMIT[0] = P
    for k, v in res.items():
        print(f"{k}: {v[:150]}")
    if CONTROL:
        assert all(v == "accepted" for v in res.values()), res
        print("CONTROL: every circuit accepted (no fan-out check)")
        return
    assert res["many"].startswith("refused") and "fan-out" in res["many"], res
    assert res["spread"] == "accepted" and ex[TAG] == (2, True), (res, ex)
    assert res["unknown"].startswith("refused") and "unknown" in res["unknown"], res
    assert res["tagless"].startswith("refused") and "not a known column" in res["tagless"], res
    assert res["mixedtag"].startswith("refused") and "read up to 8 times" in res["mixedtag"], res
    assert res["forced"] == "accepted" and res["forced8"].startswith("refused"), res
    assert res["table"].startswith("refused") and "not a memory" in res["table"], res
    assert res["tablelow"] == "accepted" and ex_low[8] == (5, False), (res, ex_low)
    # honest: the Poseidon2 layer-1 chips with the algebra chip, real limit
    from zk.recur_glm import trxchip as X
    X.HOST[0] = True
    from tests.glm.test_p2layer1 import build
    doms = build()[0]
    from tests.glm.test_p2layer1 import stmt_decl
    writers.check(doms, stmt=stmt_decl(doms), log=print)
    b = writers.FANOUT[0]
    assert b and all(x < P for x, _ in b.values())
    print(f"honest layer-1 chips: accepted, fan-out bounds {b}")


def test_fanout():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "tests.glm.test_fanout"], check=True,
                   env=dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES=""))


if __name__ == "__main__":
    run()
