"""The statement columns sv0 .. sv3 of the algsrc domain as l1prep.assemble builds them on the host: scattered
directly into narrow columns (algchip.statement_columns) they equal, value for value and in dtype, the columns of
the int64 path (statement_values, then trxchip._dev).  (1) a synthetic plan with statement bits and public
elements of every narrow width; (2) a recorded protocol (tests/test_p2layer1.py) that reads statement bits and
publishes values, assembled from a captured skeleton for two statements, every column compared, and outer.fill's
statement spec (outer._spec) equal to its computation on the int64-path columns.  CPU only."""
import os
import subprocess
import sys
import numpy as np


class _Ops:
    def __init__(self, strkeys):
        self.strkeys = strkeys


class _G:
    def __init__(self, strkeys):
        self.ops = _Ops(strkeys)


class _Plan:
    def __init__(self, L, strkeys):
        self.src_lim, self.g = L, _G(strkeys)


def _old(plan, st, n):
    from zk.recur_glm import algchip as AC, trxchip as T
    v = AC.statement_values(plan, st)
    sv = np.zeros((4, 1 << n), dtype=np.int64)
    sv[:, :len(v)] = np.asarray(v).T
    return [T._dev(sv[j]) for j in range(4)]


def _eq_cols(a, b, what):
    for j, (x, y) in enumerate(zip(a, b)):
        assert x.dtype == y.dtype, (what, j, x.dtype, y.dtype)
        assert x.shape == y.shape and np.array_equal(x, y), (what, j)


def _synthetic():
    from zk.field import P
    from zk.recur_glm import algchip as AC, trxchip as T
    from zk.recur_glm.alg import _SRC
    rng = np.random.default_rng(1)
    T.HOST[0], T.STORE[0] = True, None
    try:
        for rows, n, pmax in ((37, 6, 200), (37, 6, 60000), (300, 9, 1 << 20), (300, 9, P - 1), (300, 10, 1 << 40),
                             (5, 3, 0)):
            # tags: k, m (not statement), s (bits of x), p (elements of pub, of y)
            L = np.zeros((rows, 4, 3), dtype=np.int64)
            tag = rng.choice([_SRC["k"], _SRC["m"], _SRC["s"], _SRC["p"]], size=(rows, 4))
            L[:, :, 0] = tag
            nx, npub, ny = 7, 23, 11
            key = np.where(tag == _SRC["s"], 0, np.where(rng.random((rows, 4)) < 0.5, 1, 2))
            L[:, :, 1] = np.where((tag == _SRC["s"]) | (tag == _SRC["p"]), key, rng.integers(0, 9, (rows, 4)))
            L[:, :, 2] = np.where(tag == _SRC["s"], rng.integers(0, 32 * nx, (rows, 4)),
                                  np.where(key == 1, rng.integers(0, npub, (rows, 4)), rng.integers(0, ny, (rows, 4))))
            plan = _Plan(L, ["x", "pub", "y"])
            for rep in range(3):        # several statements of the shape (the positions cached on the plan)
                st = dict(x=[int(v) for v in rng.integers(0, 1 << 31, nx)],
                          pub=[int(v) for v in rng.integers(-pmax if pmax >= P - 1 else 0, pmax + 1, npub)],
                          y=[int(v) for v in rng.integers(0, max(pmax, 1) + 1, ny)])
                _eq_cols(_old(plan, st, n), AC.statement_columns(plan, st, n), (rows, n, pmax, rep))
                print(f"synthetic rows {rows}, 2^{n}, |pub| <= {pmax}: dtypes "
                      f"{[str(c.dtype) for c in AC.statement_columns(plan, st, n)]} equal")
    finally:
        T.HOST[0] = False


def _old_spec(doms, ap):
    """outer.fill's statement spec before outer._spec (statement_cols, then the algsrc check and map)."""
    from zk.recur_glm import layer, algchip as AC
    spec = layer.statement_cols(doms)
    pm = AC.pub_map(ap)
    for key in [k for k in spec if k[0] == "algsrc"]:
        rows, k = pm.get(key, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        data = np.array(spec[key])
        data[rows] = 0
        assert not data.any(), f"statement column {key} holds more than the public input"
        spec[key] = (rows, k)
    return spec


def _spec_same(d_old, d_new, ap, nm):
    """outer._spec (on the scattered columns, twice: the kept pub_map) = the spec on the int64-path columns:
    the same keys in the same order (zkl.structure hashes it) and values, or both reject."""
    from zk.recur_glm import outer
    out = []
    for f, doms in ((_old_spec, d_old), (outer._spec, d_new), (outer._spec, d_new)):
        try:
            out.append(f(doms, ap))
        except AssertionError as e:
            out.append(("rejected", str(e)))
    a = out[0]
    for b in out[1:]:
        assert type(a) is type(b), (nm, a if isinstance(a, tuple) else "spec", b if isinstance(b, tuple) else "spec")
        if isinstance(a, tuple):
            assert a == b
            continue
        assert list(a) == list(b), nm
        for k in a:
            x, y = a[k], b[k]
            if isinstance(x, tuple):
                assert all(np.array_equal(u, v) and u.dtype == v.dtype for u, v in zip(x, y)), (nm, k)
            else:
                assert x.dtype == y.dtype and np.array_equal(x, y), (nm, k)
    print(f"  statement spec ({nm}): {'rejected by both' if isinstance(a, tuple) else f'{len(a)} keys equal, in order'}")


def _recorded(bits_src=True):
    """bits_src: the published values are statement bits ("s" and "p" limbs: the spec check rejects, as for a
    layer 1); else constants (only "p" limbs, as the outer layers: the spec is the public-input map)."""
    import tempfile
    import zk.transcript as TT
    from zk.recur_glm import trx, p2chip as PC, algchip as AC, l1prep, alg, trxchip as T
    from tests.glm.test_p2layer1 import _protocol, D
    tr = TT.Transcript(b"l1-p2", D)
    _protocol(tr, np.random.default_rng(3))
    nx, nb = 3, 9

    def run():
        _protocol(TT.Transcript(b"l1-p2", D, msgs=tr.msgs))
        g = alg.tracing()
        if bits_src:
            bits = [g._new(((st0["x"][i] >> j) & 1, 0, 0, 0), "src", D, [("s", "x", 32 * i + j)] + [("k", 0, 0)] * 3)
                    for i in range(nx) for j in range(nb)]
        else:
            from zk.fe import fe
            bits = [fe(D).c(np.array([(st0["x"][i] >> j) & 1, 0, 0, 0], dtype=np.int64))
                    for i in range(nx) for j in range(nb)]
        alg.publish(bits)               # each bit asserted equal to a public element ("p", pub, 4 i + j)

    def stmt(seed, big=False):
        r = np.random.default_rng(seed)
        x = [int(v) for v in r.integers(0, 1 << 31, nx)]
        pub = [((x[i // nb] >> (i % nb)) & 1) if j == 0 else 0 for i in range(nx * nb) for j in range(4)]
        if big:                         # out-of-range public elements: wider columns (assertions then fail)
            pub = [int(v) for v in r.integers(-(1 << 40), 1 << 40, len(pub))]
        return dict(x=x, pub=pub)
    st0 = stmt(10)
    rt = trx.record(run, statement=st0)
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=False)   # synthetic: test_p2chip.protocol sends two field messages nothing reads
    tags = np.unique(ap.src_lim[:, :, 0])
    assert ({4, 5} if bits_src else {5}) <= set(tags.tolist()), tags
    strict_b = bits_src                 # (constants: B's public elements differ from the recorded ones)

    def wit(st, strict=True):
        W = PC.witness(plan, rt.msgs)
        V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"], st)
        assert not bad or not strict, bad
        return W, AC.witness(ap, V, W["draws"], statement=st)
    store = tempfile.mkdtemp(prefix="svscat_")
    T.HOST[0], T.STORE[0] = True, None
    try:
        W, WA = wit(st0)
        l1prep.capture(plan, ap, W, WA, None, st0, store, log=lambda *a: None)
        for nm, st, strict in (("A", st0, True), ("B", stmt(11), strict_b), ("C (wide)", stmt(12, True), False)):
            W, WA = wit(st, strict)
            res = []
            for flag in ("0", "1"):
                os.environ["ZK_SV_SCATTER"] = flag
                res.append(l1prep.assemble(plan, ap, W, WA, None, st, store))
            nsv = 0
            for da, db in zip(*res):
                assert da.name == db.name and [c.name for c in da.cols] == [c.name for c in db.cols]
                for ca, cb in zip(da.cols, db.cols):
                    if ca.data is None:
                        assert cb.data is None
                        continue
                    x, y = np.asarray(ca.data), np.asarray(cb.data)
                    assert x.dtype == y.dtype and np.array_equal(x, y), (nm, da.name, ca.name, x.dtype, y.dtype)
                    nsv += da.name == "algsrc" and ca.name.startswith("sv")
            _spec_same(res[0], res[1], ap, nm)
            sv = [c.data for d in res[1] if d.name == "algsrc" for c in d.cols if c.name.startswith("sv")]
            assert nsv == 4 and any(np.asarray(c).any() for c in sv)
            print(f"recorded protocol, statement {nm}: assembled columns identical (sv dtypes "
                  f"{[str(np.asarray(c).dtype) for c in sv]})")
    finally:
        T.HOST[0] = False
        os.environ.pop("ZK_SV_SCATTER", None)


def test_sv_scatter():
    env = dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _synthetic()
        _recorded(True)
        _recorded(False)
    else:
        test_sv_scatter()
        print("statement columns: scattered = narrowed")
