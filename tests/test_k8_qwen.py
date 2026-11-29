"""(H5) checked at setup on the Qwen recursion (docs/spec-2026-11-29-k8-qwen.md; port of origin/glm53-zk's
tests/test_k8_writers.py): the per-tuple LogUp lemma needs each (tag, id) of a memory written by at most one row whose
numerator is not forced to zero.  zk/recur/writers.check runs at the start of layer.setup and zkl.setup and refuses a
circuit that breaks this.  On the host (no GPU):

  forgeries   small memories whose forged witness satisfies every constraint and balances every tuple
              (trxchip.host_check: the identity the verifier checks holds) while a read returns a value its
              identifier's writer did not write:
                dup      a second live writer of an identifier in the same domain (committed multiplicity): refused
                dup2dom  two live writers of one identifier in two different domains: refused
                dyn      the second writer declared dynamic=True (a numerator outside {0, 1}): refused
                valpos   two writers of one identifier that differ in a fixed value column: refused
                table/range  a fixed row (RANGE8, 300) written under the 8-bit range tag by another domain, so a
                         byte read of 300 balances: refused (writers.TABLE_RANGE)
                pad      padding rows that carry identifier 0 with a committed, unconstrained multiplicity: refused;
                         the same rows with the multiplicity constrained to zero, or gated by a selector, pass, and
                         the forged witness then fails host_check
              and on the Poseidon2 layer-1 chips: the cap-word domain without its padding constraint (the circuit
              before the 2026-11-23 fix C1), the constant domain written twice, and a padding row of the constant
              domain with a fixed multiplicity 1 (a padding row writing with a nonzero multiplicity): refused.
              The refusals are checked through layer.setup and zkl.setup (the check runs before any GPU step).
  honest      the Poseidon2 layer-1 chips (p2chip with the algebra chip, tests/test_p2layer1's protocol; p2chip
              alone with its padding rows, tests/test_p2chip's; p2chip + algchip with statement block sums, the
              algsel domain, with stmtmap's declaration) and the final-layer statistics circuit: accepted
  declaration StatementMap.support() against columns() over random statements; a wrong declaration is caught;
              without a declaration the honest algsel circuit is refused (fail closed)
  round 3     GLM's round-3 forgeries: a table tag read dynamically (L1), an undeclared tag (L3), statement columns
              in a writer's tag, forcing coefficient, numerator, read/write decision (L2a-d): refused
  kept keys   scripts/outer_cached._setup refuses a kept key without the check's digest
  F1          the BLAKE3 transcript chip (trxchip, not used by the Poseidon2 pipeline) writes (CHAL, draw, r, value)
              with r a committed running count: an identifier that is not a known column, refused as such

K8_CONTROL=1 (run on the code before the change, 6518d47, which has no zk/recur/writers.py): every forged circuit must be
accepted, layer.setup and zkl.setup going on to commit the fixed columns (they stop there without a GPU), and the kept
key without a digest is used without a setup."""
import os
import subprocess
import sys
import numpy as np

CONTROL = os.environ.get("K8_CONTROL") == "1"
TAG, TAG2 = 200, 201          # identifier arity 1 each (registered in main_p2)
PCS = dict(queries=6, grind=2)


def _check(doms, stmt=None):
    """'refused: ...' or 'accepted' by the setup-time check (CONTROL: there is none); stmt: the statement columns'
    declaration."""
    if CONTROL:
        try:
            import zk.recur.writers  # noqa: F401
            raise AssertionError("K8_CONTROL=1 on code that has zk/recur/writers.py")
        except ImportError:
            return "accepted (no writer check)"
    from zk.recur import writers
    try:
        writers.check(doms, **({} if stmt is None else {"stmt": stmt}))
        return "accepted"
    except writers.WriterError as e:
        return f"refused: {e}"


def _setup(fn, doms):
    """layer.setup / zkl.setup: 'refused: ...', or 'accepted' when it gets to the commitment (CUDA)."""
    try:
        fn(doms)
        return "accepted"
    except ValueError as e:
        if "writers" in str(e):
            return f"refused: {e}"
        if "(GP4)" in str(e):           # synthetic memories of 2^5 rows: past the writer check, refused by the
            return "accepted (passed the writer check; opening layout L_f < 2 refused: synthetic size)"
        raise                           # opening layout (gpcs.check_layout, docs/spec-2026-11-30-setup-asserts.md)
    except (RuntimeError, AssertionError, AttributeError) as e:
        if "CUDA" in str(e) or "cuda" in str(e) or "GPU" in str(e):
            return "accepted (reached the fixed-column commitment; no GPU here)"
        raise


def _setups(doms):
    from zk.recur import layer, zkl
    return (_setup(lambda d: layer.setup(d, **PCS), doms), _setup(lambda d: zkl.setup(d, spec={}, **PCS), doms))


def _memory(ids, live, v, m, gate, name="wmem"):
    """Writer domain: (TAG, id, v) with numerator -m (m committed), 8 rows; gate: 'none' (padding rows' m free),
    'zero' (constraint (1 - live) m = 0), 'sel' (numerator -live m).  Reader domain: (TAG, id, x), numerator act."""
    from zk import domain as dm
    d = dm.Domain(name, 3, 1)
    cid = d.col("id", np.asarray(ids, dtype=np.int64), role="public")
    lv = d.col("live", np.asarray(live, dtype=np.int64), role="public")
    cv = d.col("v", np.asarray(v, dtype=np.int64))
    cm = d.col("m", np.asarray(m, dtype=np.int64))
    if gate == "zero":
        d.zero((1 - lv) * cm)
    d.lookup(TAG, cid, cv, num=-(lv * cm) if gate == "sel" else -cm)
    return d


def _reader(reads):
    from zk import domain as dm
    r = dm.Domain("rmem", 2, 1)
    a = np.zeros((4, 2), dtype=np.int64)
    act = np.zeros(4, dtype=np.int64)
    a[:len(reads)], act[:len(reads)] = reads, 1
    rid = r.col("rid", a[:, 0], role="public")
    x = r.col("x", a[:, 1])
    r.lookup(TAG, rid, x, num=r.col("act", act, role="public"), dynamic=True)
    return r


def _balanced(doms):
    from zk.recur import trxchip as X
    fails, unb = X.host_check(doms)
    return not fails and not unb


def forgeries():
    vals = [11, 12, 13, 14]
    FAKE = 999
    out = {}
    # dup: rows 1 and 4 both write identifier 1 (row 4 a second writer); the prover moves id 1's multiplicity to
    # row 4 and the reader of id 1 gets FAKE
    ids = [0, 1, 2, 3, 1, 0, 0, 0]
    live = [1, 1, 1, 1, 1, 0, 0, 0]
    v = vals + [FAKE, 0, 0, 0]
    m = [0, 0, 1, 0, 1, 0, 0, 0]
    doms = [_memory(ids, live, v, m, "zero"), _reader([(1, FAKE), (2, 13)])]
    out["dup"] = (_balanced(doms), _check(doms), _setups(doms))
    # dup2dom: identifier 1 written live in two domains (the honest writer in wmem, a second one in wmem2 whose
    # multiplicity the prover chooses); the reader of id 1 gets FAKE from wmem2
    ids = [0, 1, 2, 3, 0, 0, 0, 0]
    live = [1, 1, 1, 1, 0, 0, 0, 0]
    w1 = _memory(ids, live, vals + [0] * 4, [0, 0, 1, 0, 0, 0, 0, 0], "zero")
    w2 = _memory([1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0], [FAKE] + [0] * 7, [1, 0, 0, 0, 0, 0, 0, 0], "zero",
                 name="wmem2")
    doms = [w1, w2, _reader([(1, FAKE), (2, 13)])]
    out["dup2dom"] = (_balanced(doms), _check(doms), _setups(doms))
    # pad: padding rows 4..7 carry identifier 0 (as the cap words did before C1); row 5 writes (0, FAKE)
    ids = [0, 1, 2, 3, 0, 0, 0, 0]
    live = [1, 1, 1, 1, 0, 0, 0, 0]
    v = vals + [0, FAKE, 0, 0]
    m = [0, 0, 1, 0, 0, 1, 0, 0]
    for gate in ("none", "zero", "sel"):
        doms = [_memory(ids, live, v, m, gate), _reader([(0, FAKE), (2, 13)])]
        out[f"pad/{gate}"] = (_balanced(doms), _check(doms), _setups(doms) if gate == "none" else None)
    # dyn: a second writer of id 1 declared as a dynamic lookup (numerator -m2, committed): the dynamic flag only
    # keeps a lookup out of the main proof's global table, it does not make it a read (review of this change, #1)
    from zk import domain as dm
    w = _memory([0, 1, 2, 3, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0], vals + [0] * 4, [0, 0, 1, 0, 0, 0, 0, 0], "zero")
    x = dm.Domain("dynw", 2, 1)
    xl = x.col("live", np.array([1, 0, 0, 0]), role="public")
    xm = x.col("m2", np.array([1, 0, 0, 0]))
    x.zero((1 - xl) * xm)
    x.lookup(TAG, x.col("id", np.array([1, 0, 0, 0]), role="public"), x.col("w", np.array([FAKE, 0, 0, 0])),
             num=-xm, dynamic=True)
    doms = [w, x, _reader([(1, FAKE), (2, 13)])]
    out["dyn"] = (_balanced(doms), _check(doms), None)
    # valpos: (TAG2, id | k, v) with k a fixed column: two writers of id 1 with k = 5 and k = 6 (the identifier is id
    # alone, ID_ARITY; inferring it from the known columns took k for part of it: review #2)
    y = dm.Domain("wkv", 2, 1)
    yl = y.col("live", np.array([1, 1, 0, 0]), role="public")
    ym = y.col("m", np.array([0, 1, 0, 0]))
    y.zero((1 - yl) * ym)
    y.lookup(TAG2, y.col("id", np.array([1, 1, 0, 0]), role="public"), y.col("k", np.array([5, 6, 0, 0]), role="public"),
             y.col("v", np.array([12, FAKE, 0, 0])), num=-ym)
    z = dm.Domain("rkv", 2, 1)
    z.lookup(TAG2, z.col("rid", np.array([1, 0, 0, 0]), role="public"), z.col("rk", np.array([6, 0, 0, 0])),
             z.col("x", np.array([FAKE, 0, 0, 0])), num=z.col("act", np.array([1, 0, 0, 0]), role="public"),
             dynamic=True)
    doms = [y, z]
    out["valpos"] = (_balanced(doms), _check(doms), None)
    # table/range: a fixed row (RANGE8, 300) written under the 8-bit range tag with multiplicity -1 by a second
    # domain: a byte decomposition reading 300 balances (review 2026-11-29 round 1, item 4)
    from zk.recur import p2chip as PC, trxchip as X
    X.HOST[0] = True                       # numpy columns (trxchip._dev)
    tab = PC.table_domain(np.zeros(512, dtype=np.int64))
    x = dm.Domain("t300", 2, 1)
    x.lookup(PC.RANGE8, x.col("v", np.array([300, 0, 0, 0]), role="public"),
             num=-x.col("m", np.array([1, 0, 0, 0])))
    rd = dm.Domain("r300", 2, 1)
    rd.lookup(PC.RANGE8, rd.col("b", np.array([300, 300, 300, 300])), num=rd.col("act", np.array([1, 0, 0, 0]),
                                                                                    role="public"))
    x.cols[1].data = np.array([1, 0, 0, 0])
    doms = [tab, x, rd]
    out["table/range"] = (_balanced(doms), _check(doms), _setups(doms))
    return out


def _p2_parts():
    from tests.test_p2layer1 import build
    from tests.test_p2chip import protocol
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur import trx, p2chip as PC, trxchip as X, algchip as AC, stmtmap as SM
    from tests.test_p2layer1 import _protocol
    X.HOST[0] = True                       # numpy columns (trxchip._dev)
    tr = Transcript(b"l1-p2", 4)
    _protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: _protocol(T.Transcript(b"l1-p2", 4, msgs=tr.msgs)))
    rt.vocab = 16
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=False)   # synthetic: test_p2chip.protocol sends two field messages nothing reads
    W = PC.witness(plan, rt.msgs)
    V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
    assert not bad
    doms = PC.domains(plan, W) + AC.domains(ap, AC.witness(ap, V, W["draws"]))
    sup = None
    if _l2():                              # a protocol without statement arrays: the label's elements only
        from zk.recur.writers import Support
        from zk.recur import p2rec as R
        assert not rt.statement
        sup = {("p2pub", "v"): Support(np.arange(len(plan.of_kind(R.PUB)))), ("p2pub", "cid"): Support(),
               ("p2pub", "mult"): Support(), **{("algsrc", f"sv{j}"): Support() for j in range(4)}}
    tr = Transcript(b"p2-test", 4)
    protocol(tr, np.random.default_rng(5))
    rt = trx.record(lambda: protocol(T.Transcript(b"p2-test", 4, msgs=tr.msgs)))
    plan2 = PC.Plan(rt, coverage_check=False)   # hash-only synthetic protocol (test_p2chip.protocol)
    W2 = PC.witness(plan2, rt.msgs)
    return doms, plan, plan2, W2, sup


def _l2():
    """The code treats statement columns as unknown (round 3, L2)."""
    try:
        from zk.recur import writers
    except ImportError:
        return False
    return hasattr(writers, "status_of")


def _fingerprint(doms):
    """sha256 of the domains' structure and column data: what setup commits and prove reads."""
    import hashlib
    h = hashlib.sha256()
    for d in doms:
        h.update(repr((d.name, d.n, d.K, d.merge, d.constraints, d.lookups, d.dyn)).encode())
        for c in d.cols:
            h.update(repr((c.name, c.kind, c.c, c.shared, c.role)).encode())
            h.update(np.ascontiguousarray(np.asarray(c.data, dtype=np.int64)).tobytes())
    return h.hexdigest()


def _algsel_doms():
    """Layer-1 chips of a protocol with statement block sums (the one-hot of the targets, tests/test_rec_eq.py): the
    algsel domain, whose statement columns stmtmap fills (mult = reads + block ends on its rows, rb in {0, 1})."""
    from zk.fe import fe
    from zk import transcript as T, mlepub
    from zk.llm import mle_pub
    from zk.field import fred
    from zk.recur import trx, p2chip as PC, algchip as AC
    ys, cb, Kv = [1, 9], 2, 4

    def protocol(tr, honest=None):
        F = fe(4)
        tr.absorb(b"vocab")
        pt = np.stack([np.array(F.c(tr.challenge())) for _ in range(cb + 1)], axis=1)
        exp = mle_pub(None, lambda: mlepub.vocab_indicator(pt, ys, cb, Kv, "eq"), None)
        got = tr.send(None if honest is None else exp.T.copy()).T
        if not np.array_equal(fred(exp), fred(np.asarray(got))):
            raise ValueError("one-hot of targets")
    tr = T.Transcript(b"vocab", 4)
    protocol(tr, honest=True)
    rt = trx.record(lambda: protocol(T.Transcript(b"vocab", 4, msgs=tr.msgs)), statement={"y": ys})
    rt.vocab = Kv << cb
    ap = AC.APlan(rt.alg, rt)
    assert ap.sel, "no block sums"
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    W = PC.witness(plan, rt.msgs)
    V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
    assert not bad
    doms = PC.domains(plan, W) + AC.domains(ap, AC.witness(ap, V, W["draws"]), statement={"y": ys})
    assert _balanced(doms)
    sm = None
    if _l2():
        from zk.recur import stmtmap as SM
        sm = SM.StatementMap(ap, plan, len(plan.label), sel_n=[d.n for d in doms if d.name == "algsel"][0])
    return doms, sm, plan, {"y": ys}


def declaration_problems(sm, sup, doms, label, st, vocab, nrand=24, seed=0):
    """Compare a statement declaration with stmtmap.columns() over random statements (random label bytes of the same
    length, random tokens below vocab): every statement column declared, rows off the support equal to the setup's,
    values on a (0, 1) support in {0, 1}.  Returns the problems found."""
    from zk.recur import layer
    rng = np.random.default_rng(seed)
    sizes = {d.name.split("#")[0]: 1 << d.n for d in doms}
    base = layer.statement_cols(doms)
    out = [f"{k}: not declared" for k in base if k not in sup]
    ref = sm.columns(label, st, sizes)
    for k in base:
        if not np.array_equal(base[k], ref[k]):
            out.append(f"{k}: columns() differs from the domains")
    for _ in range(nrand):
        lab = bytes(rng.integers(0, 256, len(label)).tolist())
        s2 = {k: rng.integers(0, vocab, len(v)).tolist() for k, v in st.items()}
        cols = sm.columns(lab, s2, sizes)
        for k, a in cols.items():
            d = sup.get(k)
            if d is None:
                continue
            off = np.ones(len(a), dtype=bool)
            off[d.rows] = False
            if not np.array_equal(a[off], ref[k][off]):
                out.append(f"{k}: a row off its support depends on the statement")
            if d.values == (0, 1) and np.any(a[d.rows] > 1):
                out.append(f"{k}: a value outside (0, 1) on its support")
    return sorted(set(out))


def plan_rows(doms):
    """alglin's rows that the plan fills (the rest are padding): those with a nonzero coefficient or multiplicity."""
    lin = [d for d in doms if d.name == "alglin"][0]
    nz = sum((np.asarray(lin.cols[lin.col_index(c)].data, dtype=np.int64) != 0) for c in ("n", "alpha", "beta", "mult"))
    return np.arange(int(np.flatnonzero(nz).max()) + 1)


def run_p2():
    from zk.recur import p2chip as PC
    from tests.test_zkl_stats import _circuit
    doms, plan, plan2, W2, sup = _p2_parts()
    res = {}
    fp0 = _fingerprint(doms)
    res["honest p2chip + algchip (test_p2layer1)"] = _check(doms, sup)
    assert _fingerprint(doms) == fp0, "the check changed a domain"
    print(f"  domains before and after the check: identical (sha256 {fp0[:16]} of every column, constraint, lookup)")
    d2 = PC.domains(plan2, W2)
    words = [d for d in d2 if d.name == "p2words"][0]
    assert (1 << words.n) > len(plan2.of_kind(__import__("zk.recur.p2rec", fromlist=["W"]).W)), "no padding rows"
    sup2 = None
    if _l2():
        from zk.recur.writers import Support
        from zk.recur import p2rec as R
        sup2 = {("p2pub", "v"): Support(np.arange(len(plan2.of_kind(R.PUB)))), ("p2pub", "cid"): Support(),
                ("p2pub", "mult"): Support()}
    res["honest p2chip with cap-word padding rows (test_p2chip)"] = _check(d2, sup2)
    res["honest final-layer statistics circuit (test_zkl_stats)"] = _check(_circuit(1))
    da, sm, pa, st = _algsel_doms()
    supa = sm.support() if sm is not None else None
    res["honest p2chip + algchip with statement block sums (algsel)"] = _check(da, supa)
    if sm is not None:
        res["F2 fail-closed: the same without its statement declaration"] = _check(da)
        from zk.recur import layer
        res["F2 array: the same declared by its own statement columns (layer.statement_cols)"] = \
            _check(da, layer.statement_cols(da))
        pr = declaration_problems(sm, supa, da, pa.label, st, 16)
        print(f"  stmtmap.support() against columns() over 24 random statements: {pr or 'no problem'}")
        assert not pr, pr
        from zk.recur.writers import Support
        bad = dict(supa)
        bad[("algsel", "mult")] = Support()             # wrong: mult declared layout
        bad[("algsel", "nb")] = Support(supa[("algsel", "nb")].rows, (0, 1))      # wrong value set
        del bad[("algsrc", "sv0")]                        # omitted
        pr = declaration_problems(sm, bad, da, pa.label, st, 16)
        print(f"  a wrong declaration (mult as layout, nb as Boolean, sv0 omitted): {pr}")
        assert any("mult" in p for p in pr) and any("nb" in p for p in pr) and any("sv0" in p for p in pr), pr
    # the cap-word domain without (1 - live) cm = 0
    il, ic = words.col_index("live"), words.col_index("cm")
    words.constraints = [c for c in words.constraints if set(c.vars()) != {il, ic}]
    res["forged: cap words without the padding constraint (pre-C1)"] = _check(d2, sup2)
    # the constant domain twice
    res["forged: constant domain written twice"] = _check(doms + [PC.const_domain(plan, True, name="p2const2")], sup)
    # a padding row of the algebra chip's lin domain with a fixed multiplicity 1 (a recorder that left a read count
    # on a padding row): its identifier (node 0, half 0), which algsrc row 0 writes, gets a second live writer
    lin = [d for d in doms if d.name == "alglin"][0]
    n_, h_, mi = (np.asarray(lin.cols[lin.col_index(c)].data, dtype=np.int64) for c in ("n", "h", "mult"))
    pad = np.flatnonzero((n_ == 0) & (h_ == 0) & (mi == 0))
    assert len(pad) and pad[0] >= len(plan_rows(doms)), "no padding row in alglin"
    m = mi.copy()
    m[pad[0]] = 1
    saved = lin.cols[lin.col_index("mult")].data
    lin.cols[lin.col_index("mult")].data = m
    res["forged: alglin padding row with multiplicity 1"] = _check(doms, sup)
    lin.cols[lin.col_index("mult")].data = saved
    return res


def run_b3():
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur import trx, trxchip as X, algchip as AC
    from tests.test_algchip import protocol
    X.HOST[0] = True
    tr = Transcript(b"alg-test", 4)
    protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: protocol(T.Transcript(b"alg-test", 4, msgs=tr.msgs)))
    lay = trx.layout(rt)
    ap = AC.APlan(rt.alg, lay)
    tp = X.Plan(lay)
    WT = X.witness(tp, rt.msgs)
    draws = [v for _, _, v in lay.draws]
    V, bad = AC.node_values(ap, rt.msgs, draws)
    assert not bad
    doms = X.domains(tp, rt.msgs, None, WT, mval=ap.mval) + AC.domains(ap, AC.witness(ap, V, draws))
    assert _balanced(doms)
    sup = None
    if _l2():                    # trxpub: positions and multiplicities from the layout, the bytes from the statement
        from zk.recur.writers import Support
        tp_ = [d for d in doms if d.name == "trxpub"][0]
        sup = {("trxpub", "pos"): Support(), ("trxpub", "mul"): Support(), ("trxpub", "val"): Support(np.arange(1 << tp_.n)),
               **{("algsrc", f"sv{j}"): Support() for j in range(4)}}
    r = {"BLAKE3 transcript chip + algchip (test_algchip)": _check(doms, sup)}
    d = [x for x in doms if x.name == "trxdraw"][0]
    k = next(i for i, (t, _, num) in enumerate(d.lookups) if num is not None and t.const_term() == X.CHAL_TAG)
    del d.lookups[k], d.dyn[k]
    r["the same without trxdraw's CHAL writer"] = _check(doms, sup)
    return r


def _show(name, s):
    print(f"  {name}: {s if len(s) < 230 else s[:227] + '...'}")


def main_p2():
    acc = "accepted"
    if not CONTROL:
        from zk.recur import writers
        writers.ID_ARITY.update({TAG: 1, TAG2: 1})
    print("forgeries (synthetic memory):")
    for k, (bal, chk, st) in forgeries().items():
        print(f"  {k}: forged witness {'satisfies the constraints and balances' if bal else 'is caught (host_check)'}")
        _show("    setup-time check", chk)
        if st is not None:
            _show("    layer.setup", st[0])
            _show("    zkl.setup", st[1])
        if k in ("dup", "dup2dom", "pad/none", "dyn", "valpos", "table/range"):
            assert bal, k                           # the verifier's identity holds for the forgery
            st = st or ()
            if CONTROL:
                assert chk.startswith(acc) and all(s.startswith(acc) for s in st), (k, chk, st)
            else:
                assert chk.startswith("refused") and all(s.startswith("refused") for s in st), (k, chk, st)
                if k == "table/range":
                    assert "outside its range" in chk, chk
                else:
                    assert f"memory tag {TAG2 if k == 'valpos' else TAG}" in chk and "repeat" in chk, chk
        else:
            assert not bal and chk.startswith(acc), (k, bal, chk)
    print("Poseidon2 layer-1 chips:")
    for k, s in run_p2().items():
        _show(k, s)
        if k.startswith("F2") and not CONTROL:
            # without the declaration every statement column is unknown: the honest algsel domain is refused
            assert s.startswith("refused"), (k, s)
        elif CONTROL or not k.startswith("forged"):
            assert s.startswith(acc), (k, s)
        else:
            assert s.startswith("refused"), (k, s)
    if not CONTROL:
        print("K8: forged writer layouts refused at setup; honest Poseidon2 layer-1 circuits accepted")
    else:
        print("K8 control (code before the change): every forged writer layout accepted at setup")


def main_b3():
    print("BLAKE3 transcript chip (finding F1):")
    r = run_b3()
    for k, s in r.items():
        _show(k, s)
    a, b = r.values()
    if CONTROL:
        assert a.startswith("accepted"), a
    else:
        assert a.startswith("refused") and "memory tag 74" in a and "trxdraw lookup" in a, a
        assert b == "accepted", b


# ------------------------------------------------------------------ GLM review round 3 (2026-11-26) forgeries
# K8_CONTROL=1: the code before the change (6518d47), which must accept each of these
PREV = CONTROL


def _dom(name, n, cols, cons=(), lookups=()):
    """A small domain: cols {name: (values, role)}; cons, lookups: functions of the column Polys."""
    from zk import domain as dm
    d = dm.Domain(name, n, 1)
    V = {k: d.col(k, np.asarray(v, dtype=np.int64), role=r) for k, (v, r) in cols.items()}
    for c in cons:
        d.zero(c(V))
    for f in lookups:
        f(d, V)
    return d


def round3():
    """{case: (forged witness balances, check result)}."""
    if not PREV:
        from zk.recur import writers
    out = {}
    # L1: a declared table tag (300) read by a dynamic lookup without a numerator: it is used as a memory, and its two
    # fixed rows (1, 5) and (1, 6) give id 1 two values; the reader gets 6 where the circuit meant 5
    pub = "public"
    if not PREV:
        writers.TABLE_TAGS = writers.TABLE_TAGS | {300}
    w = _dom("tabw", 2, {"id": ([1, 1, 2, 2], pub), "v": ([5, 6, 7, 7], pub), "m": ([0, 1, 0, 0], "commit")},
             lookups=[lambda d, V: d.lookup(300, V["id"], V["v"], num=-V["m"])])
    r = _dom("tabr", 2, {"rid": ([1, 2, 2, 2], pub), "x": ([6, 7, 7, 7], "commit")},
             lookups=[lambda d, V: d.lookup(300, V["rid"], V["x"], dynamic=True)])
    # (the rows 1..3 of the reader read (2, 7): its multiplicity 3 at row 2 of the writer)
    w.cols[2].data = np.array([0, 1, 3, 0])
    doms = [w, r]
    out["L1: dynamic read without a numerator on a table tag"] = (_balanced(doms), _check(doms))
    # L3: an undeclared tag (301) with fixed writer rows (1, 5) and (1, 6) and a numerator-1 read (1, x): inferred a
    # table from the dynamic flag, so two values for id 1 passed
    w = _dom("udw", 2, {"id": ([1, 1, 0, 0], pub), "v": ([5, 6, 0, 0], pub), "m": ([0, 1, 0, 0], "commit")},
             lookups=[lambda d, V: d.lookup(301, V["id"], V["v"], num=-V["m"])])
    r = _dom("udr", 2, {"rid": ([1, 0, 0, 0], pub), "x": ([6, 0, 0, 0], "commit"), "act": ([1, 0, 0, 0], pub)},
             lookups=[lambda d, V: d.lookup(301, V["rid"], V["x"], num=V["act"])])
    doms = [w, r]
    out["L3: undeclared tag taken for a table"] = (_balanced(doms), _check(doms))
    if PREV or _l2():
        out.update(round3_l2())
    return out


def N_LAYOUT():
    """The L2 circuits' declaration: algsel's identifier column n is layout (so the refusal comes from the statement
    column the case is about, not from an undeclared identifier); every other algsel column stays undeclared."""
    if PREV:
        return None
    from zk.recur.writers import Support
    return {("algsel", "n"): Support()}


def round3_l2():
    """L2: statement columns (domain algsel: every public column is statement data except the layout columns n, h, na,
    ra) held the setup statement's values.  Each case: a circuit the check sees under statement S (setup), and the
    same circuit under another statement S', where a forged read of id 1 balances.  {case: (S' forgery balances,
    check under S)}."""
    if not PREV:
        from zk.recur import writers
        writers.ID_ARITY.update({TAG: 1, 202: 1})
    pub, com, FAKE = "public", "commit", 999

    def fixed_writer(m1):
        return _dom("fw", 2, {"id": ([1, 2, 0, 0], pub), "live": ([1, 1, 0, 0], pub), "v": ([12, 13, 0, 0], com),
                              "m": ([m1, 0, 0, 0], com)},
                    cons=[lambda V: (1 - V["live"]) * V["m"]],
                    lookups=[lambda d, V: d.lookup(TAG, V["id"], V["v"], num=-V["m"])])

    def reader():
        return _dom("rd", 2, {"rid": ([1, 0, 0, 0], pub), "x": ([FAKE, 0, 0, 0], com), "act": ([1, 0, 0, 0], pub)},
                    lookups=[lambda d, V: d.lookup(TAG, V["rid"], V["x"], num=V["act"], dynamic=True)])
    out = {}
    # a: the writer's tag is a statement column: 202 under S, TAG under S' (a second writer of id 1)
    def a(tg):
        return [fixed_writer(0), reader(), _dom("algsel", 2, {
            "tg": ([tg, 0, 0, 0], pub), "n": ([1, 5, 6, 7], pub), "c": ([FAKE, 0, 0, 0], com), "m": ([1, 0, 0, 0], com),
            "act": ([1, 0, 0, 0], pub)}, cons=[lambda V: (1 - V["act"]) * V["m"]],
            lookups=[lambda d, V: d.lookup(V["tg"], V["n"], V["c"], num=-V["m"])])]
    out["L2a: writer tag from a statement column"] = (_balanced(a(TAG)), _check(a(202), N_LAYOUT()))
    # b: a forcing constraint (q - 1) m = 0 with q a statement column: q = 0 under S kills the second writer, q = 1
    # under S' leaves it live
    def b(q):
        return [fixed_writer(0), reader(), _dom("algsel", 2, {
            "q": ([q, 0, 0, 0], pub), "n": ([1, 5, 6, 7], pub), "c": ([FAKE, 0, 0, 0], com),
            "m": ([1 if q else 0, 0, 0, 0], com), "act": ([1, 0, 0, 0], pub)},
            cons=[lambda V: (V["q"] - 1) * V["m"], lambda V: (1 - V["act"]) * V["m"]],
            lookups=[lambda d, V: d.lookup(TAG, V["n"], V["c"], num=-V["m"])])]
    out["L2b: forcing constraint with a statement coefficient"] = (_balanced(b(1)), _check(b(0), N_LAYOUT()))
    # c: the writer's numerator is a statement column: 0 under S, -1 under S'
    def c(mm):
        return [fixed_writer(0), reader(), _dom("algsel", 2, {
            "mm": ([mm, 0, 0, 0], pub), "n": ([1, 5, 6, 7], pub), "c": ([FAKE, 0, 0, 0], com)},
            lookups=[lambda d, V: d.lookup(TAG, V["n"], V["c"], num=-V["mm"])])]
    out["L2c: writer numerator from a statement column"] = (_balanced(c(1)), _check(c(0), N_LAYOUT()))
    # d: a dynamic lookup whose numerator is a statement column: 1 under S (a read), -1 under S' (a writer)
    def dd(q):
        return [fixed_writer(1 if q == 1 else 0), _dom("algsel", 2, {
            "q": ([q % (2**31 - 2**24 + 1), 0, 0, 0], pub), "n": ([1, 5, 6, 7], pub),
            "c": ([12 if q == 1 else FAKE, 0, 0, 0], com)},
            lookups=[lambda d, V: d.lookup(TAG, V["n"], V["c"], num=V["q"], dynamic=True)])] + \
            ([reader()] if q != 1 else [])
    out["L2d: read/write decided by a statement column"] = (_balanced(dd(-1)), _check(dd(1), N_LAYOUT()))
    return out


def main_round3():
    print("round 3 forgeries (" + ("control: code before the change" if PREV else "this code") + "):")
    for k, (bal, chk) in round3().items():
        print(f"  {k}: forged witness {'satisfies the constraints and balances' if bal else 'is caught'}")
        _show("    setup-time check", chk)
        assert bal, k
        assert chk.startswith("accepted" if PREV else "refused"), (k, chk)


def kept_keys():
    """scripts/outer_cached._setup keeps a layer's verification key per shape.  A kept key must record the digest of
    the writer check made with it; one without (made by older code, or written by hand) is refused.  layer.setup is
    replaced by the check plus a stand-in key (no GPU here).  {case: result}."""
    import pickle
    import tempfile
    import scripts.outer_cached as OC
    from zk.recur import codeid
    writers = None
    if not CONTROL:
        from zk.recur import writers
    doms, _, _, _, sup = _p2_parts()
    real = OC.layer.setup
    calls = []

    def fake(d, stmt=None, **kw):
        calls.append(1)
        if writers is not None:
            writers.check(d, stmt=stmt)
        return {"caps": b"stand-in"}
    OC.layer.setup = fake
    out = {}
    try:
        with tempfile.TemporaryDirectory() as td:
            vkp = os.path.join(td, "vk.pkl")
            kw = {} if CONTROL else {"stmt": sup}
            _, how = OC._setup(doms, vkp, **kw)
            out["made, then kept"] = how + " / " + OC._setup(doms, vkp, **kw)[1]
            pickle.dump((codeid.code_id(), {"caps": b"stand-in"}), open(vkp, "wb"))       # older format: no digest
            n = len(calls)
            try:
                r = OC._setup(doms, vkp, **kw)[1]
                out["kept key without a writer-check digest"] = f"accepted ({r}, setup ran: {len(calls) > n})"
            except RuntimeError as e:
                out["kept key without a writer-check digest"] = f"refused: {e}"
        # the layer-1 checkpoint of outer_cached.main (resume path): without the code identity and the writer-check
        # digest it is refused (review 2026-11-29 round 2, item 1); the code before the change resumes from it
        real_lp = OC.load_proof
        OC.load_proof = lambda prefix: {}
        try:
            for name, C in (("checkpoint without code identity or digest", {}),
                            ("checkpoint without a writer-check digest", {"codeid": codeid.code_id()})):
                with tempfile.TemporaryDirectory() as td:
                    pickle.dump(dict(vk={"caps": b"stand-in"}, vdoms=None, spec=None, smap=None, **C),
                                open(os.path.join(td, "layer1.pkl"), "wb"))
                    try:
                        OC.main("unused", "unused", td, 3)
                        out[name] = "accepted (resumed)"
                    except FileNotFoundError:            # went on to read the checkpoint's proof file
                        out[name] = "accepted (resumed: read layer1.proof)"
                    except RuntimeError as e:
                        out[name] = f"refused: {e}"
        finally:
            OC.load_proof = real_lp
    finally:
        OC.layer.setup = real
    return out


def main_kept():
    print("kept verification keys (" + ("control: code before the change" if CONTROL else "this code") + "):")
    r = kept_keys()
    for k, v in r.items():
        _show(k, v)
    assert r["made, then kept"] == "computed / kept", r
    w = r["kept key without a writer-check digest"]
    assert w.startswith("accepted (kept, setup ran: False)" if CONTROL else "refused"), w
    for k in ("checkpoint without code identity or digest", "checkpoint without a writer-check digest"):
        if CONTROL:
            assert r[k].startswith("accepted"), (k, r[k])
        else:
            assert r[k].startswith("refused") and ("other code" in r[k] if "identity" in k else "writer check" in r[k]), (k, r[k])


def test_k8_qwen():
    env = dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-m", "tests.test_k8_qwen", "p2"], env=env, check=True)
    subprocess.run([sys.executable, "-m", "tests.test_k8_qwen", "r3"], env=env, check=True)
    subprocess.run([sys.executable, "-m", "tests.test_k8_qwen", "kept"], env=env, check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("ZK_HASH", None)
    subprocess.run([sys.executable, "-m", "tests.test_k8_qwen", "b3"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["p2"]:
        main_p2()
    elif sys.argv[1:] == ["r3"]:
        main_round3()
    elif sys.argv[1:] == ["kept"]:
        main_kept()
    elif sys.argv[1:] == ["b3"]:
        main_b3()
    else:
        test_k8_qwen()
