"""Split node identifiers (docs/zk/setup-checks.md): a VAL memory that identifies a node by its index n as a field
element (reduced mod p) aliases nodes n and n + p, and the GLM 16K recording has 2,291,133,760 nodes > p =
2,130,706,433, so a prover could swap their values between readers.  The identifier is (n mod 2^30, n >> 30, h)
(algchip._nid).

On the host, nodes 3 and 3 + p written once and read once: with split identifiers the honest circuit passes the writer
check and a swap of their values leaves tuples unbalanced; K8_CONTROL=base (node ids taken mod p) shows the
aliasing: the swap balances and the writer check refuses the aliased identifiers.  guard(): node counts against the
bound (algchip.node_bound), and a recorded plan refused when the bound is set below its node count."""
import numpy as np

CONTROL = __import__("os").environ.get("K8_CONTROL") == "base"     # node ids taken mod p


def run():
    """Nodes 3 and 3 + p, each written once and read once, as the chip builds their identifier columns.  This code:
    distinct identifiers, the honest circuit passes the writer check, a swap of their values unbalances the tuples.
    Control (ids mod p): one identifier, the swap balances."""
    from zk.field import P
    from zk import domain as dm
    from zk.recur_glm import algchip as AC, trxchip as X, writers
    X.HOST[0] = True
    n = np.array([3, 3 + P, 0, 0], dtype=np.int64)
    V3, VP = [11, 12, 13, 14], [21, 22, 23, 24]          # the values (4 limbs) of nodes 3 and 3 + p
    split = hasattr(AC, "_nid")

    def ident(pub, nm, a):
        return list(AC._nid(pub, nm, a)) if split else [pub(nm, AC._red(a))]

    def doms(swap):
        d = dm.Domain("alglin", 2, 1)
        pub = X._pub(d, True)
        c = [d.col(f"c{j}", np.array([V3[j], VP[j], 0, 0])) for j in range(4)]
        if split:
            AC._wr(d, pub, n, np.zeros(4, dtype=np.int64), c, np.array([1, 1, 0, 0]))     # mult: one read each
        else:
            AC._wr(d, pub, AC._red(n), np.zeros(4, dtype=np.int64), c, np.array([1, 1, 0, 0]))
        r = dm.Domain("algread", 2, 1)
        rp = X._pub(r, True)
        got = [VP, V3] if swap else [V3, VP]             # swap: the reader of node 3 gets node 3 + p's value
        a = [r.col(f"a{j}", np.array([got[0][j], got[1][j], 0, 0])) for j in range(4)]
        r.lookup(AC.VAL_TAG, *ident(rp, "na", n), rp("ha", np.zeros(4, dtype=np.int64)), *a,
                 num=rp("ra", np.array([1, 1, 0, 0])), dynamic=True)
        return [d, r]
    res = {}
    for swap in (False, True):
        fails, unb = X.host_check(doms(swap))
        res[swap] = not fails and not unb
        print(f"  {'swapped' if swap else 'honest'} reads: {'constraints hold and tuples balance' if res[swap] else f'caught ({len(fails)} constraints, {len(unb)} unbalanced tuples)'}")
    try:
        writers.check(doms(False))
        chk = "accepted"
    except writers.WriterError as e:
        chk = f"refused: {e}"
    print(f"  writer check on the honest circuit: {chk[:160]}")
    assert res[False], "honest reads must balance"
    if CONTROL:
        assert res[True] and chk.startswith("refused"), (res, chk)
        print("control (node ids mod p): the swap balances; the writer check refuses the aliased identifiers")
    else:
        assert not res[True] and chk.startswith("accepted"), (res, chk)
        print("split identifiers: nodes 3 and 3 + p are distinct; the swap is caught; the honest circuit passes")


def guard():
    """Node-count guard: a recording with too many nodes for the identifier is refused when its plan is made.  The
    shapes' node counts against the bound, and a recorded protocol's plan with the bound lowered below its node count."""
    import numpy as np
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur_glm import trx, algchip as AC
    from tests.glm.test_algchip import protocol
    for name, n in (("GLM 1x4K", 1_076_183_918), ("GLM 4x4K", 2_165_709_294), ("GLM 16K", 2_291_133_760)):
        try:
            AC.node_bound(n)
            r = "accepted"
        except ValueError as e:
            r = f"refused: {str(e)[:70]}"
        print(f"  {name} ({n:,} nodes): {r}")
        assert r.startswith("refused") == (n > AC.NODE_MAX), (name, r)
    tr = Transcript(b"alg-test", 4)
    protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: protocol(T.Transcript(b"alg-test", 4, msgs=tr.msgs)))
    lay = trx.layout(rt)
    n = len(rt.alg.ops)
    old = AC.NODE_MAX
    AC.NODE_MAX = n - 1                 # a plan with more nodes than the bound
    try:
        AC.APlan(rt.alg, lay)
        r = "accepted"
    except ValueError as e:
        r = f"refused: {str(e)[:60]}"
    finally:
        AC.NODE_MAX = old
    print(f"  a recorded plan of {n} nodes with the bound at {n - 1}: {r}")
    assert r.startswith("refused")


def small_bits():
    """The split identifier exercised with nonzero high parts: NID_BITS lowered to 3, so the recorded layer-1 chips of a
    protocol with statement block sums (tests/test_k8_writers._algsel_doms) have node indices well above 2^3.  Every
    constraint holds and every tuple balances, the statement map's columns equal the domains' and its declaration
    holds over random statements, and the writer check accepts the circuit."""
    from zk.recur_glm import algchip as AC, writers
    from zk.recur_glm import trxchip as X
    from tests.test_k8_writers import _algsel_doms, _balanced, declaration_problems
    X.HOST[0] = True
    old = AC.NID_BITS
    AC.NID_BITS = 3
    try:
        doms, sm, plan, st = _algsel_doms()
        hi = [(d.name, c.name) for d in doms for c in d.cols if c.name.endswith("_hi") and np.any(np.asarray(c.data))]
        print(f"  NID_BITS = 3: {len(hi)} high-part columns are nonzero ({', '.join(f'{a}.{b}' for a, b in hi[:6])}, ...)")
        assert hi and any(a == "algsel" for a, _ in hi)
        assert _balanced(doms)
        sup = sm.support()
        pr = declaration_problems(sm, sup, doms, plan.label, st, 16)
        assert not pr, pr
        writers.check(doms, stmt=sup)
        print("  constraints hold, tuples balance, the statement declaration holds, the writer check accepts")
        _stmt_check(doms, sm, plan, st)
    finally:
        AC.NID_BITS = old


def _stmt_check(doms, sm, plan, st):
    """Layer 2's statement check (stmtmap.check, run here with host arithmetic on claims computed from layer 1's
    statement columns): accepts the honest claims and hints; refuses a wrong nb_hi or nb claim, and an operand's high
    part changed in the sort hints."""
    from zk.fe import fe
    from zk.field import P
    from zk.recur_glm import layer
    F = fe(4)
    Xp = sm.public(plan.label, st)
    H, A = sm.aux(plan.label, st)
    rng = np.random.default_rng(1)
    ch = rng.integers(0, P, (4, 2))
    sm._head_pins = lambda *a: None              # this protocol's label has no model head or sequence commitments
    sm._commits = lambda *a: []
    deferred = []
    for (dn, cn), col in layer.statement_cols(doms).items():
        pt = rng.integers(0, P, (4, int(np.log2(len(col)))))
        nz = np.flatnonzero(col)
        v = layer._rows_mle(F, pt, nz.tolist(), [F.base(int(x)) for x in col[nz]], scalar=True)
        deferred.append(((dn, cn), pt, np.asarray(v)))

    def run(dfr, hints):
        try:
            sm.check(F, Xp, (hints, ch, A), dfr, None)
            return "accepted"
        except ValueError as e:
            return f"refused: {e}"
    out = {"honest": run(deferred, H)}
    for bad in ("nb_hi", "nb"):
        dd = [(k, pt, (np.asarray(v) + int(k == ("algsel", bad))) % P) for k, pt, v in deferred]
        out[f"wrong {bad} claim"] = run(dd, H)
    c = sm.calls[0]
    Hb = np.asarray(H).copy().reshape(-1)
    Hb[3 * c["R"]] = (Hb[3 * c["R"]] + 1) % P               # the first operand's high part (call 0)
    out["an operand's high part changed in the hints"] = run(deferred, Hb.reshape(np.shape(H)))
    for k, v in out.items():
        print(f"  layer 2 statement check, {k}: {v}")
    assert out["honest"] == "accepted" and all(v.startswith("refused") for k, v in out.items() if k != "honest"), out


def test_k8_idwrap():
    import os
    import subprocess
    import sys
    base = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    base.pop("ZK_HASH", None)
    subprocess.run([sys.executable, "-m", "tests.test_k8_idwrap", "run"], env=base, check=True)
    if not CONTROL:
        subprocess.run([sys.executable, "-m", "tests.test_k8_idwrap", "guard"], env=base, check=True)
        subprocess.run([sys.executable, "-m", "tests.test_k8_idwrap", "small"], env=dict(base, ZK_HASH="poseidon2"),
                       check=True)


if __name__ == "__main__":
    import sys
    {"run": run, "guard": guard, "small": small_bits}.get((sys.argv[1:] or [""])[0], test_k8_idwrap)()
