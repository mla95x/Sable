"""The per-shape layer-1 skeleton (l1prep, ZK_L1PREP) on the Poseidon2 protocol of tests/test_p2layer1.py:
captured on proof A, the domains it assembles for proof A and for a second proof B of the same shape (other
randomness) have the same columns as their direct host builds, and the same layer-1 proofs; with the GPU
witness (lazy columns) too.  Runs in a subprocess with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import tempfile
import numpy as np


def _cols_equal(da, db):
    assert [d.name for d in da] == [d.name for d in db]
    for a, b in zip(da, db):
        assert [c.name for c in a.cols] == [c.name for c in b.cols], a.name
        for ca, cb in zip(a.cols, b.cols):
            if ca.data is None:
                assert cb.data is None
                continue
            x = ca.data.cpu().numpy() if hasattr(ca.data, "cpu") else np.asarray(ca.data)
            y = cb.data.cpu().numpy() if hasattr(cb.data, "cpu") else np.asarray(cb.data)
            assert np.array_equal(x.astype(np.int64).reshape(-1) % 0x7f000001,
                                  y.astype(np.int64).reshape(-1) % 0x7f000001), (a.name, ca.name)


def _proof(doms, D, PCS):
    from zk.transcript import Transcript
    from zk.recur_glm import layer
    t = Transcript(layer.label(b"layer1", **PCS), D)
    layer.prove(t, doms, **PCS)
    return t.msgs


def _same(m1, m2):
    assert len(m1) == len(m2)
    for x, y in zip(m1, m2):
        assert (x == y) if isinstance(x, (bytes, bytearray)) else np.array_equal(np.asarray(x), np.asarray(y))


def _checks():
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur_glm import trx, p2chip as PC, algchip as AC, l1prep
    from zk.recur_glm.dagdev import evaluate_gpu
    from tests.glm.test_p2layer1 import _protocol, D, PCS
    tr = Transcript(b"l1-p2", D)
    _protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: _protocol(T.Transcript(b"l1-p2", D, msgs=tr.msgs)))
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=False)   # synthetic: test_p2chip.protocol sends two field messages nothing reads

    def witnesses(msgs, gpu):
        W = PC.witness(plan, msgs)
        if gpu:
            V, bad = evaluate_gpu(ap.g, msgs, W["draws"], W["qs"], keep=True)
            WA = AC.witness_gpu(ap, V, W["draws"])
        else:
            V, bad = AC.node_values(ap, msgs, W["draws"], W["qs"])
            WA = AC.witness(ap, V, W["draws"])
        assert not bad
        return W, WA

    def direct(msgs):
        W, WA = witnesses(msgs, False)
        return PC.domains(plan, W) + AC.domains(ap, WA)
    store = tempfile.mkdtemp(prefix="l1prep_")
    W, WA = witnesses(rt.msgs, False)
    l1prep.capture(plan, ap, W, WA, None, None, store)
    trb = Transcript(b"l1-p2", D)
    _protocol(trb, np.random.default_rng(4))
    for nm, msgs in (("A", rt.msgs), ("B", trb.msgs)):
        ref = direct(msgs)
        mref = _proof(ref, D, PCS)
        for gpu in (False, True):
            W, WA = witnesses(msgs, gpu)
            doms = l1prep.assemble(plan, ap, W, WA, None, None, store)
            _cols_equal(ref, doms)
            _same(mref, _proof(doms, D, PCS))
            print(f"proof {nm}, {'GPU' if gpu else 'host'} witness: assembled columns and layer-1 proof identical "
                  f"({len(doms)} domains)")


def test_l1prep():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_l1prep()
        print("layer-1 skeleton: assembled builds identical to direct builds")
