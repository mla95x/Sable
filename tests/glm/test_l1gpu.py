"""The GPU layer-1 build (ZK_L1GPU) against the host build, on the Poseidon2 protocol of
tests/test_p2layer1.py: node values bit-identical to the host core (and the same failing assertions,
also on a tampered message), every domain column identical, and the same layer-1 proof transcript.
Runs in a subprocess with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np


def _checks():
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur_glm import trx, p2chip as PC, algchip as AC, layer, alg
    from zk.recur_glm.dagdev import evaluate_gpu
    from tests.glm.test_p2layer1 import _protocol, D, PCS
    tr = Transcript(b"l1-p2", D)
    _protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: _protocol(T.Transcript(b"l1-p2", D, msgs=tr.msgs)))
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=False)   # synthetic: test_p2chip.protocol sends two field messages nothing reads
    W = PC.witness(plan, rt.msgs)
    # node values: host core vs GPU, bit for bit
    Vh, bh = alg.evaluate_fast(ap.g, rt.msgs, W["draws"], W["qs"])
    Vg, bg = evaluate_gpu(ap.g, rt.msgs, W["draws"], W["qs"], log=print)
    assert Vg.dtype == np.uint32 and Vg.shape == Vh.shape
    assert np.array_equal(Vh.astype(np.uint32), Vg), int((Vh.astype(np.uint32) != Vg).any(axis=1).sum())
    assert bh == bg == []
    print(f"node values identical ({len(Vh)} nodes)")
    # a changed message: same values, same failing assertions
    msgs = list(rt.msgs)
    i = next(i for i, m in enumerate(msgs) if isinstance(m, np.ndarray) and m.size > 1)
    m = msgs[i].copy()
    m.reshape(-1)[0] = (int(m.reshape(-1)[0]) + 1) % 0x7f000001
    msgs[i] = m
    Vh2, bh2 = alg.evaluate_fast(ap.g, msgs, W["draws"], W["qs"])
    Vg2, bg2 = evaluate_gpu(ap.g, msgs, W["draws"], W["qs"])
    assert np.array_equal(Vh2.astype(np.uint32), Vg2) and bh2 == bg2
    print(f"changed message: identical values, {len(bg2)} failing assertions on both")
    # per-shape inputs (ZK_L1PREP): same values, captured on the first call and reused
    import tempfile
    from zk.recur_glm.dagdev import evaluate_prep
    prep = tempfile.mkdtemp(prefix="l1dag_")
    for mm, Vref, bref in ((rt.msgs, Vh, bh), (msgs, Vh2, bh2), (rt.msgs, Vh, bh)):
        Vp, bp = evaluate_prep(ap.g, prep, mm, W["draws"], W["qs"], log=print)
        assert np.array_equal(Vref.astype(np.uint32), Vp.view(np.uint32).get()) and bp == bref
    print("per-shape inputs: identical values and assertions (honest, changed, honest again)")

    # full build both ways: identical columns and identical layer-1 proof
    def build(gpu):
        if gpu:                                   # node values kept on the device, lazy gather columns
            os.environ["ZK_L1GPU"] = "1"
            Wg = PC.witness(plan, rt.msgs)        # segment columns on the GPU
            os.environ["ZK_L1GPU"] = "0"
            V, bad = evaluate_gpu(ap.g, rt.msgs, W["draws"], W["qs"], keep=True)
            assert not bad
            WA = AC.witness_gpu(ap, V, W["draws"])
            return PC.domains(plan, Wg) + AC.domains(ap, WA)
        else:
            V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
            assert not bad
            WA = AC.witness(ap, V, W["draws"])
        return PC.domains(plan, W) + AC.domains(ap, WA)
    dh, dg = build(False), build(True)
    assert [d.name for d in dh] == [d.name for d in dg]
    for a, b in zip(dh, dg):
        for ca, cb in zip(a.cols, b.cols):
            if ca.data is None:
                assert cb.data is None
                continue
            x = ca.data.cpu().numpy() if hasattr(ca.data, "cpu") else np.asarray(ca.data)
            y = cb.data.cpu().numpy() if hasattr(cb.data, "cpu") else np.asarray(cb.data)
            assert np.array_equal(x.astype(np.int64).reshape(-1) % 0x7f000001, y.astype(np.int64).reshape(-1) % 0x7f000001), (a.name, ca.name)
    th, tg = Transcript(layer.label(b"layer1", **PCS), D), Transcript(layer.label(b"layer1", **PCS), D)
    layer.prove(th, dh, **PCS)
    layer.prove(tg, dg, **PCS)
    assert len(th.msgs) == len(tg.msgs)
    for x, y in zip(th.msgs, tg.msgs):
        assert (x == y) if isinstance(x, (bytes, bytearray)) else np.array_equal(np.asarray(x), np.asarray(y))
    print(f"columns and layer-1 proof identical ({len(dh)} domains, {len(th.msgs)} messages)")


def _seg_checks():
    import cupy as cp
    from zk.recur_glm import p2dom as PD
    from zk.recur_glm.p2segdev import SegGen, SegCol
    rng = np.random.default_rng(5)
    n = 3000
    x = rng.integers(0, 0x7f000001, size=(n, 16), dtype=np.int64)
    Ws, _ = PD.witness(x)
    g = SegGen(cp.asarray(x.astype(np.uint32)))
    for k in range(len(PD.SEGS)):
        for j, c in enumerate(PD.cols(k)):
            col = SegCol(g, k, j)
            assert np.array_equal(col.cpu().numpy(), np.asarray(Ws[k][c]).astype(np.int32)), (k, c)
            part = col[1000:2048]
            assert np.array_equal(part.cpu().numpy(), np.asarray(Ws[k][c])[1000:2048].astype(np.int32)), (k, c)
    print(f"Poseidon2 segment columns on the GPU identical ({len(PD.SEGS)} segments, {n} rows, sliced too)")


def test_l1gpu():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _seg_checks()
        _checks()
    else:
        test_l1gpu()
        print("GPU layer-1 build: bit-identical to the host build")
