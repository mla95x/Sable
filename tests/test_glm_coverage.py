"""The coverage check (p2chip.coverage) on the GLM recordings, and layer 2's padding assertion (stmtmap._pad_zero) on
GLM (docs/zk/setup-checks.md).  Needs 2 GPUs (main proofs, layer-1 and layer-2 proofs); the recordings
themselves run on the host.

  report  For each tiny statement shape (tiny: one sequence; tinyb2: two, the multi-sequence statement): layer 1
          recorded from an honest main proof (rank forks, joins, the layout and assignment messages, multiplicities),
          layer 2 recorded from its layer-1 proof, the zero-knowledge layer's recording of layer 2 (one client):
          every coverage finding is printed with the verifier's line that read the message (ZK_COV_SITES=1).  The
          run fails if any recording has a finding (each is a missing constraint or an exemption to document).
  pad     Layer 1's public input X padded (n_st % 4 != 0 for the shape used): a layer-1 proof of honest B whose X
          carries 1 in its first padding element (the native layer-1 verifier accepts it).  Fixed: the layer-2
          circuit recorded from A does not fill with it (assertion "public input padding").  Controls: without
          _pad_zero the coverage check stops layer 2's record (the padding read by the sponge only); without both,
          B's padded proof fills layer 2 (the free element).

  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 python -m tests.test_glm_coverage report
  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 python -m tests.test_glm_coverage pad"""
import os
import sys
import numpy as np

os.environ.setdefault("ZK_COV_SITES", "1")


def _main_proof(name):
    from zk import glmdist as GD
    from scripts.glm_layer1 import inputs, statement, label_of
    spec, rel, C_T, toks, targets = inputs(name)
    proof, _, _, _ = GD.prove(spec, 2, [0, 1])
    return dict(spec=spec, rel=rel, C_T=C_T, toks=toks, targets=targets, proof=proof,
                label=label_of(rel, toks, targets), st=statement(toks, targets))


def _layer1_plan(A, coverage=True):
    from zk import ext, glmrelease
    from zk.recur_glm import trx, algchip as AC, p2chip as PC
    from scripts.glm_layer1 import verifier
    from scripts.layer1_cached_glm import AlgData
    ext.CPU[0] = True
    rt = trx.record(verifier(A["spec"], A["rel"], A["C_T"], A["toks"], A["targets"], A["proof"], pin=True),
                    statement=A["st"])
    ext.CPU[0] = False
    rt.vocab = int(glmrelease.config(A["rel"]).V)
    ap = AC.APlan(AlgData(rt.alg, A["st"]), rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=coverage)
    return list(rt.sh.order), plan, ap, rt


def _layer1(plan, ap, order, p, xpad=None):
    import zk.transcript as T
    from zk.recur_glm import p2rec, layer, big, stmtmap as SM
    from scripts.glm_layer1 import nseq_of_label
    msgs = p2rec.flatten(p["proof"], order)
    doms = big.build_p2(plan, ap, msgs, p["st"], p["label"], log=lambda *a: None)
    nsel = [d.n for d in doms if d.name == "algsel"][0]
    smap = SM.StatementMap(ap, plan, len(p["label"]), sel_n=nsel, src_rl=big.RL, nseq=nseq_of_label(p["label"]))
    X1 = smap.public(p["label"], p["st"])
    n_st = smap.n_enc + sum(smap.st_len.values())
    if xpad is not None:
        assert X1.size > n_st, "no padding in this public input"
        X1 = X1.copy()
        X1.reshape(-1)[n_st] = xpad
    vk1 = layer.setup(doms, stmt=smap.support())
    lab1 = layer.label(b"layer1")
    tr = T.Transcript(lab1, 4)
    layer.prove(tr, doms, pub=X1, aux=smap.aux(p["label"], p["st"]))
    vd1, sp1 = big.skeleton(doms), layer.statement_cols(doms)
    Xv = layer.verify(T.Transcript(lab1, 4, msgs=tr.msgs), vd1, vk1, sp1, pub=True, defer=True, aux=True)[0]
    assert np.array_equal(np.asarray(Xv) % (2**31 - 2**24 + 1), X1 % (2**31 - 2**24 + 1))   # the native verifier accepts
    return dict(msgs=tr.msgs, vk=vk1, vd=vd1, sp=sp1, smap=smap, X1=X1, n_st=n_st, lab=lab1)


def _commits(p):
    from zk import llm
    from scripts.glm_layer1 import nseq_of_label
    n = nseq_of_label(p["label"])
    head = p["label"][:len(p["label"]) - 32 * n - 65]
    x, y = np.asarray(p["st"]["x"]).reshape(n, -1), np.asarray(p["st"]["y"]).reshape(n, -1)
    return np.concatenate([llm.global_commit(head)] + [llm.seq_commit(x[b], y[b]) for b in range(n)]).reshape(-1, 4)


def _layer2(L1):
    import zk.transcript as T
    from zk.recur_glm import layer, outer
    return outer.record(lambda: layer.verify(T.Transcript(L1["lab"], 4, msgs=L1["msgs"]), L1["vd"], L1["vk"], L1["sp"],
                                             pub=True, defer=True, aux=True), check=L1["smap"].check)


def report():
    import zk.transcript as T
    from zk.recur_glm import p2chip as PC, layer, outer
    total = 0
    for name in ("tiny", "tinyb2"):
        with PC.report_coverage() as found:
            A = _main_proof(name)
            order, plan, ap, _ = _layer1_plan(A)
            L1 = _layer1(plan, ap, order, A)
            rt2, X2, _ = _layer2(L1)
            d2, vd2, sp2, _ = outer.build(rt2, X2)
            vk2 = layer.setup(d2, stmt=sp2)
            lab2 = layer.label(b"outer")
            tr = T.Transcript(lab2, 4)
            layer.prove(tr, d2, pub=X2)
            rt3, X3, _ = outer.record(lambda: layer.verify(T.Transcript(lab2, 4, msgs=tr.msgs), vd2, vk2, sp2,
                                                           pub=True), rows=[0, 1, 2, 3])
            outer.build(rt3, X3)
        for (lab, bad), what in zip(found, ("layer 1 (GLM main verifier)", "layer 2", "zero-knowledge layer")):
            print(f"[{name}] {what}: {len(bad)} finding(s)")
            for b in bad:
                print(f"    {b}")
            total += len(bad)
        print(f"[{name}] layer 1 public input: {L1['n_st']} statement elements, {L1['X1'].size - L1['n_st']} padding")
    assert total == 0, f"{total} coverage finding(s): each a missing constraint or an exemption to document"
    print("coverage: no finding on the GLM recordings")


def pad():
    from zk.field import P
    from zk.recur_glm import stmtmap as SM, p2chip as PC, outer
    name = None
    for nm in ("tiny", "tinyb2"):
        A = _main_proof(nm)
        order, plan, ap, _ = _layer1_plan(A)
        LA = _layer1(plan, ap, order, A)
        if LA["X1"].size > LA["n_st"]:
            name = nm
            break
        print(f"{nm}: no padding in layer 1's public input ({LA['n_st']} elements)")
    assert name is not None, "no tiny shape with padding"
    B = _main_proof(name + ":7")
    LB = _layer1(plan, ap, order, B, xpad=1)
    print(f"{name}: layer-1 proof of B with X's first padding element 1: the layer-1 verifier accepts it")
    rt2, X2, _ = _layer2(LA)
    _, _, _, (plan2, ap2) = outer.build(rt2, X2)
    try:
        outer.fill(plan2, ap2, LB["msgs"], _commits(B) % P)
        raise AssertionError("layer 2 filled with a nonzero padding element")
    except AssertionError as e:
        assert "filled with" not in str(e), e
        print(f"fixed: layer 2 does not fill ({str(e)[:120]})")
    pz, cv = SM.StatementMap._pad_zero, PC.coverage
    SM.StatementMap._pad_zero = lambda *a: None
    try:
        try:
            rt2c, X2c, _ = _layer2(LA)
            outer.build(rt2c, X2c)
            raise AssertionError("the coverage check let the unread padding through")
        except ValueError as e:
            assert "read by no check" in str(e), e
            print("control 1 (no padding assertion): the coverage check stops layer 2's record")
        PC.coverage = lambda plan, rt, report=False: []
        rt2c, X2c, _ = _layer2(LA)
        _, _, _, (plan2c, ap2c) = outer.build(rt2c, X2c)
        outer.fill(plan2c, ap2c, LB["msgs"], _commits(B) % P)
        print("control 2 (a tree without either check): the nonzero padding fills layer 2 (the free element)")
    finally:
        SM.StatementMap._pad_zero, PC.coverage = pz, cv


if __name__ == "__main__":
    {"report": report, "pad": pad}[sys.argv[1] if sys.argv[1:] else "report"]()
