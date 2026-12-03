"""Layer-1 equivalence of two trees on the tiny GLM shape (GPU, 2 cards): the tiny main
proof, layer 1 recorded, its per-shape preparation built (ZK_L1PREP=DIR: dag arrays, p2 arrays, skeleton), and two
layer-1 proofs (the first builds the preparation, the second reads it); prints sha256 of the main proof, of every
preparation file and of both layer-1 proofs.  Run under each tree (PYTHONPATH) with its own DIR and diff the outputs;
the batch changes no layer-1 proof (layer 2's key changes: stmtmap._pad_zero).

  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 ZK_L1PREP=DIR ZK_L1GPU=1 python -m scripts.glm_l1_hash"""
import hashlib
import os
import numpy as np


def main():
    import zk.transcript as T
    from zk import proofio, glmdist as GD, ext, glmrelease
    from zk.recur_glm import trx, p2rec, layer, big, algchip as AC, p2chip as PC, stmtmap as SM
    from scripts.glm_layer1 import inputs, verifier, statement, label_of, nseq_of_label
    from scripts.layer1_cached_glm import AlgData
    import inspect
    spec, rel, C_T, toks, targets = inputs("tiny")
    proof, _, _, _ = GD.prove(spec, 2, [0, 1])
    print("main proof", hashlib.sha256(proofio.dump_proof(proof)).hexdigest())
    st, label = statement(toks, targets), label_of(rel, toks, targets)
    ext.CPU[0] = True
    rt = trx.record(verifier(spec, rel, C_T, toks, targets, proof, pin=True), statement=st)
    ext.CPU[0] = False
    rt.vocab = int(glmrelease.config(rel).V)
    ap = AC.APlan(AlgData(rt.alg, st), rt)
    kw = {"coverage_check": True} if "coverage_check" in inspect.signature(PC.Plan.__init__).parameters else {}
    plan = PC.Plan(rt, ap.mval, ap.qbit, **kw)
    plan.precompute()
    ap.precompute()
    msgs = p2rec.flatten(proof, list(rt.sh.order))
    for rep in range(2):
        doms = big.build_p2(plan, ap, msgs, st, label, log=lambda *a: None)
        nsel = [d.n for d in doms if d.name == "algsel"][0]
        smap = SM.StatementMap(ap, plan, len(label), sel_n=nsel, src_rl=big.RL, nseq=nseq_of_label(label))
        layer.setup(doms, stmt=smap.support())
        tr = T.Transcript(layer.label(b"layer1"), 4)
        layer.prove(tr, doms, pub=smap.public(label, st), aux=smap.aux(label, st))
        print(f"layer-1 proof [{rep}]", hashlib.sha256(proofio.dumps(tr.msgs)).hexdigest())
        del doms
    prep = os.environ.get("ZK_L1PREP")
    if prep:
        for dp, _, fs in sorted(os.walk(prep)):
            for f in sorted(fs):
                if f.endswith(".npy"):
                    p = os.path.join(dp, f)
                    print("prep", os.path.relpath(p, prep), hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])


if __name__ == "__main__":
    main()
