"""Layer 1 for main proofs built with ZK_HASH=poseidon2 (the Poseidon2 hash chip, zk/recur/p2chip.py):
record the main verifier once (proof A of a tiny model), then build the layer-1 witness of proof B
(another prompt and salt) from B's messages and statement alone and check every constraint and the
memory balance on the host; B against A's statement fails.
Usage: ZK_HASH=poseidon2 python -m scripts.l1_p2_glm DIR       (GPU: makes proofs A and B in DIR)
       ZK_HASH=poseidon2 CUDA_VISIBLE_DEVICES= python -m scripts.l1_p2_glm DIR check   (host)"""
import os
import pickle
import sys
import time
import numpy as np
from zk import llm
from zk.mhash import TR_P2
from zk.recur_glm import trx, trxchip as X, p2chip as PC, algchip as AC
from tests.test_cpuverify import SH
from scripts.l1_reuse_glm import make, _cpu


def check(rt, plan, ap, p, label):
    """Host check of layer 1 for proof p from the recorded structure; label: p's transcript label."""
    W = PC.witness(plan, p["msgs"], label)
    V, bad_asserts = AC.node_values(ap, p["msgs"], W["draws"], W["qs"], p["st"])
    WA = AC.witness(ap, V, W["draws"], statement=p["st"])
    fails, bad = X.host_check(PC.domains(plan, W, label) + AC.domains(ap, WA, statement=p["st"]))
    return len(bad_asserts), fails, len(bad)


def main():
    assert TR_P2, "run with ZK_HASH=poseidon2"
    out = sys.argv[1]
    if len(sys.argv) < 3:
        import torch
        from zk import model as mdl
        from tests.tiny import tiny_get
        from tests.test_cpuverify import CFG
        cfg = mdl.Cfg(**CFG)
        M = mdl.quantize_weights(cfg, tiny_get(cfg, 3))
        mdl.calibrate(M, torch.randint(0, cfg.V, (1, 256), generator=torch.Generator().manual_seed(1)))
        A = make(M, 2, bytes(32))
        B = make(M, 7, bytes(range(32)))
        assert A["label"] != B["label"]
        _cpu(M)
        for Ly in M.layers:
            _cpu(Ly)
        os.makedirs(out, exist_ok=True)
        pickle.dump(dict(M=M, A=A, B=B), open(os.path.join(out, "ab.pkl"), "wb"))
        print("proofs A and B written")
        return
    X.HOST[0] = True
    d = pickle.load(open(os.path.join(out, "ab.pkl"), "rb"))
    M, A, B = d["M"], d["A"], d["B"]
    sh = llm.Shp(M.cfg, *SH)
    t0 = time.time()
    rt = trx.record(lambda: llm.verify(M, sh, A["tokens"], A["targets"], A["msgs"], C_W=A["cw"], cpu=True),
                    statement=A["st"])
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    print(f"record A (once per shape) {time.time() - t0:.0f}s: {plan.N:,} permutations, "
          f"{len(plan.draws):,} draws, {len(plan.roots)} root checks, {len(rt.alg.ops):,} algebra ops", flush=True)
    for name, p in (("A", A), ("B", B)):
        t0 = time.time()
        r = check(rt, plan, ap, p, p["label"])
        print(f"proof {name}: failing assertions, constraints, unbalanced = {r} ({time.time() - t0:.0f}s)", flush=True)
        assert r == (0, [], 0), r
    r = check(rt, plan, ap, dict(B, st=A["st"]), A["label"])
    print(f"proof B checked against A's statement: {r}")
    assert r != (0, [], 0)
    print("Poseidon2 layer-1 witness of a second proof built from the recorded structure")


if __name__ == "__main__":
    main()
