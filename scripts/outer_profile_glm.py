"""Stage times of outer.fill (a layer's per-proof build from its per-shape preparation).
usage: python -m scripts.outer_profile_glm PREP VERIFIED_PROOF   (ZK_HASH=poseidon2)"""
import sys
import time
import numpy as np
import torch
from zk import proofio
from zk.recur_glm import cachefile, layer, p2chip as PC, algchip as AC, trxchip as X_


def main(pp, proof):
    t = time.time()

    def lap(k):
        nonlocal t
        torch.cuda.synchronize()
        print(f"  {k:28s} {time.time() - t:6.2f}s", flush=True)
        t = time.time()
    msgs = proofio.loads(open(proof, "rb").read())
    lap("load proof")
    R = cachefile.load(pp)
    plan, ap = R["plan"], R["ap"]
    X = np.asarray(ap.g.rt.statement["pub"], dtype=np.int64).reshape(-1, 4)
    lap("load preparation")
    for rep in range(2):
        print(f"rep {rep}: {plan.N:,} permutations, {len(ap.g.ops):,} algebra ops")
        st = {"pub": X.reshape(-1).tolist()}
        W = PC.witness(plan, msgs)
        lap("Poseidon2 witness")
        V, bad = AC.node_values(ap, msgs, W["draws"], W["qs"], st)
        assert not bad
        lap("node values")
        WA = AC.witness(ap, V, W["draws"], statement=st)
        lap("algebra witness")
        X_.HOST[0] = True
        pd = PC.domains(plan, W)
        lap("Poseidon2 domains")
        ad = AC.domains(ap, WA, statement=st)
        lap("algebra domains")
        X_.HOST[0] = False
        spec = layer.statement_cols(pd + ad)
        pm = AC.pub_map(ap)
        lap("spec")
        del W, V, WA, pd, ad


if __name__ == "__main__":
    main(*sys.argv[1:3])
