"""Layer 1 from a cached structure: record the main verifier once (proof A), then build the layer-1
witness of a second proof B (another prompt and salt, same model and shape) from B's messages and
statement alone, and check every constraint and the memory balance on the host.  B's witness must
not need a recording of B.
Usage: python -m scripts.l1_reuse_glm DIR       (GPU: makes proofs A and B in DIR)
       CUDA_VISIBLE_DEVICES= python -m scripts.l1_reuse_glm DIR check   (host: records A, checks A and B)"""
import os
import pickle
import sys
import time
import numpy as np
import torch
from zk import model as mdl, llm
from zk.field import P
from zk.recur_glm import big, trx, trxchip as X, mrkchip as MC, algchip as AC
from tests.tiny import tiny_get
from tests.test_llm import statement
from tests.test_cpuverify import CFG, SH

X._dev = X.B._dev = MC._dev = AC._dev = lambda a: np.asarray(a, dtype=np.int64) % P


def make(M, seed, salt):
    sh = llm.Shp(M.cfg, *SH)
    tokens, targets = statement(M, SH[0], SH[1], SH[4], seed=seed)
    cw = llm.weights_digest(M, sh)
    msgs = llm.prove(M, sh, tokens, targets, C_W=cw, salt=salt)
    llm.verify(M, sh, tokens, targets, msgs, C_W=cw, salt=salt)
    st = dict(x=[int(v) for v in tokens.reshape(-1).tolist()],
              y=[int(v) for v in np.asarray(targets.cpu() if torch.is_tensor(targets) else targets).reshape(-1).tolist()])
    label = llm.statement(M, sh, tokens, targets, cw, None, bytes(32), salt)
    return dict(tokens=tokens.cpu(), targets=targets.cpu() if torch.is_tensor(targets) else targets, cw=cw,
                msgs=msgs, st=st, salt=salt, label=label)


def _cpu(o):
    for k, v in list(vars(o).items()):
        if torch.is_tensor(v):
            setattr(o, k, v.cpu())




def check(lay, g, p, label, pl):
    """Host check of layer 1 for proof p from the cached (lay, g) and plans pl (made with the recorded
    proof's label: the plans do not depend on it); label: p's transcript label."""
    lay.label = label
    ap, tp, mp = pl
    W = MC.layer_witness(tp, mp, p["msgs"])
    vals = trx.byte_values(lay, p["msgs"], [bytes(nb) for _, _, nb in lay.outs], label)
    dig, _, _ = trx.replay_fast(lay, vals)
    draws = trx.draw_values(lay, dig)
    WT = W[0]
    to = WT["outw"] if "outw" in WT else sum(WT["out"][f"o{j}"] << (8 * j) for j in range(4)).reshape(-1, 16)
    qs = MC.query_positions(mp, tp, to)
    V, bad_asserts = AC.node_values(ap, p["msgs"], draws, qs, p["st"])
    WA = AC.witness(ap, V, draws, statement=p["st"])
    fails, bad = X.host_check(MC.layer_domains(tp, mp, p["msgs"], None, W, mval=ap.mval)
                              + AC.domains(ap, WA, statement=p["st"]))
    return len(bad_asserts), fails, len(bad)


def main():
    out = sys.argv[1]
    if len(sys.argv) < 3:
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
    d = pickle.load(open(os.path.join(out, "ab.pkl"), "rb"))
    M, A, B = d["M"], d["A"], d["B"]
    sh = llm.Shp(M.cfg, *SH)
    t0 = time.time()
    rt = trx.record(lambda: llm.verify(M, sh, A["tokens"], A["targets"], A["msgs"], C_W=A["cw"], cpu=True),
                    statement=A["st"])
    lay = trx.layout(rt)
    print(f"record A (once per shape) {time.time() - t0:.0f}s: {len(rt.alg.ops):,} algebra ops", flush=True)
    pl = big.plans(lay, rt.alg, A["msgs"])
    for name, p in (("A", A), ("B", B)):
        t0 = time.time()
        r = check(lay, rt.alg, p, p["label"], pl)
        print(f"proof {name} from the cached structure: failing assertions, constraints, unbalanced = {r} "
              f"({time.time() - t0:.0f}s)", flush=True)
        assert r == (0, [], 0), r
    r = check(lay, rt.alg, dict(B, st=A["st"]), A["label"], pl)
    print(f"proof B checked against A's statement: {r}")
    assert r != (0, [], 0)
    print("layer-1 witness of a second proof built from the cached structure and plans")


if __name__ == "__main__":
    main()
