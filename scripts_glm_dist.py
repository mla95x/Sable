"""Distributed GLM-5.3-Flash proof on several cards (zk/glmdist.py), verified on one card.

usage: python scripts_glm_dist.py {tiny|real} L T ngen NGPU [verify]
(tiny: the 4-layer random model, L ignored; real: the first L checkpoint layers or a list such as 0,3;
ZK_GPUS=4,5,6,7 picks the cards; ZK_B=4: four sequences of T tokens (one statement, a client each); ZK_SAVE=DIR with verify: the proof, its statement and the verifier's
public inputs for the recursive verifier, scripts/glm_layer1.py: DIR/proof, DIR/vmodel.pt, DIR/spec.json)"""
import os
import sys
import time

if __name__ == "__main__":
    kind, L, T, ngen, nw = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    do_verify = len(sys.argv) > 6 and sys.argv[6] == "verify"
    gpus = [int(g) for g in os.environ.get("ZK_GPUS", ",".join(str(i) for i in range(nw))).split(",")][:nw]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from zk import glmdist as GD
    spec = dict(kind=kind, L=L, T=T, ngen=ngen)
    if int(os.environ.get("ZK_B", "1")) > 1:      # ZK_B sequences of T tokens each (ngen generated per sequence)
        spec["B"] = int(os.environ["ZK_B"])
    t0 = time.time()
    proof, nbytes, tm, vmodel = GD.prove(spec, nw, gpus)
    print(f"{kind} T={T} on {nw} cards {gpus}: prove {time.time() - t0:.1f}s, proof {nbytes / 2**20:.1f} MiB",
          {k: round(v, 1) for k, v in tm.items()}, flush=True)
    kw = {}
    if vmodel is not None:
        # the model release (zk/glmrelease.py); here this run plays the model publisher, a deployed verifier
        # loads the publisher's file and checks its SHA-256
        from zk import glmrelease
        # one release per hash: C_W (the weight units' Merkle caps) depends on it
        path = os.path.join(GD.cal_dir(spec), f"release_{os.environ.get('ZK_HASH', 'blake3')}.npz")
        dg = glmrelease.save(glmrelease.from_vmodel(vmodel, spec), path)
        print(f"model release {path} sha256 {dg}", flush=True)
        kw = dict(vmodel=vmodel, release=path, release_digest=dg)
    save = os.environ.get("ZK_SAVE")
    tabd = []
    if save and do_verify:
        from zk import glmproof as GP
        td = GP.GLMProof.tab_digest
        GP.GLMProof.tab_digest = lambda self: tabd.append(td(self)) or tabd[-1]
    if do_verify:
        t0 = time.time()
        ok = GD.verify(spec, proof, **kw)
        print(f"verify {'ok' if ok else 'FAILED'} {time.time() - t0:.1f}s", flush=True)
        try:
            GD.verify(spec, proof, tamper=True, **kw)
        except Exception as e:      # noqa: BLE001
            print("tampered target rejected:", type(e).__name__, str(e)[:100], flush=True)
        else:
            raise SystemExit("tampered target accepted")
    if save and do_verify and ok:
        import json
        import torch
        from zk import proofio
        os.makedirs(save, exist_ok=True)
        open(os.path.join(save, "proof"), "wb").write(proofio.dump_proof(proof))
        torch.save({"toks": vmodel["toks"].cpu(), "targets": vmodel["targets"].cpu()}, os.path.join(save, "vmodel.pt"))
        json.dump(dict(spec, release=kw["release"], vmodel=os.path.join(save, "vmodel.pt"), C_T=tabd[0].hex()),
                  open(os.path.join(save, "spec.json"), "w"))
        print(f"saved to {save}", flush=True)
