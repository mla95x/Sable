"""Verify saved main proofs (scripts_glm_dist.py ZK_SAVE / scripts/mainserve.py: DIR/{proof, vmodel.pt, spec.json}).

  ZK_HASH=poseidon2 python -m scripts.verify_saved DIR [DIR ...]"""
import json
import os
import sys
import time

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch
    from zk import glmdist as GD, proofio
    for d in sys.argv[1:]:
        sp = json.load(open(os.path.join(d, "spec.json")))
        spec = dict(kind=sp["kind"], L=sp["L"], T=sp["T"], ngen=sp["ngen"])
        proof = proofio.load_proof(open(os.path.join(d, "proof"), "rb").read())
        vm = torch.load(os.path.join(d, "vmodel.pt"))
        t0 = time.time()
        ok = GD.verify(spec, proof, vmodel=vm, release=sp["release"])
        print(f"{d}: verify {'ok' if ok else 'FAILED'} {time.time() - t0:.0f}s toks[:4] {vm['toks'][:4].tolist()}", flush=True)
