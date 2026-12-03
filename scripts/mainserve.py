"""A long-running main prover for GLM-5.3-Flash (zk/glmdist.py): the ranks are built, calibrated and their light
layers exchanged once; each request, a token offset into the WikiText stream, is proved and saved for the
recursion (as scripts_glm_dist.py ZK_SAVE: OUTROOT/offN/{proof, vmodel.pt, spec.json}), then the next.

On one 1.7 TB machine the main prover (peak ~1.1 TB at 45 layers 16K) and the recursion service (~0.6 TB kept,
~0.9 TB peak) do not fit together: a batch of main proofs runs here, then scripts/zkserve.py proves the batch.

  ZK_HASH=poseidon2 python -m scripts.mainserve SPECJSON OUTROOT OFFSET [OFFSET ...]
  (a spec with B > 1: B consecutive windows of T tokens from each offset)

SPECJSON: a saved main proof's spec.json (its kind, L, T, ngen and model release; its C_T is the model's).
Imports stay inside main(): the ranks are spawned and import this module before choosing their card."""
import json
import os
import sys
import time


def main(specjson, outroot, offsets, nw=8):
    gpus = list(range(nw))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])    # rank 0 here (the others set theirs)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sp = json.load(open(specjson))
    spec = dict(kind=sp["kind"], L=sp["L"], T=sp["T"], ngen=sp["ngen"])
    B = int(sp.get("B", 1))                               # B sequences of T tokens (a multi-sequence spec)
    if B > 1:
        spec["B"] = B
    import torch
    from zk import glmdist as GD, proofio
    from scripts_glm_ref import wiki_tokens
    t0 = time.time()
    pool = GD.Pool(nw, spec, gpus)
    print(f"[mainserve] ranks built {time.time() - t0:.0f}s", flush=True)
    try:
        for off in offsets:
            # B sequences: consecutive windows from off, as glmdist.Rank (ZK_TOK_OFFSET) takes them
            seqs = [wiki_tokens(spec["T"], off + b * spec["T"]) for b in range(B)]
            assert all(len(x) == spec["T"] for x in seqs), f"offset {off}: the stream ends there"
            toks = seqs[0] if B == 1 else torch.stack(seqs)
            t0 = time.time()
            proof, nbytes, tm, vmodel = GD.prove(spec, nw, gpus, pool=pool, toks=toks)
            dt = time.time() - t0
            print(f"[mainserve] offset {off}: {dt:.0f}s, {nbytes / 2**20:.0f} MiB "
                  f"{ {k: round(v, 1) for k, v in tm.items()} }", flush=True)
            out = os.path.join(outroot, f"off{off}")
            os.makedirs(out, exist_ok=True)
            open(os.path.join(out, "proof.tmp"), "wb").write(proofio.dump_proof(proof))
            os.replace(os.path.join(out, "proof.tmp"), os.path.join(out, "proof"))
            torch.save({"toks": vmodel["toks"].cpu(), "targets": vmodel["targets"].cpu()}, os.path.join(out, "vmodel.pt"))
            json.dump(dict(spec, release=sp["release"], vmodel=os.path.join(out, "vmodel.pt"), C_T=sp["C_T"]),
                      open(os.path.join(out, "spec.json"), "w"))
            del proof
    finally:
        pool.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], [int(x) for x in a[2:]])
