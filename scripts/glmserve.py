"""A long-running end-to-end prover for GLM-5.3-Flash at one shape (ZK_HASH=poseidon2): the main proof's ranks
(zk/glmdist.py: built, calibrated and their light layers exchanged once) and the recursion's per-shape data and
ranks (scripts/zkserve.py) stay up; each request, a token offset into the WikiText stream, is proved end to end:
the main proof, then layers 1 .. K (K zero knowledge), the main proof handed to the recursion in memory.

  ZK_HASH=poseidon2 python -m scripts.glmserve SPECJSON CACHE OUTROOT K OFFSET [OFFSET ...]

SPECJSON: a saved main proof's spec.json (scripts_glm_dist.py ZK_SAVE: kind, L, T, ngen, release); CACHE: the
layer-1 structure (scripts/glm_layer1_seg.py precompute's manifest).  The recursion's settings come from the
environment as for scripts/glm_outer.py (ZK_L1GPU, ZK_L1RANKS, ZK_L1DIST, ZK_OUTPREP, ZK_P2PREP, ...).
Memory: between proofs the main ranks drop their pinned pools (Rank.pools_release, ~96 GiB per rank at 16K) for
the recursion.  At 45 layers 16K the main prover alone holds ~1.33 TB (weights ~0.5 TB, pools ~0.8 TB; peak 1.4 TB)
and the recursion's kept data ~0.6 TB: over a 1.7 TB machine, so there scripts/mainserve.py and scripts/zkserve.py
alternate on batches instead.
Imports stay inside main(): the ranks' processes are spawned and import this module before choosing their card."""
import os
import sys
import time


def log(*a):
    print(*a, flush=True)


def main(specjson, cache, outroot, K, offsets, nw=8):
    import json
    os.environ.setdefault("ZK_WARM", "0")
    os.environ.setdefault("ZK_L1CKPT", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sp = json.load(open(specjson))
    spec = dict(kind=sp["kind"], L=sp["L"], T=sp["T"], ngen=sp["ngen"])
    from zk import glmdist as GD, glmrelease
    from zk.recur_glm import cachefile, layerdist, p2rec
    import scripts.outer_cached_glm as OC
    from scripts.glm_layer1 import statement, label_of, nseq_of_label
    from scripts_glm_ref import wiki_tokens
    cachefile.KEEP[0] = True
    layerdist.KEEP[0] = True
    gpus = list(range(nw))
    t0 = time.time()
    pool = GD.Pool(nw, spec, gpus)
    log(f"[glmserve] main ranks built {time.time() - t0:.0f}s")
    t0 = time.time()
    rel = glmrelease.load(sp["release"])
    R = cachefile.load(cache)                      # kept (cachefile.KEEP): the recursion's later loads are free
    order = R["order"]
    log(f"[glmserve] recursion data loaded {time.time() - t0:.0f}s")
    for off in offsets:
        t_all = time.time()
        toks = wiki_tokens(spec["T"], off)
        t0 = time.time()
        pool.all("pools_reserve")                    # (in the ranks' background; the proof's first take waits)
        proof, nbytes, tm, vmodel = GD.prove(spec, nw, gpus, log=log, pool=pool, toks=toks)
        t_main = time.time() - t0
        log(f"[glmserve] offset {off}: main proof {t_main:.0f}s, {nbytes / 2**20:.0f} MiB "
            f"{ {k: round(v, 1) for k, v in tm.items()} }")
        t0 = time.time()
        pool.all("pools_release")                    # ~0.8 TB of pinned host pools lent to the recursion
        tk, tg = vmodel["toks"].cpu(), vmodel["targets"].cpu()
        lab = label_of(rel, tk, tg)
        d = dict(msgs=p2rec.flatten(proof, order), st=statement(tk, tg), stmt=lab, shape=(nseq_of_label(lab),))
        del proof
        OC.load_proof = lambda prefix, d=d: d
        out = os.path.join(outroot, f"off{off}")
        load0 = cachefile.load
        try:
            OC.main("(in memory)", cache, out, K, True)
        finally:
            cachefile.load = load0
            from scripts.zkserve import release
            OC.load_proof = None                     # (its default argument held this proof's messages)
            del d
            release()
        t_rec = time.time() - t0
        log(f"[glmserve] offset {off}: recursion {t_rec:.0f}s; end to end {time.time() - t_all:.0f}s")
    pool.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]), [int(x) for x in a[4:]])
