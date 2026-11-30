"""Full-scale check of the GPU layer-1 node values (ZK_L1GPU) against the host core, on a saved main proof
and its layer-1 cache: identical values (n, 8) and failing assertions, with both timings.

  ZK_HASH=poseidon2 python -m scripts.l1_gpucheck_glm PREFIX CACHE"""
import sys
import time
import numpy as np


def main(prefix, cache):
    import __main__
    from scripts import layer1_cached_glm as lc
    for k, v in vars(lc).items():
        if isinstance(v, type) and v.__module__ == lc.__name__:
            setattr(__main__, k, v)
    from zk.recur_glm import cachefile, p2chip as PC, alg
    from zk.recur_glm.dagdev import evaluate_gpu
    d = lc.load_proof(prefix)
    t = time.time()
    R = cachefile.load(cache)
    print(f"load {time.time() - t:.0f}s", flush=True)
    plan, ap = R["plan"], R["ap"]
    t = time.time()
    W = PC.witness(plan, d["msgs"], d["stmt"])
    print(f"Poseidon2 witness {time.time() - t:.0f}s", flush=True)
    draws, qs = W["draws"], W["qs"]
    del W
    t = time.time()
    alg._dag_arrays(ap.g)
    print(f"DAG arrays (per shape, cached on g) {time.time() - t:.1f}s", flush=True)
    t = time.time()
    kind, Dn, a, b, sc, val, asr = alg.eval_inputs(ap.g, d["msgs"], draws, qs, d["st"])
    print(f"per-proof inputs (constants + sources) {time.time() - t:.1f}s", flush=True)
    from zk import vcore
    t = time.time()
    vcore.eval_dag(kind, Dn, a, b, sc, val)
    print(f"host core DAG evaluation alone {time.time() - t:.1f}s", flush=True)
    del kind, Dn, a, b, sc, val, asr
    t = time.time()
    Vg, bg = evaluate_gpu(ap.g, d["msgs"], draws, qs, d["st"], log=print)
    print(f"GPU node values {time.time() - t:.1f}s ({len(Vg)} nodes)", flush=True)
    t = time.time()
    Vh, bh = alg.evaluate_fast(ap.g, d["msgs"], draws, qs, d["st"])
    print(f"host node values {time.time() - t:.1f}s", flush=True)
    t = time.time()
    same = np.array_equal(Vh.astype(np.uint32), Vg)
    nd = 0 if same else int((Vh.astype(np.uint32) != Vg).any(axis=1).sum())
    print(f"identical: {same} ({nd} differing nodes); failing assertions host {len(bh)} gpu {len(bg)} "
          f"equal {bh == bg} (compare {time.time() - t:.0f}s)", flush=True)
    assert same and bh == bg


if __name__ == "__main__":
    main(*sys.argv[1:])
