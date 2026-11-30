"""Where the prepared GPU layer-1 build (big._build_prep with ZK_L1GPU, ZK_L1PREP) spends its time: each stage
under cProfile, twice (the second, warm, is printed in full).
  ZK_HASH=poseidon2 ZK_L1GPU=1 ZK_L1PREP=DIR python -m scripts.l1gpu_profile_glm PREFIX CACHE"""
import cProfile
import gc
import io
import os
import pstats
import sys
import time


def main(prefix, cache):
    import __main__
    from scripts import layer1_cached_glm as lc
    for k, v in vars(lc).items():
        if isinstance(v, type) and v.__module__ == lc.__name__:
            setattr(__main__, k, v)
    import cupy as cp
    from zk.recur_glm import cachefile, big, p2chip as PC, algchip as AC, trxchip as T, l1prep
    from zk.recur_glm.dagdev import evaluate_prep
    d = lc.load_proof(prefix)
    R = cachefile.load(cache)
    plan, ap = R["plan"], R["ap"]
    msgs, st, label = d["msgs"], d["st"], d["stmt"]
    PREP = os.environ["ZK_L1PREP"]
    T.HOST[0] = True
    PC.PREP[0] = os.path.join(PREP, "p2")
    gc.freeze()
    for rep in range(2):
        res = {}

        def stage(name, f):
            pr = cProfile.Profile()
            cp.cuda.Device().synchronize()
            t = time.time()
            pr.enable()
            r = f()
            cp.cuda.Device().synchronize()
            pr.disable()
            dt = time.time() - t
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14)
            res[name] = (dt, s.getvalue())
            print(f"rep {rep} {name:12s} {dt:6.2f}s", flush=True)
            return r
        W = stage("poseidon2", lambda: PC.witness(plan, msgs, label))
        V, bad = stage("nodevalues", lambda: evaluate_prep(ap.g, PREP, msgs, W["draws"], W["qs"], st, log=print))
        WA = stage("algebra", lambda: AC.witness_gpu(ap, V, W["draws"], statement=st))
        doms = stage("assemble", lambda: [x for dd in l1prep.assemble(plan, ap, W, WA, label, st, PREP) for x in big.split(dd)])
        del W, V, WA, doms
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    for k, (dt, txt) in res.items():
        print(f"===== {k} {dt:.2f}s")
        lines = txt.splitlines()
        i = next(j for j, l in enumerate(lines) if "tottime" in l)
        print("\n".join(lines[i:i + 15]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
