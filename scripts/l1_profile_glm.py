"""Where the per-proof layer-1 build spends its time (measurement only).  Replicates big.build_p2 (host
columns, memory-mapped column store) and profiles each stage with cProfile.

  ZK_HASH=poseidon2 python -m scripts.l1_profile_glm PREFIX CACHE STORE OUTDIR"""
import cProfile
import gc
import io
import os
import pstats
import shutil
import sys
import time


def main(prefix, cache, store, outdir):
    import __main__
    from scripts import layer1_cached_glm as lc
    for k, v in vars(lc).items():
        if isinstance(v, type) and v.__module__ == lc.__name__:
            setattr(__main__, k, v)
    from zk.recur_glm import cachefile, big, p2chip as PC, algchip as AC, trxchip as T
    os.makedirs(outdir, exist_ok=True)
    d = lc.load_proof(prefix)
    R = cachefile.load(cache)
    plan, ap = R["plan"], R["ap"]
    msgs, st, label = d["msgs"], d["st"], d["stmt"]
    shutil.rmtree(store, ignore_errors=True)
    os.makedirs(store)
    T.HOST[0], T.STORE[0] = True, store
    gc.freeze()
    res = {}

    def stage(name, f):
        pr = cProfile.Profile()
        t = time.time()
        pr.enable()
        out = f()
        pr.disable()
        res[name] = time.time() - t
        pr.dump_stats(os.path.join(outdir, f"{name}.prof"))
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25)
        open(os.path.join(outdir, f"{name}.txt"), "w").write(s.getvalue())
        print(f"{name}: {res[name]:.1f}s", flush=True)
        return out
    W = stage("p2_witness", lambda: PC.witness(plan, msgs, label))
    draws, qs = W["draws"], W["qs"]
    doms = stage("p2_domains", lambda: [x for dd in PC.domains(plan, W, label) for x in big.split(dd, big.RL)])
    del W
    gc.collect()
    V, bad = stage("node_values", lambda: AC.node_values(ap, msgs, draws, qs, st))
    WA = stage("alg_witness", lambda: AC.witness(ap, V, draws, statement=st))
    del V
    gc.collect()
    doms += stage("alg_domains", lambda: [x for dd in AC.domains(ap, WA, statement=st) for x in big.split(dd, big.RL)])
    print("total", round(sum(res.values()), 1), {k: round(v, 1) for k, v in res.items()}, flush=True)
    T.HOST[0], T.STORE[0] = False, None
    shutil.rmtree(store, ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
