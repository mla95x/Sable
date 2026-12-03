"""Real-shape writer check on the host: load a layer-1 cache (scripts.layer1_cached record), build the domains on the
host (no GPU), make the statement declaration, run writers.check (default, then ZK_FANOUT_EXACT for every memory tag).
  python realcheck.py PREFIX CACHE"""
import gc, os, resource, sys, time
import numpy as np
from scripts.layer1_cached import load_proof, AlgData, Stmt  # noqa: F401 (unpickling)
from zk.recur import big, cachefile, codeid, writers, trxchip as X
from zk.recur import stmtmap as SM

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

prefix, cache = sys.argv[1], sys.argv[2]
X.HOST[0] = True
d = load_proof(prefix)
t0 = time.time()
R = cachefile.load(cache)
codeid.check(R.get("codeid"), cache)
ap, plan = R["ap"], R["plan"]
print(f"load {time.time() - t0:.0f}s: {plan.N:,} permutations, {len(ap.D):,} algebra nodes, max node reads {ap.max_reads:,}, "
      f"peak RSS {rss():.0f} GiB", flush=True)
t0 = time.time()
doms = big.build_p2(plan, ap, d["msgs"], d["st"], d["stmt"], log=lambda m: print(m, flush=True))
print(f"build {time.time() - t0:.0f}s, {len(doms)} domains, {sum((1 << x.n) * len(x.cols) for x in doms) / 1e9:.2f}G cells, "
      f"peak RSS {rss():.0f} GiB", flush=True)
t0 = time.time()
nsel = [x.n for x in doms if x.name == "algsel"]
sm = SM.StatementMap(ap, plan, len(d["stmt"]), sel_n=nsel[0] if nsel else None, src_rl=big.RL, nseq=d["shape"][0])
sup = sm.support()
print(f"statement map {time.time() - t0:.0f}s", flush=True)
del R
gc.collect()
for exact in (False, True):
    writers.EXACT[0] = exact
    t0 = time.time()
    writers.check(doms, stmt=sup, log=lambda m: print(m, flush=True))
    print(f"writers.check (exact for every memory tag: {exact}) {time.time() - t0:.1f}s, peak RSS {rss():.0f} GiB",
          flush=True)
    print("STATS", {k: v for k, v in writers.STATS.items()}, flush=True)
