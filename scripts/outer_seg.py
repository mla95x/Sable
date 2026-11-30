"""Layer 2's circuit (the recorded verifier of layer 1) recorded in segments (zk/recur/segrec.py: groups of
layer 1's domains and of its opened units) by parallel workers, merged and saved as scripts/outer_cached_glm.py's
per-shape plans (ZK_OUTER_CACHE/layer2.plans).  Resumable: a worker whose segment file exists is skipped.

  python -m scripts.outer_seg workers OUT DIR NW          run the NW workers (cards in turn)
  python -m scripts.outer_seg worker OUT DIR NW W         one worker (W = 0: the transcript's prefix and tail)
  python -m scripts.outer_seg merge OUT DIR NW PLANS      merge the segments, plans, save PLANS

OUT: an outer_cached output directory holding layer 1's checkpoint (layer1.pkl, layer1.proof)."""
import os
import pickle
import subprocess
import sys
import time
import numpy as np
from zk import proofio
from zk.field import P
import zk.transcript as T
from zk.recur_glm import layer, outer, alg, segrec, cachefile, codeid
from scripts.layer1_cached_glm import log, rss, peak, AlgData, Stmt  # noqa: F401 (unpickling)

NGROUP = lambda nw: int(os.environ.get("ZK_NDOM", str(max(nw - 1, 1))))


def assign(nw):
    """Worker w >= 1: domain groups and finish groups in turn (worker 0: the prefix, the tail, the fold checks)."""
    out = [[] for _ in range(nw)]
    for g in range(NGROUP(nw)):
        out[1 + g % (nw - 1)].append(b"dom:%d" % g)
        out[1 + g % (nw - 1)].append(b"finish:%d" % g)
    return out


def worker(out_dir, d, nw, w):
    codeid.guard_dir(d, f"the layer-2 segment directory {d}")
    path = os.path.join(d, f"seg{w}.pkl")
    if os.path.exists(path):
        log(f"segment {w}: done")
        return
    C = pickle.load(open(os.path.join(out_dir, "layer1.pkl"), "rb"))
    rk = C.get("ranks", 1)
    b = open(os.path.join(out_dir, "layer1.proof"), "rb").read()
    msgs = proofio.load_proof(b) if rk > 1 else proofio.loads(b)
    from zk.fe import fe
    X = []

    def run():
        # the label layer 1 was proved under (scripts/outer_cached_glm.py; parameters bound)
        res = layer.verify(T.Transcript(layer.label(b"layer1", ranks=rk), 4, msgs=msgs), C["vdoms"], C["vk"],
                           C["spec"], pub=True, defer=True, aux=True, ranks=rk)
        vals, _ = outer._outputs(fe(4), res, C["smap"].check, None)
        alg.publish(vals)
        X.append(np.array([[int(x) % P for x in v] for v in vals], dtype=np.int64))
    t0 = time.time()
    seg = segrec.record(run, assign(nw)[w] if w else [], w == 0, ndom=NGROUP(nw), nfin=NGROUP(nw))
    if w == 0:
        assert X, "segment 0 did not reach the end of the verifier"
        seg["X"] = X[0]
    log(f"segment {w}: {time.time() - t0:.0f}s, {len(seg.get('k', ())):,} ops, {seg['ins'].shape[0]:,} "
        f"permutations, RSS {rss():.0f} GiB")
    cachefile.save(seg, path + ".tmp")
    for e in ("", ".bufs"):
        if os.path.exists(path + ".tmp" + e):
            os.replace(path + ".tmp" + e, path + e)


def workers(out_dir, d, nw):
    codeid.guard_dir(d, f"the layer-2 segment directory {d}")
    ngpu = int(os.environ.get("ZK_NGPU", "8"))
    ps = []
    for w in range(nw):
        if os.path.exists(os.path.join(d, f"seg{w}.pkl")):
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w % ngpu))
        ps.append(subprocess.Popen([sys.executable, "-m", "scripts.outer_seg", "worker", out_dir, d, str(nw), str(w)],
                                   env=env, stdout=open(os.path.join(d, f"seg{w}.log"), "a"), stderr=subprocess.STDOUT))
    bad = [p.args[-1] for p in ps if p.wait() != 0]
    if bad:
        raise SystemExit(f"workers failed: {bad}")


def merge(out_dir, d, nw, plans_path):
    t0 = time.time()
    codeid.guard_dir(d, f"the layer-2 segment directory {d}")
    segs = [cachefile.load(os.path.join(d, f"seg{w}.pkl")) for w in range(nw)]
    X = segs[0]["X"]
    rt, g = segrec.merge(segs, log=log)
    del segs
    log(f"merge {time.time() - t0:.0f}s, RSS {rss():.0f} GiB")
    t0 = time.time()
    plan, ap = outer.plans(rt, X)
    plan.precompute()
    ap.precompute()
    log(f"plans {time.time() - t0:.0f}s: {plan.N:,} permutations, {len(g.ops):,} algebra ops, peak RSS {peak():.0f} GiB")
    os.makedirs(os.path.dirname(plans_path) or ".", exist_ok=True)
    cachefile.save(dict(plan=plan, ap=ap, codeid=codeid.code_id()), plans_path + ".tmp")
    for e in ("", ".bufs"):
        if os.path.exists(plans_path + ".tmp" + e):
            os.replace(plans_path + ".tmp" + e, plans_path + e)
    log(f"saved {plans_path}")


if __name__ == "__main__":
    m, a = sys.argv[1], sys.argv[2:]
    if m == "workers":
        workers(a[0], a[1], int(a[2]))
    elif m == "worker":
        worker(a[0], a[1], int(a[2]), int(a[3]))
    elif m == "merge":
        merge(a[0], a[1], int(a[2]), a[3])
    else:
        raise SystemExit(__doc__)
