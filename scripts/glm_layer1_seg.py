"""Layer 1 of a GLM Poseidon2 proof recorded in segments (zk/recur/segrec.py): parallel workers, each recording
part of the verifier and saving it, then one merge into the cache scripts/glm_layer1.py prove and
scripts/glm_outer.py read.  Resumable: a worker whose segment file exists is skipped.

  python -m scripts.glm_layer1_seg workers SPEC PROOF DIR NW     run the NW workers (in parallel, the cards in turn)
  python -m scripts.glm_layer1_seg worker SPEC PROOF DIR NW W    one worker (W = 0: the main transcript)
  python -m scripts.glm_layer1_seg merge SPEC PROOF DIR NW CACHE merge the segments, plans, save CACHE
  python -m scripts.glm_layer1_seg chain SPEC PROOF DIR NW CACHE OUT K [zk]
        merge, plans and layer 1 in memory (the structure is not saved: only CACHE's statement, label and
        message order, and the layer-1 checkpoint in OUT), then the outer layers (scripts/glm_outer.py); a
        restart before the checkpoint merges again

SPEC as scripts/glm_layer1.py (tiny, tiny:SEED, or a spec.json)."""
import os
import subprocess
import sys
import time
import numpy as np
from zk import proofio, ext, glmrelease
from zk.recur_glm import segrec, cachefile, codeid
from scripts.glm_layer1 import inputs, verifier, statement, log, rss, peak
from scripts.layer1_cached_glm import AlgData


def fork_labels(n):
    """The GLM verifier's forks in its order (glmproof.GLMProof.run) for n layers, with weights."""
    out = [(b"fin", 1)]
    for l in range(n - 1, -1, -1):
        out += [(b"L%d" % l, 10), (b"M%d" % l, 1)]
    return out + [(b"emb", 2), (b"tab", 2)]


NFIN = lambda nw: int(os.environ.get("ZK_NFIN", str(max(nw - 1, 0))))   # groups of the finish's opened units


def assign(n, nw):
    """Worker w >= 1 gets a contiguous run of forks of about equal weight and finish groups in turn (the
    commitment's query checks of the opened units, segrec.Policy.unit; worker 0 keeps the rest of the main)."""
    fl = fork_labels(n)
    tot = sum(x for _, x in fl)
    out, cur, acc = [[] for _ in range(nw)], 1, 0
    for lb, x in fl:
        if cur < nw - 1 and acc >= tot * cur / (nw - 1):
            cur += 1
        out[cur].append(lb)
        acc += x
    for g in range(NFIN(nw) if nw > 1 else 0):
        out[1 + g % (nw - 1)].append(b"finish:%d" % g)
    return out


def _release(spec_arg):
    _, rel, *_ = inputs(spec_arg) if spec_arg.startswith("tiny") else (None, glmrelease.load(
        __import__("json").load(open(spec_arg))["release"]))
    return rel


def nlayers(spec_arg):
    return len(_release(spec_arg)["layers"])


def parts(d, w, n):
    """Worker w's segment files: seg<w>.pkl, or one part per region it owns (seg<w>_<j>.pkl, ZK_PARTS=1)."""
    whole = os.path.join(d, f"seg{w}.pkl")
    if os.path.exists(whole) or w == 0:
        return [whole]
    return [os.path.join(d, f"seg{w}_{j}.pkl") for j in range(n)]


def worker(spec_arg, proof_path, d, nw, w, j=None):
    codeid.guard_dir(d, f"the layer-1 segment directory {d}")    # segments of other code are never merged
    out = os.path.join(d, f"seg{w}.pkl" if j is None else f"seg{w}_{j}.pkl")
    if os.path.exists(out):
        log(f"segment {w}: done")
        return
    proof = proofio.load_proof(open(proof_path, "rb").read())
    spec, rel, C_T, toks, targets = inputs(spec_arg)
    own = assign(len(rel["layers"]), nw)[w] if w else []
    if j is not None:
        own = [own[j]]
    st = statement(toks, targets)
    ext.CPU[0] = True
    t0 = time.time()
    seg = segrec.record(verifier(spec, rel, C_T, toks, targets, proof, pin=True), own, w == 0, statement=st,
                        nfin=NFIN(nw) if nw > 1 else 0)
    log(f"segment {w} ({len(own)} forks{', main' if w == 0 else ''}): {time.time() - t0:.0f}s, "
        f"{len(seg.get('k', ())):,} ops, {seg['ins'].shape[0]:,} permutations, RSS {rss():.0f} GiB")
    cachefile.save(seg, out + ".tmp")
    for ext_ in ("", ".bufs"):
        if os.path.exists(out + ".tmp" + ext_):
            os.replace(out + ".tmp" + ext_, out + ext_)


def workers(spec_arg, proof_path, d, nw):
    """ZK_PARTS=1: a worker not done runs as one process per region it owns (short jobs: each part saved as it
    finishes), at most ZK_PAR at a time."""
    codeid.guard_dir(d, f"the layer-1 segment directory {d}")    # stamped before the first segment
    ngpu = int(os.environ.get("ZK_NGPU", "8"))
    split = os.environ.get("ZK_PARTS") == "1"
    A = assign(nlayers(spec_arg), nw) if split else None
    jobs = []
    for w in range(nw):
        if os.path.exists(os.path.join(d, f"seg{w}.pkl")):
            continue
        if split and w:
            jobs += [(w, j) for j in range(len(A[w])) if not os.path.exists(os.path.join(d, f"seg{w}_{j}.pkl"))]
        else:
            jobs.append((w, None))
    jobs.sort(key=lambda x: x[0] != 0)          # the main segment first
    par = int(os.environ.get("ZK_PAR", "1000"))
    run, bad, k = [], [], 0
    while jobs or run:
        while jobs and len(run) < par:
            w, j = jobs.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k % ngpu))
            k += 1
            a = [str(nw), str(w)] + ([] if j is None else [str(j)])
            nm = f"seg{w}" + ("" if j is None else f"_{j}")
            run.append(subprocess.Popen([sys.executable, "-m", "scripts.glm_layer1_seg", "worker", spec_arg, proof_path,
                                         d] + a, env=env, stdout=open(os.path.join(d, nm + ".log"), "a"),
                                        stderr=subprocess.STDOUT))
        time.sleep(5)
        for p in [p for p in run if p.poll() is not None]:
            run.remove(p)
            if p.returncode != 0:
                bad.append(p.args[-2:])
    if bad:
        raise SystemExit(f"workers failed: {bad}")


def prefetch(files, nthreads=16):
    """Read files into the page cache in parallel: merge() reads the memory-mapped segments out of order, at a
    fraction of the disk's sequential rate."""
    from concurrent.futures import ThreadPoolExecutor

    def rd(f):
        buf = bytearray(64 << 20)
        with open(f, "rb", buffering=0) as fh:
            while fh.readinto(buf):
                pass
    with ThreadPoolExecutor(nthreads) as ex:
        list(ex.map(rd, sorted(files, key=lambda f: -os.path.getsize(f))))


def write_consts(g, cache):
    """For scripts/l1_unresolved_compare.py: the random constants merge left (CACHE.unresolved.json) and every
    constant of the merged recording with its count (CACHE.consts.json: small values too; a value of the recorded
    proof kept as a constant, e.g. a zero of a plain copy, changes these counts between two proofs)."""
    import json
    with open(cache + ".unresolved.json", "w") as fh:
        json.dump(sorted([list(k), int(n)] for k, n in g.unresolved.items()), fh)
    kind, Dn, A_, _, _ = g.ops.arrays()
    from zk.recur_glm import alg
    ci = np.flatnonzero(kind == alg._KIND["const"])
    rows = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8)[A_[ci]]
    rows = np.where(np.arange(8)[None, :] < Dn[ci][:, None], rows, 0)
    u, n = np.unique(np.concatenate([Dn[ci][:, None].astype(np.int64), rows], axis=1), axis=0, return_counts=True)
    with open(cache + ".consts.json", "w") as fh:
        json.dump([[list(map(int, r)), int(c)] for r, c in zip(u, n)], fh)
    log(f"constants: {len(ci):,} ({len(u):,} distinct (D, value))")


def merge(spec_arg, proof_path, d, nw, cache, save=True):
    from zk.recur_glm import algchip as AC, p2chip as PC
    t0 = time.time()
    codeid.guard_dir(d, f"the layer-1 segment directory {d}")    # (also covers merged.rec)
    mrec = os.path.join(d, "merged.rec")        # ZK_KEEP_MERGED=1: the merged recording saved, segments removed
    if os.path.exists(mrec):
        M = cachefile.load(mrec)
        rt, g = M["rt"], M["g"]
        del M
        log(f"merged recording loaded {time.time() - t0:.0f}s, RSS {rss():.0f} GiB")
    else:
        A = assign(nlayers(spec_arg), nw)
        files = [f for w in range(nw) for f in parts(d, w, len(A[w]))]
        prefetch([f + e for f in files for e in ("", ".bufs")])
        log(f"prefetch {time.time() - t0:.0f}s")
        segs = [cachefile.load(f) for f in files]
        log(f"load {time.time() - t0:.0f}s, RSS {rss():.0f} GiB")
        t0 = time.time()
        rt, g = segrec.merge(segs, log=log)
        del segs
        log(f"merge {time.time() - t0:.0f}s, RSS {rss():.0f} GiB")
        if os.environ.get("ZK_KEEP_MERGED") == "1":
            t0 = time.time()
            cachefile.save(dict(rt=rt, g=g), mrec + ".tmp")
            for e in (".bufs", ""):
                os.replace(mrec + ".tmp" + e, mrec + e)
            import glob
            for f in glob.glob(os.path.join(d, "seg*.pkl")) + glob.glob(os.path.join(d, "seg*.pkl.bufs")):
                os.remove(f)
            log(f"merged recording saved {time.time() - t0:.0f}s, "
                f"{(os.path.getsize(mrec) + os.path.getsize(mrec + '.bufs')) / 2**30:.1f} GiB; segments removed")
            rt, g = (lambda M: (M["rt"], M["g"]))(cachefile.load(mrec))   # memory-mapped: the copies freed
    if save:
        write_consts(g, cache)
        if os.environ.get("ZK_CONSTS_ONLY") == "1":   # a second recording only compared: no plans, no cache
            return None
    st = rt.statement
    ad = AlgData(g, st)
    t0 = time.time()
    rt.vocab = int(glmrelease.config(_release(spec_arg)).V)   # layer 2 bounds the statement's tokens by it (stmtmap)
    ap = AC.APlan(ad, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    if os.environ.get("ZK_PRECOMPUTE", "1") == "1":   # 0: the memos are filled by the first build instead
        plan.precompute()
        ap.precompute()
    log(f"plans {time.time() - t0:.0f}s: {plan.N:,} permutations, {len(g.ops):,} algebra ops, peak RSS {peak():.0f} GiB")
    R = dict(p2=True, plan=plan, g=ad, ap=ap, statement=st, order=list(rt.sh.order), label=rt.label,
             audit=None, sites=None, unresolved=len(g.unresolved), codeid=codeid.code_id())
    if not save:
        return R
    cachefile.save(R, cache + ".tmp")
    for e in (".bufs", ""):
        os.replace(cache + ".tmp" + e, cache + e)
    log(f"saved {(os.path.getsize(cache) + os.path.getsize(cache + '.bufs')) / 2**30:.2f} GiB")


def precompute(cache, out):
    """The plans' memos (Plan.precompute, APlan.precompute) filled and the structure saved as OUT: a stage of
    its own, so the layer-1 build fits a VM window."""
    if os.path.exists(out):
        return log("precompute: done")
    t0 = time.time()
    arr = cache + ".arr"                       # a converted copy (checkpoint) of a structure saved before arrdict
    R = cachefile.load(arr if os.path.exists(arr) else cache)
    log(f"load {time.time() - t0:.0f}s, RSS {rss():.0f} GiB")
    t0 = time.time()
    from zk.recur_glm.arrdict import ArrDict
    if not isinstance(R["ap"].mval, ArrDict):     # its reads as arrays
        R["ap"].mval = R["plan"].mval = ArrDict.of(R["ap"].mval)
        log(f"mval as arrays {time.time() - t0:.0f}s ({len(R['ap'].mval):,} entries)")
        cachefile.save(R, arr + ".tmp")
        for e in (".bufs", ""):
            os.replace(arr + ".tmp" + e, arr + e)
        log(f"converted structure saved {time.time() - t0:.0f}s")
        t0 = time.time()
    # each step's memos saved as a file of its own (VM windows of minutes): OUT is a manifest naming the
    # structure and the memo files (cachefile.load applies them)
    md = out + ".memo"
    codeid.check(R.get("codeid"), f"the layer-1 structure {cache}")
    codeid.guard_dir(md, f"the precomputed memos {md}")
    plan, ap = R["plan"], R["ap"]
    from zk.recur_glm import algchip as AC
    from zk.recur_glm.alg import _dag_arrays

    def step(name, fn, get):
        f = os.path.join(md, name)
        if os.path.exists(f):
            return name
        t = time.time()
        fn()
        cachefile.save(dict(v=get()), f + ".tmp", compress=True)
        for e in (".bufs", ""):
            os.replace(f + ".tmp" + e, f + e)
        log(f"precompute {name} {time.time() - t:.0f}s")
        return name
    names = [step("plan", plan.precompute, lambda: dict(plan.__dict__.get("_memo", {})))]
    names.append(step("dag", lambda: _dag_arrays(ap.g), lambda: ap.g._arr))
    # every narrowed public column saved as it is made (a domain's columns take up to ~15 min at 45 layers)
    import glob
    import hashlib
    for f in glob.glob(os.path.join(md, "col_*")):
        if not f.endswith(".bufs") and not f.endswith(".tmp"):
            c = cachefile.load(f)
            ap.__dict__.setdefault("_memo", {})[c["k"]] = c["v"]
    base_memo = type(ap).memo

    def memo_saved(key, fn):
        m = ap.__dict__.setdefault("_memo", {})
        if key in m or not (isinstance(key, tuple) and key[0] == "pub"):
            return base_memo(ap, key, fn)
        v = fn()
        m[key] = v
        f = os.path.join(md, "col_" + hashlib.sha1(repr(key).encode()).hexdigest()[:16])
        cachefile.save(dict(k=key, v=v), f + ".tmp", compress=True)
        for e in (".bufs", ""):
            os.replace(f + ".tmp" + e, f + e)
        return v
    ap.memo = memo_saved
    sizes = {AC.lin_domain: len(ap.lin), AC.mul4_domain: len(ap.mul4), AC.mul8_domain: len(ap.mul8),
             AC.bmul_domain: len(AC._bmul_rows(ap)), AC.inv_domain: len(ap.inv), AC.src_domain: len(ap.src)}
    st = getattr(getattr(ap.g, "rt", None), "statement", None)
    for dom, n in sizes.items():
        def run(dom=dom, n=n):
            if os.path.exists(os.path.join(md, "dag")) and not hasattr(ap.g, "_arr"):
                ap.g._arr = cachefile.load(os.path.join(md, "dag"))["v"]
            before = set(ap.__dict__.get("_memo", {}))
            h = AC.T.HOST[0]
            AC.T.HOST[0] = True
            try:
                z = np.zeros(AC._size(n), dtype=np.uint8).view(AC.T.Reduced)
                dom(ap, AC._Zeros(z), **(dict(statement=st) if dom is AC.src_domain else {}))
            finally:
                AC.T.HOST[0] = h
            for k in ("lin_pub", "src_pub"):
                ap._memo.pop(k, None)
            run.new = {}                     # (its columns are in the col_ files)
        names.append(step("ap_" + dom.__name__, run, lambda: run.new))
    del ap.memo
    names += sorted(os.path.basename(f) for f in glob.glob(os.path.join(md, "col_*"))
                    if not f.endswith(".bufs") and not f.endswith(".tmp"))
    cachefile.save(dict(__base__=os.path.realpath(arr if os.path.exists(arr) else cache),
                        __memos__=[os.path.realpath(os.path.join(md, n)) for n in names]), out + ".tmp", compress=False)
    for e in (".bufs", ""):
        if os.path.exists(out + ".tmp" + e):
            os.replace(out + ".tmp" + e, out + e)
    log(f"precompute done {time.time() - t0:.0f}s, peak RSS {peak():.0f} GiB")


def chain(spec_arg, proof_path, d, nw, cache, out, K, zk):
    import scripts.glm_outer as GO
    if not os.path.exists(os.path.join(out, "layer1.pkl")):
        R = merge(spec_arg, proof_path, d, nw, cache, save=False)
        cachefile.save({k: R[k] for k in ("p2", "statement", "order", "label", "codeid")}, cache)   # small: no structure
        load, held, n = cachefile.load, [R], [0]
        del R

        def mem_load(p, *a, **k):          # glm_outer's load, then outer_cached's layer 1: then released
            if os.path.realpath(p) != os.path.realpath(cache) or not held:
                return load(p, *a, **k)
            n[0] += 1
            return held[0] if n[0] < 2 else held.pop()
        cachefile.load = mem_load
    else:
        log("layer 1: checkpoint present, the outer layers only")
    return GO.main(proof_path, cache, out, K, zk)


if __name__ == "__main__":
    m, a = sys.argv[1], sys.argv[2:]
    if m == "workers":
        workers(a[0], a[1], a[2], int(a[3]))
    elif m == "worker" and len(a) == 5:
        worker(a[0], a[1], a[2], int(a[3]), int(a[4]))
    elif m == "merge":
        merge(a[0], a[1], a[2], int(a[3]), a[4])
    elif m == "precompute":
        precompute(a[0], a[1])
    elif m == "chain":
        chain(a[0], a[1], a[2], int(a[3]), a[4], a[5], int(a[6]), len(a) > 7 and a[7] == "zk")
    elif m == "worker" and len(a) > 5:
        worker(a[0], a[1], a[2], int(a[3]), int(a[4]), int(a[5]))
    else:
        raise SystemExit(__doc__)
