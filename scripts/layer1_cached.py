"""Layer 1 from a cached structure, at full model scale.

  python -m scripts.layer1_cached record PREFIX CACHE       once per (model, shape): record the main
        verifier on the saved proof PREFIX (scripts/bench_e2e.py with BENCH_SAVE) and save the layer-1
        structure (transcript layout, Merkle log, op DAG) and its plans to CACHE
  python -m scripts.layer1_cached prove PREFIX CACHE STORE  per proof: build the layer-1 witness of the
        saved proof PREFIX from CACHE and the proof's messages and statement alone (column store in the
        directory STORE, or - for host memory), compute the verification key, prove, verify; times and sizes

The proof given to prove need not be the recorded one: any proof of the same model and shape works."""
import gc
import os
import pickle
import resource
import subprocess
import sys
import threading
import time
import numpy as np
import torch
from zk import model as mdl, llm, ext, kern, proofio
from zk.transcript import Transcript
from zk.recur import trx, big, layer, cachefile
from zk.mhash import TR_P2


def log(*a):
    print(*a, flush=True)


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**30


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _trim():
    """Return the free heap to the system (glibc malloc_trim): the tracer's freed dicts and lists leave free heap that
    the arrays of the plans, allocated by mmap, do not reuse."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _mem_watch():
    while True:
        time.sleep(60)
        free = int(subprocess.check_output(["awk", "/MemAvailable/ {print $2}", "/proc/meminfo"]).decode()) / 2**20
        if free < 15:
            log(f"    [mem] {free:.0f} GiB available: stopping")
            os._exit(3)


class Stmt:                       # what the plans read of the recording transcript
    def __init__(self, statement):
        self.statement = statement


class AlgData:                    # the op DAG without the tracer's bookkeeping
    def __init__(self, g, statement):
        self.ops, self.asserts, self.lists, self.rt = g.ops, g.asserts, g.lists, Stmt(statement)


def load_proof(prefix):
    d = pickle.load(open(prefix + ".pkl", "rb"))
    d["msgs"] = proofio.loads(open(prefix + ".proof", "rb").read())
    d["st"] = dict(x=[int(v) for v in d["tokens"].reshape(-1).tolist()],
                   y=[int(v) for v in np.asarray(d["targets"]).reshape(-1).tolist()])
    return d


def _assign_digest(rt, msgs):
    """sha256 of the LogUp chunk-assignment message (pinned in layer 1, llm._pin_assign; a function of the shape:
    equal for every proof of one shape, docs/spec-2026-11-27-assign-pin.md)."""
    import hashlib
    i = getattr(rt, "assign_msg", None)
    return None if i is None else hashlib.sha256(bytes(msgs[i])).hexdigest()[:16]


def _fingerprint(rt):
    """sha256 of everything a recording fixes: op kinds, sizes and operands, the constant pool, the assertions,
    the selector lists, the permutations, draws, query bits, grinds, roots and pins.  Two recordings of one
    shape from different main proofs must agree: a value of the recorded proof left as a constant (or linked to
    another node by value) shows as a difference (2026-11-22 audit)."""
    import hashlib
    g, h = rt.alg, hashlib.sha256()
    for a in g.ops.arrays():
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(bytes(g.ops.cpool))
    for a in (g.ops.lk, g.ops.lkey, g.ops.lidx):          # the source pool: which message element each source reads
        h.update(bytes(a))
    h.update(repr((list(g.ops.strkeys), list(getattr(g.ops, "lskey", [])))).encode())
    h.update(np.asarray(g.asserts, dtype=np.int64).tobytes())
    for l in g.lists:
        h.update(np.asarray(l, dtype=np.int64).tobytes())
    for a in rt.perms.arrays():
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr([(list(map(int, a)), k) for a, k, _ in rt.draws]).encode())
    h.update(repr([(n, np.asarray(ids).tolist()) for n, ids, _ in rt.bits]).encode())
    h.update(repr(rt.grinds).encode())
    for hid, c, s_ in rt.roots:
        h.update(np.asarray(hid, dtype=np.int64).tobytes() + repr((c, s_)).encode())
    h.update(repr(sorted((k, np.asarray(v).tolist()) for k, v in rt.pinned.items())).encode())
    h.update(repr(sorted((k, np.asarray(v).tolist()) for k, v in getattr(rt, "pinned_h", {}).items())).encode())
    return h.hexdigest()[:16]


def record(prefix, cache):
    d = load_proof(prefix)
    ext.CPU[0] = True                        # the host verifier (the recorder traces it)
    M = mdl.load_model(d["model"], layers_on="cpu")
    M.layers, M.cfg.L, M._tab_cache = M.layers[:d["L"]], d["L"], d["tab_cache"]
    sh = llm.Shp(M.cfg, *d["shape"])
    if d["theta"]:
        # the sampling values u (a PRF of the statement) have no source kind: the recording would hold the
        # recorded proof's u as constants, enforced for every statement of the shape (2026-11-22 audit)
        raise SystemExit("layer 1 records greedy proofs only (theta = 0); sampling needs u derived in-circuit")
    policy = llm.Policy(theta=d["theta"])
    t0 = time.time()
    rt = trx.record(lambda: llm.verify(M, sh, d["tokens"], d["targets"], d["msgs"], C_W=d["cw"], policy=policy,
                                       nc=d["nc"], cpu=True), statement=d["st"])
    log(f"trace {time.time() - t0:.0f}s, RSS {rss():.0f} GiB")
    log(f"structure fingerprint {_fingerprint(rt)}")
    log(f"assignment message sha256 {_assign_digest(rt, d['msgs'])}")
    if TR_P2:
        from zk.recur import algchip as AC, p2chip as PC
        # the plans read the op DAG and the transcript's permutations, draws, bits, grinds and roots:
        # the model and the tracer's lookup tables (tens of GiB at 4x4K) go now
        del M
        for a in ("byval", "_mv", "nprov", "sites", "sitecount"):
            if hasattr(rt.alg, a):
                setattr(rt.alg, a, None)
        rt.vsrc = rt.recs = rt.sent = None
        gc.collect()
        r0 = rss()
        _trim()
        log(f"tracer state freed, RSS {rss():.0f} GiB ({r0:.0f} GiB before returning the free heap)")
        g = AlgData(rt.alg, d["st"])
        t0 = time.time()
        ap = AC.APlan(g, rt)
        plan = PC.Plan(rt, ap.mval, ap.qbit)
        log(f"plans {time.time() - t0:.0f}s: {plan.N:,} permutations, {len(g.ops):,} algebra ops, "
            f"peak RSS {peak():.0f} GiB")
        del rt
        gc.collect()
        t0 = time.time()
        from zk.recur import codeid
        cachefile.save(dict(p2=True, plan=plan, g=g, ap=ap, statement=d["st"], codeid=codeid.code_id()), cache)
        log(f"saved {time.time() - t0:.0f}s, {(os.path.getsize(cache) + os.path.getsize(cache + ".bufs")) / 2**30:.1f} GiB")
        return
    lay = trx.layout(rt)
    log(f"record {time.time() - t0:.0f}s: {len(rt.alg.ops):,} algebra ops, {len(lay.mlog.ops):,} Merkle ops, "
        f"peak RSS {peak():.0f} GiB")
    del M
    gc.collect()
    lay.mlog.rt, lay.mlog.dig = None, None
    g = AlgData(rt.alg, d["st"])
    t0 = time.time()
    pl = big.plans(lay, g, d["msgs"])
    log(f"plans {time.time() - t0:.0f}s")
    t0 = time.time()
    pickle.dump(dict(lay=lay, g=g, statement=d["st"], plans=pl), open(cache, "wb"), protocol=5)
    log(f"saved {time.time() - t0:.0f}s, {os.path.getsize(cache) / 2**30:.1f} GiB")


def prove(prefix, cache, store):
    threading.Thread(target=_mem_watch, daemon=True).start()
    d = load_proof(prefix)
    t0 = time.time()
    R = cachefile.load(cache)
    if R.get("p2"):
        assert TR_P2, "a Poseidon2 cache: run with ZK_HASH=poseidon2"
        from zk.recur import codeid
        codeid.check(R.get("codeid"), f"the layer-1 record {cache}")
        log(f"load structure {time.time() - t0:.0f}s (recorded statement is this proof's: "
            f"{R['statement'] == d['st']})")
        t0 = time.time()
        doms = big.build_p2(R["plan"], R["ap"], d["msgs"], d["st"], d["stmt"], log=log, store=store)
        log(f"build {time.time() - t0:.0f}s, peak RSS {peak():.0f} GiB")
        t0 = time.time()
        nsel = [x.n for x in doms if x.name == "algsel"]
        sup = statement_map(R, len(d["stmt"]), nsel[0] if nsel else None, d["shape"][0]).support()
        log(f"statement declaration (writer check) {time.time() - t0:.1f}s")
        del R
        gc.collect()
        return _prove_doms(doms, sup)
    lay, g = R["lay"], R["g"]
    t1 = time.time()
    old = "plans" not in R
    if old:                                  # an older cache: add the plans
        R["plans"] = big.plans(lay, g, d["msgs"])
    if big.plan_tables(*R["plans"][1:], d["msgs"]) or old:
        pickle.dump(R, open(cache, "wb"), protocol=5)
        log(f"plans added to the cache {time.time() - t1:.0f}s")
    log(f"load structure {time.time() - t0:.0f}s (recorded statement is this proof's: "
        f"{R['statement'] == d['st']})")
    lay.label = d["stmt"]                    # this proof's transcript label (its statement)
    t0 = time.time()
    doms = big.build(lay, g, d["msgs"], d["st"], log=log, store=store, pl=R["plans"])
    log(f"build {time.time() - t0:.0f}s, peak RSS {peak():.0f} GiB")
    del R, lay, g
    gc.collect()
    _prove_doms(doms)


def _msgs_digest(msgs):
    """A digest of the proof messages (comparing two builds' proofs: equal digests, identical proofs)."""
    import hashlib
    h = hashlib.sha256()
    for m in msgs:
        h.update(bytes(m) if isinstance(m, (bytes, bytearray)) else np.ascontiguousarray(np.asarray(m, dtype=np.int64)).tobytes())
    return h.hexdigest()[:16]


def statement_map(R, label_len, nsel, nseq):
    """Layer 1's statement map (stmtmap.StatementMap): per shape, kept in the layer-1 preparation (ZK_L1PREP) when
    there is one (scripts/outer_cached reads the same file).  Its support() is the statement-column declaration of
    layer 1's setup-time writer check (docs/spec-2026-11-29-k8-qwen.md section 4)."""
    from zk.recur import stmtmap as SM, codeid
    key = (label_len, nsel, big.RL, nseq, codeid.code_id())
    f = os.path.join(big.PREP, "smap.pkl") if big.PREP else None
    if f and os.path.exists(f):
        k, sm = pickle.load(open(f, "rb"))
        if k == key:
            return sm
    sm = SM.StatementMap(R["ap"], R["plan"], label_len, sel_n=nsel, src_rl=big.RL, nseq=nseq)
    if f:
        pickle.dump((key, sm), open(f + ".tmp", "wb"), protocol=5)
        os.replace(f + ".tmp", f)
    return sm


def _prove_doms(doms, stmt=None):
    """stmt: layer 1's statement-column declaration (statement_map(...).support()) for the writer check; without it
    the check refuses a layer 1 with statement columns.  The BLAKE3 path (no statement map) passes None."""
    with kern.fast_long():
        t0 = time.time()
        vk = layer.setup(doms, stmt=stmt)
        torch.cuda.synchronize()
        log(f"setup (verification key, once per shape) {time.time() - t0:.0f}s")
        tr = Transcript(layer.label(b"layer1"), 4)
        t0 = time.time()
        layer.prove(tr, doms)
        torch.cuda.synchronize()
        log(f"layer-1 prove {time.time() - t0:.0f}s, proof {tr.sent_bytes / 2**20:.1f} MiB ({len(tr.msgs):,} messages)")
        log(f"layer-1 transcript sha256 {_msgs_digest(tr.msgs)}")
    vd, sc = big.skeleton(doms), layer.statement_cols(doms)
    t0 = time.time()
    ok = layer.verify(Transcript(layer.label(b"layer1"), 4, msgs=tr.msgs), vd, vk, sc)
    log(f"layer-1 verify {time.time() - t0:.1f}s: {ok}")
    assert ok
    with kern.fast_long():
        t0 = time.time()
        layer.prove(Transcript(layer.label(b"layer1"), 4), doms)
        torch.cuda.synchronize()
        log(f"layer-1 prove (warm) {time.time() - t0:.0f}s")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "record":
        record(sys.argv[2], sys.argv[3])
    elif mode == "prove":
        prove(sys.argv[2], sys.argv[3], None if sys.argv[4] == "-" else sys.argv[4])
    else:
        raise SystemExit(__doc__)
