"""Layer 1 at full scale: the chips' domains in chunks, with column data in host memory (the layer
prover, layer.py, streams each domain and each commitment unit to the GPU when it needs it).

The compression chips (transcript and Merkle G / IN / OUT rows) are built per range of 2^CL
compressions, with absolute ids, from the compressions' chaining values and blocks; every other
domain is built whole on the host and split into chunks of 2^RL rows (split()).  All chunks share
the LogUp challenges, and the memory and table sets balance over all of them together."""
import os
import numpy as np
import torch
from ..field import P
from .. import domain as dm
from ..sumcheck import FULL, ROW, COL
from . import b3dom as B
from . import b3ref as R
from . import trx, trxchip as T, mrkchip as MC, algchip as AC, b3gpu as G
from .trxchip import _nb, _bytes

CL, RL = 17, 23
PREP = os.environ.get("ZK_L1PREP")                      # per-shape fixed columns and skeleton (l1prep)
GPU = os.environ.get("ZK_L1GPU", "0") != "0"            # layer-1 witness on the GPU (dagdev, lazycol)
B3GPU = os.environ.get("ZK_B3GPU", "1") != "0"      # compression chips' witness on the GPU (b3gpu)
_OFF = T.table_rows()[1]


class _View:
    """A plan restricted to compressions [c0, c1) (the fields the G / IN / OUT builders read)."""

    def __init__(self, plan, c0, c1, fields):
        self.N = c1 - c0
        for f in fields:
            setattr(self, f, getattr(plan, f)[c0:c1])
        if hasattr(plan, "_wv"):
            kind, i1, i2, _, swq, swb = plan._wv
            self._wv = (kind[c0:c1], i1[c0:c1], i2[c0:c1], None, swq[c0:c1], swb[c0:c1])


def split(dom, rl=RL):
    """dom as chunks of 2^rl rows (same constraints and lookups; column data sliced)."""
    if dom.n <= rl:
        return [dom]
    out = []
    for i in range(1 << (dom.n - rl)):
        d = dm.Domain(f"{dom.name}#{i}", rl, 1)
        d.constraints, d.lookups, d.dyn = dom.constraints, dom.lookups, dom.dyn
        for col in dom.cols:
            a = col.data
            if a is not None:
                if col.kind == FULL:
                    a = a[i << rl:(i + 1) << rl]
                elif col.kind == ROW:
                    a = a[i << (rl - col.c):(i + 1) << (rl - col.c)]
            d.cols.append(dm.Column(col.name, col.kind, col.c, col.shared, col.role, a))
        out.append(d)
    return out


def skeleton(doms):
    """The verifier's copies of the domains: the same structure, no column data."""
    out = []
    for dom in doms:
        d = dm.Domain(dom.name, dom.n, dom.K, dom.merge)
        d.constraints, d.lookups, d.dyn = dom.constraints, dom.lookups, dom.dyn
        d.cols = [dm.Column(c.name, c.kind, c.c, c.shared, c.role, None) for c in dom.cols]
        out.append(d)
    return out


def _g_lookups(g, o):
    return B.exprs(g, inputs_checked=False)[1] + [(B.XOR_TAG, [o[f"u{j}"], o[f"v{j}"], o[f"o{j}"]]) for j in range(4)]


def plans(lay, g, msgs):
    """The algebra, transcript and Merkle plans of (lay, g), with the transcript's message layout
    (from the messages' shapes, msgs: any proof of the shape): fixed per model and shape (they do not
    read the proof's label, statement or message values), so they are cached with the structure."""
    ap = AC.APlan(g, lay)
    tp, mp = MC.plans(lay, ap.qbit)
    plan_tables(tp, mp, msgs)
    return ap, tp, mp


def plan_tables(tp, mp, msgs):
    """The per-shape tables the witness builders cache on the plans (message layout, draw rows,
    Merkle gather waves); True when any was missing (a cache saved without it)."""
    new = any(getattr(p, a, None) is None for p, a in ((tp, "_ml"), (tp, "_dr"), (mp, "_wv")))
    T.msg_layout(tp, msgs)
    T.draw_rows(tp)
    MC._waves(mp)
    return new


def build(lay, g, msgs, statement, cl=CL, rl=RL, log=print, store=None, pl=None):
    """The prover's chunked domains (host data) for the recorded layout lay and op DAG g; store: a
    directory for the column data (memory-mapped), when it does not fit in host memory; pl: the
    cached plans(lay, g)."""
    import time
    t0 = time.time()
    ap, tp, mp = pl or plans(lay, g, msgs)
    log(f"  plans {time.time() - t0:.0f}s: transcript {tp.N:,} and Merkle {mp.N:,} compressions, "
        f"{len(g.ops):,} algebra ops")
    T.HOST[0], T.STORE[0] = True, store
    import gc
    gc.freeze()             # the recorded structure is long-lived: keep collections from walking it
    if store is not None:
        import os
        os.makedirs(store, exist_ok=True)
    try:
        doms = []
        mult = np.zeros(1 << T.NT, dtype=np.int64)

        def table(lks):
            for tag, vals_ in lks:
                mult[:] += T.table_mult([(tag, vals_)], T.NT)

        def add(ds):
            for d in ds:
                doms.extend(split(d, rl))
        # algebra first: its witness (node values, row tables) is the largest and is freed after
        t0 = t1 = time.time()
        tw = []

        def lap(k):
            nonlocal t1
            tw.append(f"{k} {time.time() - t1:.0f}s")
            t1 = time.time()
            log(f"    [build] {k}: RSS {_rss():.1f} GiB")
        WT = T.witness(tp, msgs, compressions=False)
        lap("transcript")
        WM = MC.witness(mp, tp, msgs, WT, compressions=False)
        lap("Merkle")
        vals = trx.byte_values(lay, msgs, [bytes(nb) for _, _, nb in lay.outs])
        dig, _, _ = trx.replay_fast(lay, vals)
        draws = trx.draw_values(lay, dig)
        del vals, dig
        lap("replay")
        V, bad = AC.node_values(ap, msgs, draws, WM["qs"], statement)
        assert not bad, f"{len(bad)} failing assertions"
        lap("node values")
        WA = AC.witness(ap, V, draws, statement=statement)
        lap("algebra")
        del V
        if hasattr(g, "_arr"):
            del g._arr
        gc.collect()
        lap("gc")
        log(f"  witness {time.time() - t0:.0f}s ({', '.join(tw)})")
        t0 = time.time()
        add(AC.domains(ap, WA, statement=statement))
        del WA
        gc.collect()
        log(f"    [build] algebra domains: RSS {_rss():.1f} GiB, {_host_gib(doms):.1f} GiB in domain columns")
        log(f"  algebra domains {time.time() - t0:.0f}s ({len(doms)} domains)")
        # the other transcript and Merkle domains
        t0 = time.time()
        el, raw = T.msg_layout(tp, msgs)
        add([T.const_domain(tp), T.pub_domain(tp), T.elem_domain(el, WT["elem"], mval=ap.mval), T.raw_domain(raw, WT["raw"]),
             T.relay_domain(tp, WT["relay"]), T.draw_domain(tp, WT["draw"]), T.ends_domain(tp, WT["ends"]),
             MC.elem_domain(mp, WM["elem"], mval=ap.mval), MC.word_domain(mp, WM["word"]),
             MC.query_domain(mp, tp, WM["query"]), MC.cap_domain(mp, WM["cap"]), MC.root_domain(mp, WM["root"]),
             MC.grind_domain(mp, WM["grind"])])
        table(T.canon_lookups(WT["elem"]) + [(8, [WT["raw"]["b"]]), (7, [WT["draw"]["x"]])])
        table(T.canon_lookups(WM["elem"]) + [(8, [WM["word"][f"b{j}"]]) for j in range(4)] + MC.grind_lookups(mp, WM))
        for W in (WT, WM):
            for k in [k for k in W if k not in ("cv", "blocks", "final", "sw")]:
                del W[k]
        gc.collect()
        log(f"  other domains {time.time() - t0:.0f}s ({len(doms)} domains)")
        # compression chips, per range (table multiplicities accumulated per chunk)
        t0 = time.time()
        tm = {}

        def tick(k, t):
            tm[k] = tm.get(k, 0) + time.time() - t
            return time.time()
        for chip, plan, W in (("trx", tp, WT), ("mrk", mp, WM)):
            fields = ("cvs", "ctr", "blen", "flg", "st", "ln", "omult") if chip == "trx" else \
                ("cvs", "blen", "flg", "omult")
            ctr = plan.ctr if chip == "trx" else np.zeros(plan.N, dtype=np.int64)
            for i, c0 in enumerate(range(0, plan.N, 1 << cl)):
                c1 = min(plan.N, c0 + (1 << cl))
                t1 = time.time()
                v = _View(plan, c0, c1, fields)
                cv, bl, fin = W["cv"][c0:c1], W["blocks"][c0:c1], W["final"][c0:c1]
                if B3GPU:
                    cu = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64)).cuda()
                    Np = 1 << _nb(v.N)
                    tr, _ = G.compress(cu(cv), cu(bl), cu(ctr[c0:c1]), cu(plan.blen[c0:c1]), cu(plan.flg[c0:c1]))
                    gwd = G.g_columns(tr, v.N, Np)
                    del tr
                    owd = G.out_columns(cu(cv), cu(fin), Np)
                    mult[:] += G.table_mult(_g_lookups(gwd, owd), T.NT, _OFF)
                    gw, ow = G.to_host(gwd), G.to_host(owd)
                    del gwd, owd
                    torch.cuda.synchronize()
                else:
                    trace = []
                    R.compress(cv, bl, ctr[c0:c1], plan.blen[c0:c1], plan.flg[c0:c1], trace)
                    gw = T.g_witness(trace, v.N)
                    del trace
                    ow = T.out_witness(v, cv, fin)
                    table(_g_lookups(gw, ow))
                t1 = tick("G and OUT witness", t1)
                if chip == "trx":
                    add([T.g_domain(v.N, gw, f"trxg#{i}", c0=c0)])
                    t1 = tick("G domains", t1)
                    add([T.in_domain(v, T.in_witness(v, cv, bl), f"trxin#{i}", c0=c0)])
                    t1 = tick("IN domains", t1)
                    add([T.out_domain(v, ow, f"trxout#{i}", c0=c0)])
                    t1 = tick("OUT domains", t1)
                else:
                    Np = 1 << _nb(v.N)
                    words = np.zeros((Np, 32), dtype=np.int64)
                    words[:v.N] = B.in_words(cv, bl, 0, v.blen, v.flg)
                    iw = {f"b{j}": b for j, b in enumerate(_bytes(words.reshape(-1)))}
                    iw["sw"] = np.zeros(Np, dtype=np.int64)
                    iw["sw"][:v.N] = W["sw"][c0:c1]
                    t1 = tick("IN witness", t1)
                    add([T.g_domain(v.N, gw, f"mrkg#{i}", mem=MC.MMEMC_TAG, c0=c0)])
                    t1 = tick("G domains", t1)
                    add([MC.in_domain(v, iw, f"mrkin#{i}", c0=c0)])
                    t1 = tick("IN domains", t1)
                    add([T.out_domain(v, ow, f"mrkout#{i}", mem=MC.MMEMC_TAG, out=MC.MOUTW_TAG, c0=c0)])
                    t1 = tick("OUT domains", t1)
                del gw, ow
        add([T.table_domain(T.NT, mult)])
        log("    " + ", ".join(f"{k} {v:.0f}s" for k, v in tm.items()))
        log(f"  compression chunks and table {time.time() - t0:.0f}s, {len(doms)} domains in all, "
            f"{sum((1 << d.n) * len(d.cols) for d in doms) / 1e9:.1f}G cells")
    finally:
        T.HOST[0], T.STORE[0] = False, None
        gc.unfreeze()
    return doms


def _rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**30


def _host_gib(doms):
    seen, tot = set(), 0
    for d in doms:
        for c in getattr(d, "cols", []):
            t = getattr(c, "data", None)
            if t is not None and id(t) not in seen:
                seen.add(id(t))
                tot += t.nbytes if isinstance(t, np.ndarray) else t.numel() * t.element_size() if torch.is_tensor(t) else 0
    return tot / 2**30


def cp_total():
    import cupy as cp
    return cp.cuda.Device().mem_info[1]


def build_p2(plan, ap, msgs, statement, label, rl=RL, log=print, store=None):
    """build() for a main proof with ZK_HASH=poseidon2: the Poseidon2 hash chip (p2chip.Plan plan) and
    the algebra chip (ap), host data; label: the proof's transcript label (its statement); store: a
    directory the column data is written to and memory-mapped from (page cache instead of resident
    memory: 4x4K's ~100 GiB of columns)."""
    import gc
    import time
    from . import p2chip as PC
    T.HOST[0], T.STORE[0] = True, store
    # the Poseidon2 chip's per-shape arrays (p2chip._shape): with the layer-1 preparation, or alone
    # (ZK_P2PREP=DIR: a few GB, without the preparation's fixed columns)
    PC.PREP[0] = os.path.join(PREP, "p2") if PREP else os.environ.get("ZK_P2PREP")
    if PREP:                # stamped before any per-shape array of it (dag/, p2/, the skeleton)
        from . import codeid
        codeid.guard_dir(PREP, f"the layer-1 preparation {PREP}")
    if store is not None:
        os.makedirs(store, exist_ok=True)
    gc.freeze()
    try:
        doms = []
        t0 = t1 = time.time()
        tw = []

        def lap(k):
            nonlocal t1
            tw.append(f"{k} {time.time() - t1:.0f}s")
            log(f"    [build] {k}: {time.time() - t1:.1f}s, RSS {_rss():.1f} GiB")
            t1 = time.time()
        # Poseidon2 first: its domains are built and its witness and plan freed before the algebra
        # chip's node values and witness (the stages' peaks do not stack)
        W = PC.witness(plan, msgs, label)
        draws, qs = W["draws"], W["qs"]
        lap("Poseidon2 " + str(PC.TIMES))
        if PREP:
            return _build_prep(plan, ap, W, msgs, statement, label, rl, lap, log, t0)
        for d in PC.domains(plan, W, label):
            doms.extend(split(d, rl))
        del W, plan
        gc.collect()
        lap("Poseidon2 domains")
        if GPU:                                 # node values stay on the device; gather columns are lazy
            from .dagdev import evaluate_gpu
            V, bad = evaluate_gpu(ap.g, msgs, draws, qs, statement, log=log, keep=True)
            assert not bad, f"{len(bad)} failing assertions"
            lap("node values")
            # columns kept as lazy device gathers unless the node values take much of the card (ZK_L1MAT=1/0)
            mat = os.environ.get("ZK_L1MAT")
            mat = (V.nbytes > 0.35 * cp_total()) if mat is None else mat != "0"
            WA = AC.witness_gpu(ap, V, draws, statement=statement, materialize=mat)
            if mat:
                del V
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
                V = None
        else:
            V, bad = AC.node_values(ap, msgs, draws, qs, statement, log=log)
            assert not bad, f"{len(bad)} failing assertions"
            lap("node values")
            WA = AC.witness(ap, V, draws, statement=statement)
        del V
        gc.collect()
        lap("algebra")
        log(f"  witness {time.time() - t0:.0f}s ({', '.join(tw)})")
        t0 = time.time()
        for d in AC.domains(ap, WA, statement=statement):
            doms.extend(split(d, rl))
        del WA
        gc.collect()
        log(f"    [build] algebra domains: RSS {_rss():.1f} GiB, {_host_gib(doms):.1f} GiB in domain columns")
        log(f"  algebra domains {time.time() - t0:.0f}s, {len(doms)} domains in all, "
            f"{sum((1 << d.n) * len(d.cols) for d in doms) / 1e9:.1f}G cells")
    finally:
        T.HOST[0], T.STORE[0] = False, None
        PC.PREP[0] = None                       # layer 1's per-shape arrays: not for the outer layers' plans
        gc.unfreeze()
    return doms


def _build_prep(plan, ap, W, msgs, statement, label, rl, lap, log, t0):
    """build_p2 from the per-shape skeleton in PREP (captured on the first proof of the shape)."""
    import time
    from . import l1prep
    draws, qs = W["draws"], W["qs"]
    if GPU:
        from .dagdev import evaluate_prep, evaluate_gpu, _stream_needed
        if _stream_needed(len(ap.g.ops)):     # (a full GLM's node values: streamed, the per-shape stream plan)
            V, bad = evaluate_gpu(ap.g, msgs, draws, qs, statement, log=log, keep=True)
        else:
            V, bad = evaluate_prep(ap.g, PREP, msgs, draws, qs, statement, log=log)
        assert not bad, f"{len(bad)} failing assertions"
        lap("node values")
        mat = os.environ.get("ZK_L1MAT")
        mat = (V.nbytes > 0.35 * cp_total()) if mat is None else mat != "0"
        WA = AC.witness_gpu(ap, V, draws, statement=statement, materialize=mat)
        if mat:
            import cupy as cp
            del V
            cp.get_default_memory_pool().free_all_blocks()
            V = None
    else:
        V, bad = AC.node_values(ap, msgs, draws, qs, statement, log=log)
        assert not bad, f"{len(bad)} failing assertions"
        lap("node values")
        WA = AC.witness(ap, V, draws, statement=statement)
    del V
    lap("algebra")
    if not os.path.exists(os.path.join(PREP, l1prep.SKEL)):
        l1prep.capture(plan, ap, W, WA, label, statement, PREP, log=log)
        lap("capture (once per shape)")
    doms = []
    for d in l1prep.assemble(plan, ap, W, WA, label, statement, PREP):
        doms.extend(split(d, rl))
    lap("assemble")
    log(f"  build from the per-shape skeleton {time.time() - t0:.0f}s, {len(doms)} domains, "
        f"{sum((1 << d.n) * len(d.cols) for d in doms) / 1e9:.1f}G cells")
    return doms
