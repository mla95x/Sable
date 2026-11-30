"""A layer proof by several ranks in their own processes, one card each: layer.prove(ranks=R)'s protocol with
the ranks' work run where their domains live.

Rank r owns the domains layer.assign gives it.  The coordinator (this process; rank 0 runs here too, on the
first card) writes each rank's domains to shared memory (cachefile, memory-mapped by the rank: host columns
are not copied; the Poseidon2 segment columns are rebuilt on the rank's card from the permutation inputs,
other device columns are copied to the host), then:
  commit   each rank commits its units (its merge sets) and returns their caps; the coordinator sends them
           in the global commit order (GPCS.commit_caps)
  prove    after the grind and the challenges Z, beta, each rank proves its domains and opens its units on its
           fork of the transcript (seeded by the coordinator's state); the coordinator joins the forks
  finish   the coordinator imports the ranks' opening states and runs the PCS opening, its passes P3 / P4 /
           P5 over the units run by the ranks (as zk/glmdist.py's coordinator)
The proof is byte for byte layer.prove(ranks=R)'s (the verifier is layer.verify(ranks=R))."""
import atexit
import os
import pickle
import shutil
import time
import traceback
import numpy as np

SHM = os.environ.get("ZK_LAYER_SHM", "/dev/shm/zk_layerdist")


# ------------------------------------------------------------------ pickling of device columns
def _seg_from_file(path):
    """A SegGen over the permutation inputs saved at path (one per process and path)."""
    from .p2segdev import SegGen
    import cupy as cp
    c = _SEGS.get(path)
    if c is None:
        x = np.load(path, mmap_mode="r")
        c = _SEGS[path] = SegGen(cp.asarray(np.ascontiguousarray(x)))
    return c


_SEGS = {}


import threading
_XLOCK = threading.Lock()


_WT = {}                                          # ZK_LAYERLOG: seconds in the device-to-host copies of _write_all


def _host(x):
    """A device array (CuPy or torch) to host numpy through d2h's pinned staging (pageable copies ran ~1.2 GiB/s);
    ZK_SHM_PINNED=0: a pageable copy.  Same bytes either way."""
    import torch
    from .. import d2h
    if os.environ.get("ZK_SHM_PINNED", "1") == "0":
        return x.get() if hasattr(x, "get") else x.cpu().numpy()
    return d2h.to_numpy(x if isinstance(x, torch.Tensor) else torch.as_tensor(x, device=f"cuda:{x.device.id}"))


def _lazy_host(c):
    t0 = time.time()
    a = _host(c.gen())
    _WT["lazy cols"] = _WT.get("lazy cols", 0.0) + time.time() - t0
    return a


def _reduce_seggen(g, d):
    """(SegGen) its inputs saved once under d (the ranks' writer threads share it); rebuilt by the loading
    process on its card."""
    path = os.path.join(d, f"xin_{id(g)}.npy")
    with _XLOCK:
        if not os.path.exists(path):
            t0 = time.time()
            np.save(path + ".tmp.npy", _host(g.xin))
            _WT["seggen xin"] = _WT.get("seggen xin", 0.0) + time.time() - t0
            os.replace(path + ".tmp.npy", path)
    return (_seg_from_file, (path,))


def _same(x):
    return x


def _reduce_memmap(m):
    """(np.memmap) a C-contiguous view of a file by reference (the file, its offset and shape): the layer-1
    preparation's fixed columns (ZK_L1PREP, in /dev/shm) are mapped by the ranks rather than copied into every
    rank's file (247 s and 156 GB per proof at 45 layers 16K).  Anything else is copied as before."""
    import mmap as _mm
    mm = getattr(m, "_mmap", None)
    if mm is None or not m.flags.c_contiguous or not getattr(m, "filename", None) or m.size == 0:
        return (_same, (np.asarray(m),))
    base = np.frombuffer(mm, dtype=np.uint8).ctypes.data
    start = m.offset - m.offset % _mm.ALLOCATIONGRANULARITY      # where np.memmap mapped the file
    off = start + (m.ctypes.data - base)
    return (np.memmap, (m.filename, m.dtype, "r", off, m.shape))


class _Picklers:
    """copyreg-style reducers for the columns that live on the card (pickle's dispatch_table)."""

    def __init__(self, d):
        import copyreg
        from .lazycol import LazyCol
        from .p2segdev import SegGen, SegCol
        self.table = dict(copyreg.dispatch_table)
        self.table[SegGen] = lambda g: _reduce_seggen(g, d)
        self.table[SegCol] = lambda c: (SegCol, (c.gen_, c.k, c.j, c.lo, c.hi, c.two_d))
        self.table[LazyCol] = lambda c: (np.asarray, (_lazy_host(c),))
        if os.environ.get("ZK_L1SHM_REF", "1") == "1":
            self.table[np.memmap] = _reduce_memmap


def _write_all(per_rank, paths, d):
    """write_rank for every rank, one thread each (the pickling holds the GIL briefly; the copies into shared
    memory release it).  The device columns' reducers are set once around all the threads."""
    from concurrent.futures import ThreadPoolExecutor
    from . import cachefile
    import copyreg
    pk = _Picklers(d)
    saved = dict(copyreg.dispatch_table)
    copyreg.dispatch_table.update(pk.table)
    _WT.clear()
    tr = [0.0] * len(paths)

    def one(i):
        t0 = time.time()
        cachefile.save(dict(doms=per_rank[i]), paths[i], compress=False)
        tr[i] = time.time() - t0
    try:
        with ThreadPoolExecutor(len(paths)) as ex:
            list(ex.map(one, range(len(paths))))
        if os.environ.get("ZK_LAYERLOG"):
            print(f"    [layerdist] shared memory per rank (s): {[round(x, 1) for x in tr]}; device copies (s, summed "
                  f"over threads): { {k: round(v, 1) for k, v in _WT.items()} }", flush=True)
    finally:
        copyreg.dispatch_table.clear()
        copyreg.dispatch_table.update(saved)


def write_rank(doms, path, d):
    """Rank's domains to shared memory: cachefile layout (arrays out of band, memory-mapped by the reader),
    device columns through _Picklers."""
    from . import cachefile
    pk = _Picklers(d)
    import copyreg
    saved = dict(copyreg.dispatch_table)
    copyreg.dispatch_table.update(pk.table)            # (cachefile pickles with pickle.dumps)
    try:
        cachefile.save(dict(doms=doms), path, compress=False)
    finally:
        copyreg.dispatch_table.clear()
        copyreg.dispatch_table.update(saved)


# ------------------------------------------------------------------ a rank
class LayerRank:
    def __init__(self, rank, path, pcs_args):
        self.rank, self.pcs_args = rank, pcs_args
        self.load(path)

    def load(self, path):
        """This proof's domains (a kept pool loads every proof's in turn)."""
        from . import cachefile
        self.release()
        self.doms = cachefile._load_full(path)["doms"] if path else []

    def release(self):
        import gc
        for a in ("doms", "tens", "pc", "us", "where"):
            self.__dict__.pop(a, None)
        _SEGS.clear()                       # this proof's permutation generators (keyed by the proof's files):
        gc.collect()                        # kept, a long-running prover grew 7 GB per card per proof
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                   # noqa: BLE001
            pass

    def _provider(self, skip=None):
        from . import layer
        for u, t in self.tens.items():
            if not skip or u not in skip:
                yield u, layer._unit_gpu(t)

    def commit(self, us_all, rank_of_unit):
        """Commit the rank's units (its merge sets); their caps (GPCS.cap_bytes) by unit.  Every unit of the
        layer is declared, in the coordinator's order and sets (tree ids name the sets by their index)."""
        from .. import gpcs
        from ..transcript import Transcript
        from . import layer
        self.us, self.where = layer.units(self.doms, [self.rank] * len(self.doms))
        assert all(u in us_all and rank_of_unit[u] == self.rank for u in self.us)
        self.tens = layer._tensors(self.us, self.where)
        self.pc = gpcs.GPCS(Transcript(b"rank-commit", layer.D), True, **self.pcs_args)
        layer._declare(self.pc, us_all, lambda u: rank_of_unit[u])
        for u in us_all:
            if u in self.us:
                self.pc.commit(u, layer._unit_gpu(self.tens[u]))
        return {u: self.pc.cap_bytes(u) for u in self.us}

    def prove(self, Z, beta, seed, label):
        """The rank's domain proofs and the openings of its units on its fork; the fork (ForkResult)."""
        from ..transcript import fork_from, ForkResult
        from .. import domain as dm
        from . import layer
        import torch
        f = fork_from(seed, label, layer.D)
        self.pc.tr = f
        claims = []
        tl = os.environ.get("ZK_LAYERLOG")
        dt, t00 = {}, time.time()
        for d in self.doms:
            t0 = time.time()
            with layer._OnGPU(d):
                claims.append(dm.prove(f, d, Z, beta))
            if tl:
                torch.cuda.synchronize()
                b = d.name.split("#")[0]
                dt[b] = dt.get(b, 0.0) + time.time() - t0
        t1 = time.time()
        cl = layer._claims(self.doms, claims, self.where, self.us)
        for u in self.us:
            self.pc.open(u, cl[u], layer._unit_gpu(self.tens[u]))
        if tl:
            torch.cuda.synchronize()
            top = sorted(dt.items(), key=lambda kv: -kv[1])[:6]
            print(f"    [rank {self.rank}] domains {t1 - t00:.1f}s ({', '.join(f'{k} {v:.1f}s' for k, v in top)}), "
                  f"open {time.time() - t1:.1f}s", flush=True)
        return ForkResult.of(f)

    def export_ucs(self):
        """The opening state of every (unit, class) the rank opened, on the host."""
        from ..lazy import materialize, is_lazy
        from ..fe import fe
        from ..gpcs import DO
        F8 = fe(DO)
        pc = self.pc
        keys = [k for k in pc.ucs if k[0] in self.us]
        ucs = [pc.ucs[k] for k in keys]
        materialize([[uc.rho, uc.alpha, uc.y] for uc in ucs])
        out = {}
        for k, uc in zip(keys, ucs):
            for a in ("rho", "alpha", "y"):
                v = getattr(uc, a)
                if is_lazy(v):
                    setattr(uc, a, F8.c(v.np()) if a == "y" else v.np())
            out[k] = dict(rho=np.asarray(uc.rho), alpha=np.asarray(uc.alpha), y=uc.y,
                          v=None if uc.v is None else uc.v.cpu())
        return out

    def p3(self, r, mc, NV):
        pc = self.pc
        pc.p3_pass(self._provider, r, mc, NV, [])
        out = {}
        for k, uc in pc.ucs.items():
            if k[0] in self.us and getattr(uc, "w", None) is not None:
                out[k] = uc.w.cpu()
                uc.w = None
        return out

    def p4(self, scs, classes):
        pc = self.pc
        for k, sc in scs.items():
            pc.ucs[k].sc = sc
        H = pc.p4_pass(self._provider, classes, [])
        return {c: h.cpu() for c, h in H.items()}

    def p5(self, qs, NV, last):
        from .. import gpcs
        out, tout = self.pc.p5_pass(self._provider, qs, NV, last)
        gpcs.noncanon_check()
        self.pc.kept = {}
        gpcs._POOL.release()
        return out, tout


def shared_allocator():
    """CuPy's device allocations through torch's caching allocator: one cache per card (two caches starve
    each other: a rank's torch cache held the card when its Poseidon2 segment columns asked CuPy for 4 GiB)."""
    import cupy as cp
    import torch

    def alloc(size):                    # on CuPy's current card (torch's current card may be another one)
        dev = cp.cuda.Device().id
        t = torch.empty(max(int(size), 1), dtype=torch.uint8, device=f"cuda:{dev}")
        return cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(t.data_ptr(), size, t, dev), 0)
    cp.cuda.set_allocator(alloc)


def _rank_main(rank, gpu, path, pcs_args, conn, fast_long=0):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from .. import kern
    kern.FAST_LONG[0] = fast_long           # the parent's kern.fast_long(): long generated sources in fast-compile
    # mode (at full optimization a layer-1 domain kernel takes longer to build than a VM window)
    shared_allocator()
    if os.environ.get("ZK_LAYERLOG"):                 # each kernel compile logged (zk/kern.py ZK_COMPILE_LOG)
        kern._CLOG = os.path.join(os.path.dirname(os.path.dirname(path)), f"compile_rank{rank}.jsonl")
    try:
        rk = LayerRank(rank, path, pcs_args)
        conn.send(("ok", None))
    except Exception:                       # noqa: BLE001
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        meth, args = conn.recv()
        if meth == "stop":
            return
        try:
            conn.send(("ok", getattr(rk, meth)(*args)))
        except Exception:                   # noqa: BLE001
            conn.send(("err", traceback.format_exc()))


class Pool:
    """Ranks 1 .. R-1 in processes (cards gpus[r]); rank 0 in this process."""

    def __init__(self, paths, gpus, pcs_args):
        import torch.multiprocessing as mp
        from .. import kern
        ctxm = mp.get_context("spawn")
        self.R = len(paths)
        self.conns, self.procs = [], []
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        phys = vis.split(",") if vis else [str(i) for i in range(64)]
        for r in range(1, self.R):
            a, b = ctxm.Pipe()
            # the child's card set before it starts: a spawned child imports the parent's main module, which may
            # initialize CUDA before _rank_main runs
            card = phys[gpus[r]]
            p = ctxm.Process(target=_rank_main, args=(r, card, paths[r], pcs_args, b, kern.FAST_LONG[0]), daemon=True)
            os.environ["CUDA_VISIBLE_DEVICES"] = card
            try:
                p.start()
            finally:
                if vis is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = vis
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        self.pending = []                   # ranks whose reply to a posted call is not collected yet
        self.local = LayerRank(0, paths[0], pcs_args)
        for c in self.conns:
            self._get(c)

    def _get(self, c):
        try:
            st, v = c.recv()
        except (EOFError, ConnectionResetError, BrokenPipeError):
            p = self.procs[self.conns.index(c)]
            p.join(timeout=5)
            raise RuntimeError(f"layer rank {self.conns.index(c) + 1} exited (code {p.exitcode})") from None
        if st != "ok":
            raise RuntimeError("layer rank failed:\n" + v)
        return v

    def call(self, meth, args_by_rank):
        """meth on every rank in parallel (args_by_rank[r] a tuple); [result by rank]."""
        self.drain()
        for r in range(1, self.R):
            self.conns[r - 1].send((meth, args_by_rank[r]))
        out = [getattr(self.local, meth)(*args_by_rank[0])]
        out += [self._get(c) for c in self.conns]
        return out

    def post(self, meth, args_by_rank):
        """meth on every rank without waiting for ranks 1 .. R-1 (rank 0, in this process, runs it now): their
        replies are collected (and their errors raised) by the next call() or close()."""
        self.drain()
        for r in range(1, self.R):
            self.conns[r - 1].send((meth, args_by_rank[r]))
            self.pending.append(self.conns[r - 1])
        getattr(self.local, meth)(*args_by_rank[0])

    def drain(self):
        pend, self.pending = self.pending, []
        for c in pend:
            self._get(c)

    def all(self, meth, *args):
        return self.call(meth, [args] * self.R)

    def close(self):
        try:
            self.drain()
        except Exception:                   # noqa: BLE001
            pass
        for c in self.conns:
            try:
                c.send(("stop", ()))
            except Exception:               # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=30)


# ------------------------------------------------------------------ the coordinator
KEEP = [False]          # a long-running prover: the rank processes kept between proofs
_KEPT = {}
_RM = []                # the background deletions of past proofs' shared-memory directories
_RMN = [0]


def _remove_later(d):
    """Delete the directory d in a daemon thread, off the critical path (~116 GiB of tmpfs at 45 layers 16K,
    seconds of unlinking).  d is first renamed to a name no later proof uses, so the next proof can create d
    while the deletion runs.  wait_removals() (service shutdown, and at exit) waits for the deletions."""
    if not os.path.exists(d):
        return
    # Synchronous by default: freeing 116.7 GiB of tmpfs in the background slowed the next request's host stages
    # (Poseidon2 23 -> 32 s, algebra 48 -> 53 s; warm request 227 s synchronous vs 254 s background).
    # ZK_SHM_RM_SYNC=0: the background deletion.
    if os.environ.get("ZK_SHM_RM_SYNC", "1") != "0":
        shutil.rmtree(d, ignore_errors=True)
        return
    _RMN[0] += 1
    gone = f"{d}.del{_RMN[0]}_{time.time_ns()}"
    try:
        os.rename(d, gone)
    except OSError:
        shutil.rmtree(d, ignore_errors=True)
        return
    _RM[:] = [t for t in _RM if t.is_alive()]
    t = threading.Thread(target=shutil.rmtree, args=(gone,), kwargs=dict(ignore_errors=True), daemon=True,
                         name="layerdist-rm")
    t.start()
    _RM.append(t)


def wait_removals():
    for t in list(_RM):
        t.join()
    _RM.clear()


atexit.register(wait_removals)


def prove(tr, doms, pub=None, aux=None, ranks=2, gpus=None, log=None, **pcs_args):
    """layer.prove(tr, doms, pub=pub, aux=aux, ranks=ranks) with the ranks in processes on gpus (default
    0 .. ranks-1 of the visible cards); the same proof."""
    import torch
    from .. import gpcs
    from ..gpcs import UC
    from ..ext import gops
    from ..gpcs import DO
    from .. import domain as dm  # noqa: F401
    from . import layer
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()      # the build's caches released; rank 0 runs here and,
    torch.cuda.empty_cache()                           # as the other ranks, allocates through torch alone
    shared_allocator()
    T = {}
    t0 = time.time()

    def lap(k):
        nonlocal t0
        torch.cuda.synchronize()
        T[k] = time.time() - t0
        t0 = time.time()
    layer._check_label(tr, pcs_args, ranks)            # the label layer.prove(ranks=R) checks (parameters bound)
    if pub is not None:
        tr.send(np.asarray(pub, dtype=np.int64).reshape(-1, layer.D))
        if aux is not None:
            H, A = aux
            tr.challenge(2)
            tr.send(np.asarray(H, dtype=np.int64).reshape(-1, layer.D))
            tr.challenge(2)
            tr.record(np.asarray(A, dtype=np.int64))
    ro = layer.assign(doms, ranks)
    rk = layer._unit_rank(doms, ro)
    gpus = list(range(ranks)) if gpus is None else gpus
    d = os.path.join(SHM, f"p{os.getpid()}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    pool = None
    try:
        paths = [os.path.join(d, f"rank{r}.cache") for r in range(ranks)]
        _write_all([[doms[i] for i in range(len(doms)) if ro[i] == r] for r in range(ranks)], paths, d)
        lap("shared memory")
        T["shm GiB"] = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs) / 2 ** 30
        if os.environ.get("ZK_LAYERLOG"):              # which domains' host columns are copied (not memory-mapped)
            import re
            by = {}
            for dm_ in doms:
                for c_ in dm_.cols:
                    x = c_.data
                    if isinstance(x, np.ndarray) and not isinstance(x, np.memmap):
                        k_ = re.sub(r"\d+$", "", dm_.name)
                        by[k_] = by.get(k_, 0) + x.nbytes
            top = sorted(by.items(), key=lambda kv: -kv[1])[:8]
            log and log("    [layerdist] copied host columns by domain (GiB): " +
                        ", ".join(f"{k_} {v / 2 ** 30:.1f}" for k_, v in top))
        if KEEP[0] and _KEPT.get("pool") is not None and _KEPT["pool"].R == ranks:
            pool = _KEPT["pool"]                       # a long-running prover: the ranks stay up
            pool.call("load", [(p,) for p in paths])
        else:
            pool = Pool(paths, gpus, pcs_args)
            if KEEP[0]:
                _KEPT["pool"] = pool
        lap("ranks started")
        us, where = layer.units(doms, ro)
        pc = gpcs.GPCS(tr, True, **pcs_args)
        layer._declare(pc, us, rk)
        caps = {}
        rku = {u: rk(u) for u in us}
        for c in pool.all("commit", us, rku):
            caps.update(c)
        for u in us:
            pc.commit_caps(u, caps[u])
        lap("commit")
        layer.check_logup(doms)                    # (D1, as layer.prove)
        tr.grind_bytes(layer.LOGUP_GRIND)
        Z, beta = tr.challenge(), tr.challenge(layer.NBETA)
        Zh, bh = np.asarray(Z), np.asarray(beta)
        seed = tr.seed()
        labels = [layer.rank_label(r) for r in range(ranks)]
        res = pool.call("prove", [(Zh, bh, seed, labels[r]) for r in range(ranks)])
        for lb, f in zip(labels, res):
            tr.add_fork(lb, f)
        tr.join(labels)
        lap("domains + open")
        owner = {}
        for r, ex in enumerate(pool.all("export_ucs")):
            for (u, c), e in ex.items():
                pc.ucs[(u, c)] = UC(pc.units[u], c, e["rho"], e["alpha"], e["y"],
                                    None if e["v"] is None else e["v"].cuda())
                owner[u] = r
        G8 = gops(DO)
        FT = {"p3": 0.0, "p4": 0.0, "p5": 0.0}          # the finish step's rank passes (wall seconds, summed)

        def p3(provider, r_, mc, NV, pus):
            t_ = time.time()
            for ws in pool.all("p3", r_, mc, NV):
                for k, w in ws.items():
                    pc.ucs[k].w = w.cuda()
            FT["p3"] += time.time() - t_

        def p4(provider, classes, pus):
            t_ = time.time()
            Hs = {c: G8.zeros(1 << c) for c in classes}
            args = []
            for r in range(ranks):
                sc = {k: pc.ucs[k].sc for k in pc.ucs
                      if owner.get(k[0]) == r and getattr(pc.ucs[k], "sc", None) is not None}
                args.append((sc, classes))
            for Hr in pool.call("p4", args):
                for c, h in Hr.items():
                    Hs[c] = G8.add(Hs[c], h.cuda())
            FT["p4"] += time.time() - t_
            return Hs

        def p5(provider, qs, NV, last):
            t5 = time.time()
            out, tout = {}, {}
            for o, t_ in pool.all("p5", qs, NV, last):
                out.update(o)
                tout.update(t_)
            FT["p5"] += time.time() - t5
            return out, tout
        pc.p3_pass, pc.p4_pass, pc.p5_pass = p3, p4, p5
        pc.finish(lambda skip=None: iter(()))
        lap("finish")
        T.update({f"finish {k}": v for k, v in FT.items()})
    finally:
        t1 = time.time()
        if pool is not None:
            if KEEP[0] and _KEPT.get("pool") is pool:
                pool.post("release", [()] * pool.R)    # the ranks' replies collected at the pool's next use
            else:
                pool.close()
        _remove_later(d)
        T["release"] = time.time() - t1
    if log:
        log("    [layerdist] " + ", ".join(f"{k} {v:.1f}s" for k, v in T.items()))
    return tr
