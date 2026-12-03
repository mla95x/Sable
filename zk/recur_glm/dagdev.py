"""The recursive verifier's op DAG evaluated on the GPU (layer-1 build, ZK_L1GPU): same inputs as
alg.evaluate_fast (alg.eval_inputs), one kernel launch per dependency level, values bit-identical to the
host core (zk/cuda/dagdev.cu is a port of vc_eval_dag).

The DAG of a full-scale verifier is shallow (about 10^4 levels for 1.5-1.7 x 10^8 nodes at 4K tokens), so
the evaluation is a few hundred milliseconds of GPU time; the levels are computed per proof on the host
(a linear pass, since the statement's selector operands change b for sacc and spick)."""
import ctypes
import os
import subprocess
import time
import numpy as np
import cupy as cp
from ..field import P
from .. import kern
from . import alg

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LIB = []
_FN = []
BLOCK = 256


def _lib():
    if not _LIB:
        src = os.path.join(_HERE, "cuda", "l1depth.c")
        d = os.path.join(os.path.expanduser("~"), ".cache", "zk_l1depth")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, f"l1depth_{int(os.path.getmtime(src))}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}"
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src])
            os.replace(tmp, so)
        L = ctypes.CDLL(so)
        for f in (L.l1_dag_levels, L.l1_perm_levels):
            f.restype = ctypes.c_int64
        L.l1_level_order.restype = None
        _LIB.append(L)
    return _LIB[0]


def _fn():
    if not _FN:
        _FN.append(kern.file_module("dagdev.cu", 8).get_function("dag_level"))
    return _FN[0]


def _p(a):
    return ctypes.c_void_p(a.ctypes.data)


def level_order(kind, a, b):
    """(order int32 (n,), offsets int64 (levels + 1,)): nodes grouped by dependency level."""
    L = _lib()
    n = len(kind)
    kind = np.ascontiguousarray(kind, dtype=np.int8)
    a = np.ascontiguousarray(a, dtype=np.int64)
    b = np.ascontiguousarray(b, dtype=np.int64)
    lv = np.empty(n, dtype=np.int32)
    mx = L.l1_dag_levels(ctypes.c_int64(n), _p(kind), _p(a), _p(b), _p(lv))
    off = np.empty(mx + 2, dtype=np.int64)
    order = np.empty(n, dtype=np.int32)
    L.l1_level_order(ctypes.c_int64(n), _p(lv), ctypes.c_int64(mx), _p(off), _p(order))
    return order, off


STREAM_CHUNK = int(os.environ.get("ZK_DAG_CHUNK", str(1 << 28)))   # streamed mode: operand entries per upload


def _stream_needed(n):
    """The per-node operands do not fit beside the values on the card (or n >= 2^31: int32 ids)."""
    if os.environ.get("ZK_DAG_STREAM"):
        return os.environ["ZK_DAG_STREAM"] != "0"
    if n >= 2**31:
        return True
    free, _ = cp.cuda.Device().mem_info
    return n * (8 * 4 + 1 + 1 + 4 + 4 + 8 + 4) > 0.85 * free


NARROW = int(os.environ.get("ZK_DAG_NARROW", "512"))      # levels at most this wide (two passes of a block): runs per launch


def _run_levels(off, dO, dk, dD, dA, dB, dS, dv, T=None):
    """Levels 1 .. len(off) - 2 in order: each run of consecutive narrow levels (<= NARROW nodes) by one block
    (dag_levels_block: one launch, not one per level: layer 2's 1.9M mostly narrow levels were launch-bound),
    the wide levels one launch each (dag_level).  ZK_DAG_BLOCKRUNS=0: one launch per level."""
    fn = _fn()
    L = len(off) - 1
    if os.environ.get("ZK_DAG_BLOCKRUNS", "1") == "0":
        for l in range(1, L):
            lo_, hi_ = int(off[l]), int(off[l + 1])
            if hi_ > lo_:
                fn(((hi_ - lo_ + BLOCK - 1) // BLOCK,), (BLOCK,),
                   (dO, np.int64(lo_), np.int64(hi_), dk, dD, dA, dB, dS, dv))
        return
    if not _FNB:
        _FNB.append(kern.file_module("dagdev.cu", 8).get_function("dag_levels_block"))
    fb = _FNB[0]
    doff = cp.asarray(np.ascontiguousarray(off, dtype=np.int64))
    w = np.diff(off)
    narrow = w <= NARROW
    nl = 0
    l = 1
    while l < L:
        if narrow[l]:
            l2 = l + 1
            while l2 < L and narrow[l2]:
                l2 += 1
            fb((1,), (BLOCK,), (dO, doff, np.int64(l), np.int64(l2), dk, dD, dA, dB, dS, dv))
            l = l2
        else:
            lo_, hi_ = int(off[l]), int(off[l + 1])
            fn(((hi_ - lo_ + BLOCK - 1) // BLOCK,), (BLOCK,),
               (dO, np.int64(lo_), np.int64(hi_), dk, dD, dA, dB, dS, dv))
            l += 1
        nl += 1
    if T is not None:
        T["levels"] = L - 1
        T["launches"] = nl


_FNB = []
_FNBP32 = []


def _fn_pos():
    if not _FNP:
        _FNP.append(kern.file_module("dagdev.cu", 8).get_function("dag_level_pos"))
    return _FNP[0]


_FNP = []


def evaluate_stream(kind, Dn, a, b, sc, val, asr, keep=False, T=None):
    """The level-by-level evaluation with only the values resident on the card: the operands of each group of
    levels (in level order, at most STREAM_CHUNK entries unless one level is larger) uploaded in turn
    (dag_level_pos reads them by position).  Node ids as uint32 (a full GLM's 2.17e9 nodes)."""
    T = {} if T is None else T
    n = len(kind)
    assert n < 2**32
    t = time.time()
    lo_, hi_ = int(val.min()), int(val.max())
    assert lo_ >= 0 and hi_ < P, f"non-canonical input value in [{lo_}, {hi_}]"
    order, off = level_order(kind, a, b)
    ou = order.view(np.uint32)
    T["levels"] = time.time() - t
    t = time.time()
    dv = cp.asarray(val.astype(np.uint32))
    del val
    T["upload"] = time.time() - t
    t = time.time()
    fn = _fn_pos()
    nl = len(off) - 1
    l = 1                                             # level 0: constants and sources, given
    th = 0.0
    while l < nl:
        p0 = int(off[l])
        e = l + 1
        while e < nl and int(off[e + 1]) - p0 <= STREAM_CHUNK:
            e += 1
        p1 = int(off[e])
        if p1 > p0:
            th0 = time.time()
            idx = ou[p0:p1]
            dO = cp.asarray(order[p0:p1])
            dk = cp.asarray(np.ascontiguousarray(kind[idx], dtype=np.int8))
            dD = cp.asarray(np.ascontiguousarray(Dn[idx], dtype=np.int8))
            dA = cp.asarray(np.ascontiguousarray(a[idx], dtype=np.int64))
            dB = cp.asarray(np.ascontiguousarray(b[idx], dtype=np.int64))
            dS = cp.asarray(np.ascontiguousarray(sc[idx], dtype=np.int64))
            th += time.time() - th0
            for m in range(l, e):
                lo, hi = int(off[m]) - p0, int(off[m + 1]) - p0
                if hi > lo:
                    fn(((hi - lo + BLOCK - 1) // BLOCK,), (BLOCK,),
                       (dO, np.int64(lo), np.int64(hi), dk, dD, dA, dB, dS, dv))
            del dO, dk, dD, dA, dB, dS
        l = e
    cp.cuda.Device().synchronize()
    T["kernel+stream"] = time.time() - t
    T["host gathers"] = th
    T["levels_n"] = nl
    t = time.time()
    dv = dv.reshape(n, 8)
    if len(asr):
        bad = []
        A_ = np.asarray(asr, dtype=np.int64)
        for s in range(0, len(A_), STREAM_CHUNK):
            da = cp.asarray(A_[s:s + STREAM_CHUNK])
            bad += (s + cp.flatnonzero((dv[da[:, 0]] != dv[da[:, 1]]).any(axis=1))).get().tolist()
            del da
    else:
        bad = []
    if keep:
        V = dv.view(cp.int32)
    else:
        V = dv.get()
    del dv
    cp.get_default_memory_pool().free_all_blocks()
    T["download"] = time.time() - t
    return V, bad


def _tgather(arr, idx):
    """arr[idx] by torch on the host (multithreaded; numpy's fancy indexing is one thread)."""
    import torch
    return torch.from_numpy(arr).index_select(0, torch.from_numpy(idx)).numpy()


PLAN = os.environ.get("ZK_DAG_PLAN", "0") == "1"
NONE32 = np.uint32(0xFFFFFFFF)


def _levels(kind, a, b):
    L = _lib()
    lv = np.empty(len(kind), dtype=np.int32)
    mx = L.l1_dag_levels(ctypes.c_int64(len(kind)), _p(np.ascontiguousarray(kind, dtype=np.int8)),
                         _p(np.ascontiguousarray(a, dtype=np.int64)), _p(np.ascontiguousarray(b, dtype=np.int64)), _p(lv))
    return lv, int(mx)


def _u32(x):
    """int64 node ids (-1: none) as uint32 (0xFFFFFFFF: none)."""
    x = np.asarray(x, dtype=np.int64)
    return np.where(x < 0, np.int64(0xFFFFFFFF), x).astype(np.uint32)


class StreamPlan:
    """evaluate_dev's per-shape work done once (kept on the DAG: a long-running prover's later proofs skip it):
    a level order valid for every statement (a selector op, whose operand the statement picks from its list, is
    placed above all of its list's nodes), the operands in that order (uint32 node ids, scalars), the positions
    of the selector ops (patched per statement) and the constants' values."""

    def __init__(self, g, log=None):
        t0 = time.time()
        kind, Dn, a, b, sc, (cn, crow), srcs, asr = alg._dag_arrays(g)
        K = alg._KIND
        n = len(kind)
        assert n < 2**32 - 1
        sel = np.flatnonzero((kind == K["sacc"]) | (kind == K["spick"]))
        _, _, A0, B0, _ = g.ops.arrays()
        lid = np.where(kind[sel] == K["sacc"], B0[sel], A0[sel]).astype(np.int64)
        ul = np.unique(lid)
        lens = np.array([len(g.lists[l]) for l in ul.tolist()], dtype=np.int64)
        flat = np.concatenate([np.asarray(g.lists[l], dtype=np.int64) for l in ul.tolist()]) if len(ul) and lens.sum() \
            else np.zeros(0, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]) if len(ul) else np.zeros(0, dtype=np.int64)
        b2 = np.array(b, dtype=np.int64)
        b2[sel] = -1
        for it in range(64):                          # a selector above its list's highest node, to a fixed point
            lv, mx = _levels(kind, a, b2)
            best = np.full(len(ul), -1, dtype=np.int64)
            ne = lens > 0
            if len(flat):
                L_ = lv[flat]
                seg = np.repeat(np.arange(len(ul)), lens)
                o = np.lexsort((L_, seg))               # per list, ascending level: its last entry is the highest
                last = np.cumsum(lens)[ne] - 1
                best[ne] = flat[o[last]]
            nb = best[np.searchsorted(ul, lid)]
            if np.array_equal(nb, b2[sel]):
                break
            b2[sel] = nb
        else:
            raise RuntimeError("stream plan: selector levels did not converge")
        order, off = level_order(kind, a, b2)
        del b2, lv
        ou = order.view(np.uint32).astype(np.int64)
        self.order, self.off = order.view(np.uint32), off
        self.kind, self.Dn = _tgather(kind, ou), _tgather(Dn, ou)
        self.A = _u32(_tgather(np.asarray(a, dtype=np.int64), ou))
        self.B = _u32(_tgather(np.asarray(b, dtype=np.int64), ou))
        self.S = _tgather(np.asarray(sc, dtype=np.int64), ou).astype(np.uint32)
        is_sel = np.zeros(n, dtype=bool)
        is_sel[sel] = True
        self.sel_pos = np.flatnonzero(is_sel[ou])
        self.sel_node = ou[self.sel_pos]
        del ou, is_sel
        pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8) if len(g.ops.cpool) \
            else np.zeros((0, 8), np.int64)
        self.cn = np.asarray(cn, dtype=np.int64)
        pv = pool[np.asarray(crow, dtype=np.int64)]
        assert pv.size == 0 or (int(pv.min()) >= 0 and int(pv.max()) < P), "non-canonical constant"
        self.cv = pv.astype(np.uint32)
        self.n, self.asr = n, asr
        if log:
            log(f"    [build] stream plan (once per shape) {time.time() - t0:.1f}s: {len(off) - 1:,} levels, "
                f"{len(sel):,} selector ops, {it + 1} level passes")


class SourcePlan:
    """source_scatter's per-shape part: the scatter targets (node * 8 + limb) of every source in one array, the
    gather positions of the message and draw words (from the shape's message and draw sizes), the keys' values;
    and the selector ops' list positions (sel_operands vectorized: per statement only block_order per key)."""

    def __init__(self, g, sel_node, msgs, draws):
        from .msgflat import words
        kind, Dn, a, b, sc, _, srcs, asr = alg._dag_arrays(g)
        tgt = lambda r: np.asarray(r[:, 0], dtype=np.int64) * 8 + np.asarray(r[:, 1], dtype=np.int64)
        self.parts = []                                   # (kind, rows) in the order of sidx
        idx = []
        m = srcs["m"]
        if len(m):
            _, off = words(msgs)
            self.moff = off.copy()
            self.mpos = off[m[:, 2]] + m[:, 3]
            idx.append(tgt(m))
            self.parts.append("m")
        x = srcs["x"]
        if len(x):
            _, doff = alg.flat_draws(draws)
            self.doff = np.asarray(doff).copy()
            self.xpos = self.doff[x[:, 2]] + x[:, 3]
            idx.append(tgt(x))
            self.parts.append("x")
        self.q = srcs["q"]
        if len(self.q):
            idx.append(tgt(self.q))
            self.parts.append("q")
        self.s = srcs["s"]
        if len(self.s):
            idx.append(tgt(self.s))
            self.parts.append("s")
        self.p = srcs["p"]
        if len(self.p):
            idx.append(tgt(self.p))
            self.parts.append("p")
        k = srcs["k"]
        if len(k):
            self.kval = np.asarray(k[:, 2], dtype=np.int64)
            idx.append(tgt(k))
            self.parts.append("k")
        self.sidx = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
        self.strkeys = list(g.ops.strkeys)
        # selector ops (in the plan's order sel_node)
        K = alg._KIND
        _, _, A0, B0, S0 = g.ops.arrays()
        sn = np.asarray(sel_node, dtype=np.int64)
        self.is_sacc = kind[sn] == K["sacc"]
        lid = np.where(self.is_sacc, B0[sn], A0[sn]).astype(np.int64)
        self.selj = np.asarray(S0[sn], dtype=np.int64)
        ul = np.unique(lid)
        lens = np.array([len(g.lists[l]) for l in ul.tolist()], dtype=np.int64)
        self.lflat = np.concatenate([np.asarray(g.lists[l], dtype=np.int64) for l in ul.tolist()]) \
            if len(ul) and lens.sum() else np.zeros(1, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64) if len(ul) else np.zeros(0, np.int64)
        self.lstart = starts[np.searchsorted(ul, lid)] if len(ul) else np.zeros(0, np.int64)
        sks = [g.ops.lskey[int(l)] for l in ul.tolist()]
        self.skeys = sorted(set(sks), key=repr)
        skidx = np.array([self.skeys.index(x) for x in sks], dtype=np.int64)
        self.selsk = skidx[np.searchsorted(ul, lid)] if len(ul) else np.zeros(0, np.int64)

    def values(self, msgs, draws, qs, st):
        import torch
        from .msgflat import words
        tg = lambda arr, pos: torch.from_numpy(arr).index_select(0, torch.from_numpy(pos)).numpy()
        out = []
        T = getattr(self, "T", None)                      # sub-step times (evaluate_plan's log line)
        t = time.time()
        for c in self.parts:
            if c == "m":
                Wm, off = words(msgs)
                assert np.array_equal(off, self.moff), "message sizes differ from the plan's"
                out.append(tg(Wm, self.mpos))
            elif c == "x":
                flat, doff = alg.flat_draws(draws)
                assert np.array_equal(np.asarray(doff), self.doff), "draw sizes differ from the plan's"
                out.append(tg(np.asarray(flat, dtype=np.int64), self.xpos))
            elif c == "q":
                out.append((np.asarray(qs, dtype=np.int64)[self.q[:, 2]] >> self.q[:, 3]) & 1)
            elif c == "s":
                v = np.zeros(len(self.s), dtype=np.int64)
                for key in np.unique(self.s[:, 2]).tolist():
                    r = self.s[:, 2] == key
                    arr = np.asarray(st[self.strkeys[key]], dtype=np.int64)
                    v[r] = (arr[self.s[r, 3] // 32] >> (self.s[r, 3] % 32)) & 1
                out.append(v)
            elif c == "p":
                v = np.zeros(len(self.p), dtype=np.int64)
                for key in np.unique(self.p[:, 2]).tolist():
                    r = self.p[:, 2] == key
                    v[r] = np.asarray(st[self.strkeys[key]], dtype=np.int64)[self.p[r, 3]] % P
                out.append(v)
            else:
                continue                                  # the constants: kept in place in self._buf (below)
            if T is not None:
                T[f"src:{c}"] = time.time() - t
                t = time.time()
        # one buffer per shape, the constant sources (the largest part, the same for every proof) written and
        # range-checked once at its end; per proof only the other sources (self.nvar values) are written
        nk = len(self.kval) if "k" in self.parts else 0
        nv = sum(len(v) for v in out)
        buf = getattr(self, "_buf", None)
        if buf is None or buf.size != nv + nk:
            buf = np.empty(nv + nk, dtype=np.int64)
            if nk:
                buf[nv:] = self.kval
                assert int(buf[nv:].min()) >= 0 and int(buf[nv:].max()) < P, "non-canonical constant source"
            self._buf = buf
        self.nvar = nv
        o = 0
        for v in out:
            buf[o:o + len(v)] = v
            o += len(v)
        svals = buf
        if T is not None:
            T["src:concat"] = time.time() - t
            t = time.time()
        # selector operands
        n = len(self.selj)
        scv, bv = np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64)
        for u, skey in enumerate(self.skeys):
            perm, keep, end = alg.block_order(st, skey)
            r = self.selsk == u
            ra = r & self.is_sacc
            j = self.selj[ra]
            scv[ra] = keep[j]
            bv[ra] = self.lflat[self.lstart[ra] + perm[j]]
            rp = r & ~self.is_sacc
            e = end[self.selj[rp]]
            bv[rp] = np.where(e >= 0, self.lflat[self.lstart[rp] + np.maximum(e, 0)], -1)
        if T is not None:
            T["src:selectors"] = time.time() - t
        return svals, scv, bv


def stream_plan(g, log=None):
    pl = getattr(g, "_splan", None)
    if pl is None:
        pl = g._splan = StreamPlan(g, log)
    return pl


_FNP32 = []


def evaluate_plan(g, msgs, draws, qs=None, statement=None, keep=False, T=None, log=None):
    """evaluate_dev from the shape's StreamPlan: per proof only the sources, the selector operands of this
    statement (patched into the plan's arrays) and the level-by-level kernel over contiguous uploads."""
    T = {} if T is None else T
    t = time.time()
    pl = stream_plan(g, log)
    T["plan"] = time.time() - t
    t = time.time()
    st = statement or g.rt.statement
    if getattr(pl, "src", None) is None:
        pl.src = SourcePlan(g, pl.sel_node, msgs, draws)
        T["src:plan"] = time.time() - t
    pl.src.T = T
    svals, scv, bv = pl.src.values(msgs, draws, qs, st)
    sidx = pl.src.sidx
    if len(pl.sel_node):
        pl.S[pl.sel_pos] = scv.astype(np.uint32)
        pl.B[pl.sel_pos] = _u32(bv)
    T["sources"] = time.time() - t
    t = time.time()
    n = pl.n
    dv = cp.zeros(n * 8, dtype=cp.uint32)
    dv2 = dv.reshape(n, 8)
    for s0 in range(0, len(pl.cn), STREAM_CHUNK // 8):
        dv2[cp.asarray(pl.cn[s0:s0 + STREAM_CHUNK // 8])] = cp.asarray(pl.cv[s0:s0 + STREAM_CHUNK // 8])
    nv = getattr(pl.src, "nvar", svals.size)          # the constants at the end were checked when kept
    assert nv == 0 or (int(svals[:nv].min()) >= 0 and int(svals[:nv].max()) < P), "non-canonical source value"
    T["sources n"] = len(sidx)
    T["of them constant"] = len(sidx) - nv
    if os.environ.get("ZK_SRC_PIN", "1") != "0":
        # per shape: the target indices and the constant values as uint32 in pinned host memory (DMA uploads);
        # per proof only the other values are written into it
        pin = getattr(pl.src, "_pin", None)
        if pin is None or pin[0].shape[0] != len(sidx):
            import cupyx
            si = cupyx.empty_pinned((len(sidx),), dtype=np.int64)
            si[:] = sidx
            sv = cupyx.empty_pinned((len(sidx),), dtype=np.uint32)
            sv[nv:] = svals[nv:]
            pl.src._pin = pin = (si, sv)
        si, sv = pin
        sv[:nv] = svals[:nv]
        for s0 in range(0, len(si), STREAM_CHUNK):
            dv[cp.asarray(si[s0:s0 + STREAM_CHUNK])] = cp.asarray(sv[s0:s0 + STREAM_CHUNK])
    else:
        for s0 in range(0, len(sidx), STREAM_CHUNK):
            dv[cp.asarray(sidx[s0:s0 + STREAM_CHUNK])] = cp.asarray(svals[s0:s0 + STREAM_CHUNK].astype(np.uint32))
    del sidx, svals
    cp.cuda.Device().synchronize()
    T["values on the card"] = time.time() - t
    t = time.time()
    if not _FNP32:
        _FNP32.append(kern.file_module("dagdev.cu", 8).get_function("dag_level_pos32"))
    fn = _FNP32[0]
    off = pl.off
    nl = len(off) - 1
    l = 1
    while l < nl:
        p0 = int(off[l])
        e = l + 1
        while e < nl and int(off[e + 1]) - p0 <= STREAM_CHUNK:
            e += 1
        p1 = int(off[e])
        if p1 > p0:
            dO, dk, dD = cp.asarray(pl.order[p0:p1]), cp.asarray(pl.kind[p0:p1]), cp.asarray(pl.Dn[p0:p1])
            dA, dB, dS = cp.asarray(pl.A[p0:p1]), cp.asarray(pl.B[p0:p1]), cp.asarray(pl.S[p0:p1])
            if os.environ.get("ZK_DAG_BLOCKRUNS", "1") == "0":
                for m in range(l, e):
                    lo, hi = int(off[m]) - p0, int(off[m + 1]) - p0
                    if hi > lo:
                        fn(((hi - lo + BLOCK - 1) // BLOCK,), (BLOCK,), (dO, np.int64(lo), np.int64(hi), dk, dD, dA, dB, dS, dv))
            else:                                     # runs of narrow levels in one block launch (_run_levels)
                if not _FNBP32:
                    _FNBP32.append(kern.file_module("dagdev.cu", 8).get_function("dag_levels_block_pos32"))
                oc = np.asarray(off[l:e + 1], dtype=np.int64) - p0       # this chunk's level offsets, relative
                doc = cp.asarray(oc)
                narrow = np.diff(oc) <= NARROW
                m = 0
                while m < e - l:
                    if narrow[m]:
                        m2 = m + 1
                        while m2 < e - l and narrow[m2]:
                            m2 += 1
                        _FNBP32[0]((1,), (BLOCK,), (dO, doc, np.int64(m), np.int64(m2), dk, dD, dA, dB, dS, dv))
                        m = m2
                    else:
                        lo, hi = int(oc[m]), int(oc[m + 1])
                        fn(((hi - lo + BLOCK - 1) // BLOCK,), (BLOCK,), (dO, np.int64(lo), np.int64(hi), dk, dD, dA, dB, dS, dv))
                        m += 1
                del doc
            del dO, dk, dD, dA, dB, dS
        l = e
    cp.cuda.Device().synchronize()
    T["kernel+stream"] = time.time() - t
    T["levels_n"] = nl
    t = time.time()
    bad = []
    asr = pl.asr
    if len(asr):
        A_ = np.asarray(asr, dtype=np.int64)
        for s0 in range(0, len(A_), STREAM_CHUNK):
            da = cp.asarray(A_[s0:s0 + STREAM_CHUNK])
            bad += (s0 + cp.flatnonzero((dv2[da[:, 0]] != dv2[da[:, 1]]).any(axis=1))).get().tolist()
            del da
    V = dv2.view(cp.int32) if keep else dv2.get()
    del dv, dv2
    cp.get_default_memory_pool().free_all_blocks()
    T["asserts"] = time.time() - t
    return V, bad


def evaluate_dev(g, msgs, draws, qs=None, statement=None, keep=False, T=None):
    """evaluate_stream with the node values built on the card: zeros, the constants (pool rows) and this
    proof's sources scattered in, never an (n, 8) host array or its upload (a full GLM's is 139 GB); the
    operands gathered in level order by torch on the host.  The selector operands of this statement are
    written into b and sc for the evaluation and restored after."""
    T = {} if T is None else T
    t = time.time()
    kind, Dn, a, b, sc, (cn, crow), srcs, asr = alg._dag_arrays(g)
    sidx, svals, so = alg.source_scatter(g, msgs, draws, qs, statement)
    T["sources"] = time.time() - t
    n = len(kind)
    assert n < 2**32
    saved = None
    if so:                                            # this statement's selector operands, restored below (before the levels: they are operands)
        pi = np.fromiter(so.keys(), dtype=np.int64)
        if not (b.flags.writeable and sc.flags.writeable):   # (read-only buffers of a loaded structure)
            b, sc = b.copy(), sc.copy()
        saved = (pi, b[pi].copy(), sc[pi].copy())
        b[pi] = [v[1] for v in so.values()]
        sc[pi] = [v[0] for v in so.values()]
    t = time.time()
    order, off = level_order(kind, a, b)
    ou = order.view(np.uint32).astype(np.int64)
    T["levels"] = time.time() - t
    t = time.time()
    dv = cp.zeros(n * 8, dtype=cp.uint32)
    dv2 = dv.reshape(n, 8)
    pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8) if len(g.ops.cpool) else np.zeros((0, 8), np.int64)
    for s0 in range(0, len(cn), STREAM_CHUNK // 8):
        c = np.asarray(cn[s0:s0 + STREAM_CHUNK // 8], dtype=np.int64)
        pv = pool[np.asarray(crow[s0:s0 + STREAM_CHUNK // 8], dtype=np.int64)]
        assert pv.size == 0 or (int(pv.min()) >= 0 and int(pv.max()) < P), "non-canonical constant"
        dv2[cp.asarray(c)] = cp.asarray(pv.astype(np.uint32))
    assert svals.size == 0 or (int(svals.min()) >= 0 and int(svals.max()) < P), "non-canonical source value"
    for s0 in range(0, len(sidx), STREAM_CHUNK):
        dv[cp.asarray(sidx[s0:s0 + STREAM_CHUNK])] = cp.asarray(svals[s0:s0 + STREAM_CHUNK].astype(np.uint32))
    del sidx, svals
    cp.cuda.Device().synchronize()
    T["values on the card"] = time.time() - t
    t = time.time()
    fn = _fn_pos()
    nl = len(off) - 1
    l, th = 1, 0.0
    try:
        while l < nl:
            p0 = int(off[l])
            e = l + 1
            while e < nl and int(off[e + 1]) - p0 <= STREAM_CHUNK:
                e += 1
            p1 = int(off[e])
            if p1 > p0:
                th0 = time.time()
                idx = ou[p0:p1]
                dO = cp.asarray(order[p0:p1])
                dk = cp.asarray(_tgather(kind, idx))
                dD = cp.asarray(_tgather(Dn, idx))
                dA = cp.asarray(_tgather(a, idx))
                dB = cp.asarray(_tgather(b, idx))
                dS = cp.asarray(_tgather(sc, idx))
                th += time.time() - th0
                for m in range(l, e):
                    lo, hi = int(off[m]) - p0, int(off[m + 1]) - p0
                    if hi > lo:
                        fn(((hi - lo + BLOCK - 1) // BLOCK,), (BLOCK,),
                           (dO, np.int64(lo), np.int64(hi), dk, dD, dA, dB, dS, dv))
                del dO, dk, dD, dA, dB, dS
            l = e
        cp.cuda.Device().synchronize()
    finally:
        if saved is not None:
            b[saved[0]], sc[saved[0]] = saved[1], saved[2]
    T["kernel+stream"] = time.time() - t
    T["host gathers"] = th
    T["levels_n"] = nl
    t = time.time()
    bad = []
    if len(asr):
        A_ = np.asarray(asr, dtype=np.int64)
        for s0 in range(0, len(A_), STREAM_CHUNK):
            da = cp.asarray(A_[s0:s0 + STREAM_CHUNK])
            bad += (s0 + cp.flatnonzero((dv2[da[:, 0]] != dv2[da[:, 1]]).any(axis=1))).get().tolist()
            del da
    V = dv2.view(cp.int32) if keep else dv2.get()
    del dv, dv2
    cp.get_default_memory_pool().free_all_blocks()
    T["asserts"] = time.time() - t
    return V, bad


def evaluate_gpu(g, msgs, draws, qs=None, statement=None, log=None, keep=False):
    """alg.evaluate_fast on the GPU: (values (n, 8) uint32, indices of failing assertions); keep: the values stay
    on the device (a cupy array (n, 8) int32) instead of being copied to the host."""
    T = {}
    if _stream_needed(len(alg._dag_arrays(g)[0])):     # the node values built on the card, operands streamed
        if PLAN:
            V, bad = evaluate_plan(g, msgs, draws, qs, statement, keep=keep, T=T, log=log)
        else:
            V, bad = evaluate_dev(g, msgs, draws, qs, statement, keep=keep, T=T)
        if log:
            log(f"    [build] node values on the GPU ({'stream plan' if PLAN else 'built on the card'}, streamed operands): " + ", ".join(
                f"{k} {v:.2f}s" if isinstance(v, float) else f"{k} {v}" for k, v in T.items()))
        return V, bad
    t = time.time()
    kind, Dn, a, b, sc, val, asr = alg.eval_inputs(g, msgs, draws, qs, statement)
    T["inputs"] = time.time() - t
    n = len(kind)
    if False:
        V, bad = evaluate_stream(kind, Dn, a, b, sc, val, asr, keep=keep, T=T)
        if log:
            log("    [build] node values on the GPU (streamed operands): " + ", ".join(
                f"{k} {v:.2f}s" if isinstance(v, float) else f"{k} {v}" for k, v in T.items()))
        return V, bad
    assert n < 2**31
    t = time.time()
    # every given value (constants, sources) must already be canonical: the device stores u32 limbs
    lo, hi = int(val.min()), int(val.max())
    assert lo >= 0 and hi < P, f"non-canonical input value in [{lo}, {hi}]"
    order, off = level_order(kind, a, b)
    T["levels"] = time.time() - t
    t = time.time()
    dv = cp.asarray(val.astype(np.uint32))
    del val
    dk, dD = cp.asarray(np.ascontiguousarray(kind, dtype=np.int8)), cp.asarray(np.ascontiguousarray(Dn, dtype=np.int8))
    dA, dB = cp.asarray(a.astype(np.int32)), cp.asarray(b.astype(np.int32))
    dS = cp.asarray(np.ascontiguousarray(sc, dtype=np.int64))
    dO = cp.asarray(order)
    cp.cuda.Device().synchronize()
    T["upload"] = time.time() - t
    t = time.time()
    fn = _fn()
    for l in range(1, len(off) - 1):                  # level 0: constants and sources, given
        lo_, hi_ = int(off[l]), int(off[l + 1])
        if hi_ > lo_:
            fn(((hi_ - lo_ + BLOCK - 1) // BLOCK,), (BLOCK,),
               (dO, np.int64(lo_), np.int64(hi_), dk, dD, dA, dB, dS, dv))
    cp.cuda.Device().synchronize()
    T["kernel"] = time.time() - t
    T["levels_n"] = len(off) - 1
    t = time.time()
    del dk, dD, dA, dB, dS, dO
    if len(asr):
        da = cp.asarray(asr)
        bad = cp.flatnonzero((dv[da[:, 0]] != dv[da[:, 1]]).any(axis=1)).get()
        del da
    else:
        bad = np.zeros(0, dtype=np.int64)
    if keep:
        V = dv.view(cp.int32)
    else:
        V = dv.get()
    del dv
    cp.get_default_memory_pool().free_all_blocks()
    T["download"] = time.time() - t
    if log:
        log("    [build] node values on the GPU: " + ", ".join(
            f"{k} {v:.2f}s" if isinstance(v, float) else f"{k} {v}" for k, v in T.items()))
    return V, list(bad)


# ------------------------------------------------------------------ per-shape inputs (ZK_L1PREP)
_SRCS = ("m", "x", "q", "s", "p", "k")


def shape_arrays(g, prep):
    """The per-shape arrays of the DAG evaluation, saved under prep/dag (memory-mapped on later proofs): kinds,
    D, operands, scalars (before the statement's selector operands), constant nodes and their values, the
    source limbs per kind, the assertions."""
    d = os.path.join(prep, "dag")
    names = ["kind", "Dn", "a", "b", "sc", "cn", "cval", "asr"] + [f"src_{c}" for c in _SRCS]
    from . import codeid
    codeid.guard_dir(prep, f"the per-shape preparation {prep}")  # the parent first: dag/ written before a skeleton capture
    codeid.guard_dir(d, f"the per-shape graph arrays {d}")       # also covers derived, lv_*, sc32 below
    if not os.path.exists(os.path.join(d, "done")):
        kind, Dn, a, b, sc, (cn, crow), srcs, asr = alg._dag_arrays(g)
        pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8) if len(g.ops.cpool) else np.zeros((0, 8), np.int64)
        cval = pool[crow]
        assert cval.size == 0 or (cval.min() >= 0 and cval.max() < P)
        arrs = dict(kind=np.asarray(kind, np.int8), Dn=np.asarray(Dn, np.int8), a=np.asarray(a, np.int32),
                    b=np.asarray(b, np.int32), sc=np.asarray(sc, np.int64), cn=np.asarray(cn, np.int64),
                    cval=cval.astype(np.uint32), asr=np.asarray(asr, np.int64).reshape(-1, 2),
                    **{f"src_{c}": np.asarray(srcs[c], np.int64).reshape(-1, 4) for c in _SRCS})
        for k, v in arrs.items():
            np.save(os.path.join(d, f"{k}.npy"), v)
        os.sync()                               # the arrays on disk before the marker (power-offs)
        open(os.path.join(d, "done"), "w").close()
        # saved: the build reads them from prep (below); the in-memory copies (the source rows are the largest) would
        # otherwise stay cached on g for the rest of the process
        del arrs, kind, Dn, a, b, sc, cn, crow, srcs, asr, cval, pool
        if hasattr(g, "_arr"):
            del g._arr
    return _Arrays(d, names)


class _Arrays(dict):
    """Per-shape arrays of prep/dag by name, each loaded (l1prep.keep_load, pinned) when first used: a proof built
    from a preparation reads the derived gathers (_derived) and never the source rows they came from (src_m, src_x,
    src_k), which a long-running prover (cachefile.KEEP) would otherwise read whole into page-locked memory and
    keep.  The same arrays, read from the same files."""

    def __init__(self, d, names):
        super().__init__()
        self.d, self.names = d, tuple(names)

    def __missing__(self, k):
        if k not in self.names:
            raise KeyError(k)
        from .l1prep import keep_load
        v = self[k] = keep_load(os.path.join(self.d, f"{k}.npy"), pin=True)
        return v


_DERIVED = ("tg_m", "m_key", "m_idx", "tg_x", "x_d", "x_j", "tg_k", "val_k")


def _tg_dtype(n):
    """Target flat indices node * 8 + limb: int32 while they fit (half the upload), else int64 (4x4K and up)."""
    return np.int32 if n * 8 < 2**31 else np.int64


def _derived(prep, S, n):
    """Per-shape gather arrays of the source values, derived once from the src_* arrays (prep/dag/derived):
    target indices (node * 8 + limb, _tg_dtype) and, per source, the message / draw coordinates; the constant
    sources' values (src_k, the largest) as uint32."""
    d = os.path.join(prep, "dag")
    if not os.path.exists(os.path.join(d, "derived")):
        tg = lambda r: (r[:, 0] * 8 + r[:, 1]).astype(_tg_dtype(n))
        m, x, k = (np.asarray(S[f"src_{c}"]) for c in "mxk")
        assert len(k) == 0 or (k[:, 2].min() >= 0 and k[:, 2].max() < P)
        arrs = dict(tg_m=tg(m), m_key=m[:, 2].astype(np.int32), m_idx=m[:, 3].astype(np.int32), tg_x=tg(x),
                    x_d=x[:, 2].astype(np.int32), x_j=x[:, 3].astype(np.int32), tg_k=tg(k),
                    val_k=k[:, 2].astype(np.uint32))
        for kk, v in arrs.items():
            np.save(os.path.join(d, f"{kk}.npy"), v)
        os.sync()
        open(os.path.join(d, "derived"), "w").close()
    from .l1prep import keep_load
    return {kk: keep_load(os.path.join(d, f"{kk}.npy")) for kk in _DERIVED}


def _source_values(g, S, Dv, msgs, draws, qs, statement, dev=False):
    """[(target flat indices node * 8 + limb, values)] of every source limb of this proof (alg.eval_inputs),
    gathered with the per-shape arrays Dv (_derived); the constant sources last, with their stored values.
    dev: the message and draw sources (the large ones) are gathered on the device (uint32 cupy values)."""
    from .msgflat import words
    out = []
    if dev:
        for key, (A, ko, ki) in (("tg_m", (lambda: words(msgs), "m_key", "m_idx")),
                                 ("tg_x", (lambda: alg.flat_draws(draws), "x_d", "x_j"))):
            if len(Dv[key]):
                W, off = A()
                dW = cp.asarray(np.asarray(W).astype(np.uint32))          # gathered values are checked below
                v = dW[cp.asarray(np.asarray(off, dtype=np.int64))[cp.asarray(Dv[ko])] + cp.asarray(Dv[ki])]
                del dW
                assert int(v.max()) < P, "non-canonical source value"
                out.append((Dv[key], v))
    else:
        if len(Dv["tg_m"]):
            W, off = words(msgs)
            out.append((Dv["tg_m"], W[off[np.asarray(Dv["m_key"])] + np.asarray(Dv["m_idx"])]))
        if len(Dv["tg_x"]):
            flat, off = alg.flat_draws(draws)
            out.append((Dv["tg_x"], flat[off[np.asarray(Dv["x_d"])] + np.asarray(Dv["x_j"])]))
    tg = lambda r: (r[:, 0] * 8 + r[:, 1]).astype(_tg_dtype(len(S["kind"])))
    q = np.asarray(S["src_q"])
    if len(q):
        out.append((tg(q), (np.asarray(qs, dtype=np.int64)[q[:, 2]] >> q[:, 3]) & 1))
    st = statement or g.rt.statement
    for c, f in (("s", lambda arr, r: (arr[r[:, 3] // 32] >> (r[:, 3] % 32)) & 1),
                 ("p", lambda arr, r: arr[r[:, 3]] % P)):
        rows = np.asarray(S[f"src_{c}"])
        for key in np.unique(rows[:, 2]) if len(rows) else []:
            r = rows[rows[:, 2] == key]
            out.append((tg(r), f(np.asarray(st[g.ops.strkeys[key]], dtype=np.int64), r)))
    for _, v in out:
        if isinstance(v, np.ndarray):
            assert v.size == 0 or (v.min() >= 0 and v.max() < P), "non-canonical source value"
    out.append((Dv["tg_k"], Dv["val_k"]))
    return out


def _levels_cached(prep, S, b, so):
    """level_order for this proof's operands b (or a function returning them, called only if the levels are
    recomputed), reusing the first proof's levels (prep/dag/lv_*) when they are
    still a valid layering: only the statement's selector nodes (so) change operands, so the cached levels hold
    if each of them is above its new operand; else they are recomputed (and not saved)."""
    d = os.path.join(prep, "dag")
    fs = [os.path.join(d, f"lv_{k}.npy") for k in ("level", "order", "off")]
    if all(os.path.exists(f) for f in fs):
        from .l1prep import keep_load
        lv, order, off = (keep_load(f, pin=True) for f in fs)
        idx = np.fromiter(so.keys(), dtype=np.int64) if so else np.zeros(0, np.int64)
        bi = np.array([v[1] for v in so.values()], dtype=np.int64) if so else np.zeros(0, np.int64)
        ok = bi < 0
        ok[~ok] = np.asarray(lv)[bi[~ok]] < np.asarray(lv)[idx[~ok]]
        if ok.all():
            return order, off, "cached"
        b = b() if callable(b) else b
        return (*level_order(S["kind"], np.asarray(S["a"], dtype=np.int64), b.astype(np.int64)), "recomputed")
    b = b() if callable(b) else b
    L = _lib()
    n = len(S["kind"])
    kind = np.ascontiguousarray(S["kind"], dtype=np.int8)
    lv = np.empty(n, dtype=np.int32)
    a64 = np.ascontiguousarray(S["a"], dtype=np.int64)          # referenced until the call returns
    b64 = np.ascontiguousarray(b, dtype=np.int64)
    mx = L.l1_dag_levels(ctypes.c_int64(n), _p(kind), _p(a64), _p(b64), _p(lv))
    del a64, b64
    off = np.empty(mx + 2, dtype=np.int64)
    order = np.empty(n, dtype=np.int32)
    L.l1_level_order(ctypes.c_int64(n), _p(lv), ctypes.c_int64(mx), _p(off), _p(order))
    for f, v in zip(fs, (lv, order, off)):
        np.save(f + ".tmp.npy", v)
        os.sync()
        os.replace(f + ".tmp.npy", f)
    return order, off, "saved"


def _sc32(prep, S):
    """The scalar operands as uint32 (all below p; per shape, prep/dag/sc32.npy), else the int64 array."""
    f = os.path.join(prep, "dag", "sc32.npy")
    if not os.path.exists(f):
        sc = np.asarray(S["sc"])
        if sc.size and (sc.min() < 0 or sc.max() >= P):
            return S["sc"]
        np.save(f + ".tmp.npy", sc.astype(np.uint32))
        os.sync()
        os.replace(f + ".tmp.npy", f)
    from .l1prep import keep_load
    return keep_load(f, pin=True)


def evaluate_prep(g, prep, msgs, draws, qs=None, statement=None, log=None):
    """evaluate_gpu(keep=True) from the per-shape arrays in prep: only the source values and the statement's
    selector operands are computed per proof; the value array is filled on the device."""
    T = {}
    t = time.time()
    S = shape_arrays(g, prep)
    T["shape arrays"] = time.time() - t
    t = time.time()
    n = len(S["kind"])
    srcs = _source_values(g, S, _derived(prep, S, n), msgs, draws, qs, statement, dev=True)
    so = alg.sel_operands(g, statement or g.rt.statement)     # the statement's selector operands: patched on the device
    idx = np.fromiter(so.keys(), dtype=np.int64) if so else np.zeros(0, np.int64)
    s_sc = np.array([v[0] for v in so.values()], dtype=np.int64) if so else np.zeros(0, np.int64)
    s_b = np.array([v[1] for v in so.values()], dtype=np.int64) if so else np.zeros(0, np.int64)

    def b_host():
        b = np.array(S["b"])
        b[idx] = s_b
        return b
    T["sources"] = time.time() - t
    t = time.time()
    order, off, how = _levels_cached(prep, S, b_host, so)
    T[f"levels ({how})"] = time.time() - t
    t = time.time()
    dv = cp.zeros(n * 8, dtype=cp.uint32)
    cn = cp.asarray(S["cn"])
    dv.reshape(n, 8)[cn] = cp.asarray(S["cval"])
    del cn
    for tg, vs in srcs:
        if len(tg):
            dv[cp.asarray(tg)] = vs if isinstance(vs, cp.ndarray) else cp.asarray(np.asarray(vs).astype(np.uint32, copy=False))
    del srcs
    dv = dv.reshape(n, 8)
    dk, dD = cp.asarray(S["kind"]), cp.asarray(S["Dn"])
    dA, dB = cp.asarray(S["a"]), cp.asarray(S["b"])
    dS, dO = cp.asarray(_sc32(prep, S)).astype(cp.int64), cp.asarray(order)   # scalars below p: half the upload
    if len(idx):
        di = cp.asarray(idx)
        dB[di] = cp.asarray(s_b.astype(dB.dtype))
        dS[di] = cp.asarray(s_sc.astype(dS.dtype))
        del di
    cp.cuda.Device().synchronize()
    T["upload"] = time.time() - t
    t = time.time()
    _run_levels(np.asarray(off), dO, dk, dD, dA, dB, dS, dv, T)
    cp.cuda.Device().synchronize()
    T["kernel"] = time.time() - t
    del dk, dD, dA, dB, dS, dO
    asr = S["asr"]
    if len(asr):
        da = cp.asarray(asr)
        bad = cp.flatnonzero((dv[da[:, 0]] != dv[da[:, 1]]).any(axis=1)).get()
        del da
    else:
        bad = np.zeros(0, dtype=np.int64)
    cp.get_default_memory_pool().free_all_blocks()
    if log:
        log("    [build] node values on the GPU (per-shape inputs): " + ", ".join(f"{k} {v:.2f}s" for k, v in T.items()))
    return dv.view(cp.int32), list(bad)
