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
# ZK_L1RESIDENT=1 (l1prep): the per-shape arrays of the DAG evaluation are also read into host memory once per process
# and kept.  Memory-mapped, a build reads them from disk when they left the page cache: for Qwen3-32B at 16K the
# shape's preparation and cache exceed the page cache next to the resident columns, and one resident build took
# 183 s, 148 s of it reading these arrays (q13 run b, 2026-11-24), against 24 to 28 s when they stayed cached.
# The arrays are the same either way: the proofs do not change.
RESIDENT = os.environ.get("ZK_L1RESIDENT") == "1"
_KEPT = {}


def _npy(path):
    """A per-shape array: memory-mapped, or with ZK_L1RESIDENT kept in host memory after its first read."""
    if not RESIDENT:
        return np.load(path, mmap_mode="r")
    key = os.path.abspath(path)
    if key not in _KEPT:
        a = np.load(path)
        a.flags.writeable = False                  # as the memory map: a build must not change the kept array
        _KEPT[key] = a
    return _KEPT[key]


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


def evaluate_gpu(g, msgs, draws, qs=None, statement=None, log=None, keep=False):
    """alg.evaluate_fast on the GPU: (values (n, 8) uint32, indices of failing assertions); keep: the values stay
    on the device (a cupy array (n, 8) int32) instead of being copied to the host."""
    T = {}
    t = time.time()
    kind, Dn, a, b, sc, val, asr = alg.eval_inputs(g, msgs, draws, qs, statement)
    T["inputs"] = time.time() - t
    n = len(kind)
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
        open(os.path.join(d, "done"), "w").close()
        # saved: the build reads them from prep (below); the in-memory copies (the source rows alone are ~16 GiB at
        # 4x4K) would otherwise stay cached on g for the rest of the build (2026-11-27)
        del arrs, kind, Dn, a, b, sc, cn, crow, srcs, asr, cval, pool
        if hasattr(g, "_arr"):
            del g._arr
    return _Arrays(d, names)


class _Arrays(dict):
    """Per-shape arrays of prep/dag by name, each read (_npy) when first used: a proof built from a preparation reads
    the derived gathers and never the source rows they came from (src_m, src_k: ~16 GiB at 4x4K that ZK_L1RESIDENT
    kept in host memory, 2026-11-27)."""

    def __init__(self, d, names):
        super().__init__()
        self.d, self.names = d, tuple(names)

    def __missing__(self, k):
        if k not in self.names:
            raise KeyError(k)
        v = self[k] = _npy(os.path.join(self.d, f"{k}.npy"))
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
        open(os.path.join(d, "derived"), "w").close()
    return {kk: _npy(os.path.join(d, f"{kk}.npy")) for kk in _DERIVED}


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
        lv, order, off = (_npy(f) for f in fs)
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
        os.replace(f + ".tmp.npy", f)
    return _npy(f)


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
    fn = _fn()
    for l in range(1, len(off) - 1):
        lo_, hi_ = int(off[l]), int(off[l + 1])
        if hi_ > lo_:
            fn(((hi_ - lo_ + BLOCK - 1) // BLOCK,), (BLOCK,),
               (dO, np.int64(lo_), np.int64(hi_), dk, dD, dA, dB, dS, dv))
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
