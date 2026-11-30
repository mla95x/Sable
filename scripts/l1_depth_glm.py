"""For the GPU layer-1 build: dependency depths of a recorded layer-1 structure (measurement only).

  ZK_HASH=poseidon2 python -m scripts.l1_depth_glm CACHE [OUT.json]

Reports, for the algebra op DAG and the Poseidon2 permutation list: node counts, the depth (levels of a
level-synchronous evaluation), the level-width distribution and how many levels are narrow (a GPU launch
per level costs about the same for 1 node as for 10^4).  Uses the recorded statement's selector operands."""
import ctypes
import json
import os
import subprocess
import sys
import time
import numpy as np
from zk.recur_glm import cachefile, alg

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _lib():
    src = os.path.join(_HERE, "zk", "cuda", "l1depth.c")
    so = os.path.join(os.environ.get("TMPDIR", "/tmp"), "l1depth.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, src])
    L = ctypes.CDLL(so)
    for f in (L.l1_dag_levels, L.l1_perm_levels):
        f.restype = ctypes.c_int64
    return L


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def profile(level):
    w = np.bincount(level)
    nz = w[w > 0]
    q = np.percentile(nz, [50, 90, 99]) if len(nz) else [0, 0, 0]
    return dict(nodes=int(len(level)), depth=int(len(w) - 1), width_max=int(w.max()), width_median=float(q[0]),
                width_p90=float(q[1]), width_p99=float(q[2]),
                levels_below_1k=int((nz < 1000).sum()), levels_below_32=int((nz < 32).sum()),
                nodes_in_levels_below_1k=int(nz[nz < 1000].sum()))


def main(cache, out=None):
    L = _lib()
    import __main__
    from scripts import layer1_cached_glm as lc        # the cache pickles classes defined there as __main__
    for k, v in vars(lc).items():
        if isinstance(v, type) and v.__module__ == lc.__name__:
            setattr(__main__, k, v)
    t0 = time.time()
    R = cachefile.load(cache)
    print(f"load {time.time() - t0:.0f}s", flush=True)
    res = {"cache": cache}
    ap = R["ap"]
    g = ap.g if hasattr(ap, "g") else ap.plan.g
    kind, Dn, a, b, sc, _, _, _ = alg._dag_arrays(g)
    so = alg.sel_operands(g, R.get("statement") or g.rt.statement)
    if so:
        b = b.copy()
        idx = np.fromiter(so.keys(), dtype=np.int64)
        b[idx] = [v[1] for v in so.values()]
    kind = np.ascontiguousarray(kind, dtype=np.int8)
    a = np.ascontiguousarray(a, dtype=np.int64)
    b = np.ascontiguousarray(b, dtype=np.int64)
    lv = np.zeros(len(kind), dtype=np.int32)
    t0 = time.time()
    L.l1_dag_levels(len(kind), _ptr(kind), _ptr(a), _ptr(b), _ptr(lv))
    res["dag"] = profile(lv)
    res["dag"]["kinds"] = {int(k): int(c) for k, c in zip(*np.unique(kind, return_counts=True))}
    print(f"dag levels {time.time() - t0:.0f}s: {res['dag']}", flush=True)
    del lv, a, b
    plan = R["plan"]
    ref = lambda ids: np.where(plan.cid(ids) < plan.base, plan.cid(ids), plan.base - 1 - plan.cid(ids))
    src = np.ascontiguousarray(ref(plan.ins), dtype=np.int64)
    alt = np.full((plan.N, 16), np.iinfo(np.int64).min, dtype=np.int64)
    has = plan.alt >= 0
    alt[has] = ref(plan.alt[has])
    pl = np.zeros(plan.N, dtype=np.int32)
    t0 = time.time()
    L.l1_perm_levels(plan.N, _ptr(src), _ptr(alt), _ptr(pl))
    res["perm"] = profile(pl)
    print(f"perm levels {time.time() - t0:.0f}s: {res['perm']}", flush=True)
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
