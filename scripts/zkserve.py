"""A long-running prover for the recursion of one model and shape (ZK_HASH=poseidon2): the per-shape data (the
layer-1 structure and its memos, the outer layers' preparations, the statement map, the verification keys,
the compiled kernels) is loaded once and kept, and the layer-1 ranks' processes stay up (zk/recur/layerdist.py);
each main proof then costs only its own work (scripts/glm_outer.py's chain, without the warm repeats and the
layer-1 checkpoint).

  ZK_HASH=poseidon2 python -m scripts.zkserve CACHE OUTROOT K zk PROOF[@SPEC] ...      the proofs in turn
  ZK_HASH=poseidon2 python -m scripts.zkserve CACHE OUTROOT K zk --inbox DIR            requests DIR/*.json:
        {"proof": PATH, "spec": PATH or null, "name": NAME}; DIR/NAME.done is written when the proof is done

Each proof's outputs go to OUTROOT/NAME (the proof file's directory name for the listed proofs)."""
import glob
import json
import os
import sys
import time


def _status():
    """This process's resident memory by kind (GiB) from /proc/self/status, and the host's available memory."""
    out = {}
    try:
        for ln in open("/proc/self/status"):
            k = ln.split(":")[0]
            if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem"):
                out[k] = int(ln.split()[1]) / 2**20
        for ln in open("/proc/meminfo"):
            k = ln.split(":")[0]
            if k in ("MemAvailable", "Shmem"):
                out[k] = int(ln.split()[1]) / 2**20
    except OSError:
        pass
    return out


def kept():
    """What a long-running prover keeps per shape (GiB of arrays where they are arrays): the preparation arrays read
    into memory (l1prep.keep_load), the kept structures (cachefile.KEEP) and model files (glm_outer)."""
    import numpy as np
    from zk.recur_glm import l1prep, cachefile
    import scripts.glm_outer as GO
    return {"prep arrays": sum(getattr(a, "nbytes", 0) for a in l1prep._KEPT.values()) / 2**30,
            "kept structures": len(cachefile._KEPT), "kept model files": len(GO._KEPT)}


def release(log=print):
    """What a proof leaves behind, released before the next (no effect on any proof): its flattened messages and
    the proof data the last request's loader still refers to, the last recording's root, the allocators' caches
    (CuPy's device and pinned pools, torch's device cache and its cache of page-locked host blocks), and the free
    heap (glibc malloc_trim).  ZK_MEMLOG=1: resident memory by kind before and after, and the kept per-shape data
    (without the release, a second 16K request in one process can exceed host memory)."""
    import gc
    from zk.recur_glm import msgflat, p2rec
    before = _status()
    msgflat._LAST[0] = None
    p2rec.ROOT[0] = None
    import scripts.outer_cached_glm as OC
    OC.load_proof = _LOAD0[0] if _LOAD0 else OC.load_proof     # glm_outer's per-request loader holds its data
    gc.collect()
    try:
        import cupy as cp
        import torch
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        for dv in range(torch.cuda.device_count()):
            with torch.cuda.device(dv):
                torch.cuda.empty_cache()
        torch._C._host_emptyCache()        # torch's cached page-locked blocks (staging, pinned uploads) back to the OS
    except Exception:                       # noqa: BLE001
        pass
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    if os.environ.get("ZK_MEMLOG"):
        after = _status()
        log("[zkserve] memory released: " + ", ".join(f"{k} {before.get(k, 0):.0f} -> {after.get(k, 0):.0f} GiB"
                                                    for k in after) + f"; kept {kept()}")


_LOAD0 = []


def gpu_audit(tag, top=12):
    """ZK_GPU_AUDIT=1: what a proof leaves on the cards after release(): used memory per card (nvidia-smi view),
    torch's allocated/reserved, and the largest live CuPy/torch device arrays with what refers to them."""
    import gc
    import subprocess
    import torch
    import cupy as cp
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    print(f"[gpu-audit] {tag}: nvidia-smi MiB {' '.join(smi)}", flush=True)
    for dv in range(torch.cuda.device_count()):
        a, r = torch.cuda.memory_allocated(dv), torch.cuda.memory_reserved(dv)
        if r:
            print(f"[gpu-audit]   torch cuda:{dv} allocated {a / 2**30:.1f} GiB, reserved {r / 2**30:.1f} GiB", flush=True)
    arrs = []
    for o in gc.get_objects():
        try:
            if isinstance(o, cp.ndarray) and o.data.ptr:
                arrs.append((o.nbytes, f"cupy cuda:{o.data.device_id}", o))
            elif isinstance(o, torch.Tensor) and o.is_cuda and o._base is None:
                arrs.append((o.untyped_storage().nbytes(), f"torch {o.device}", o))
        except Exception:                   # noqa: BLE001
            pass
    tot = {}
    for nb, dev, _ in arrs:
        tot[dev] = tot.get(dev, 0) + nb
    print(f"[gpu-audit]   live arrays: {len(arrs)}, " + ", ".join(f"{d} {b / 2**30:.1f} GiB" for d, b in sorted(tot.items())),
          flush=True)

    def owner(o):                           # a short description of what holds o (two referrer levels)
        out = []
        for r in gc.get_referrers(o)[:4]:
            if r is arrs or isinstance(r, list) and len(r) == 3 and r[2] is o:
                continue
            if isinstance(r, dict):
                ks = [k for k, v in r.items() if v is o][:1]
                hold = [h for h in gc.get_referrers(r)[:3] if h is not arrs]
                hn = ",".join(type(h).__name__ + (f"({getattr(h, '__name__', '')})" if hasattr(h, "__name__") else "")
                              for h in hold)
                out.append(f"dict[{ks[0] if ks else '?'}]<-{hn}")
            else:
                out.append(type(r).__name__)
        return "; ".join(out)
    for nb, dev, o in sorted(arrs, key=lambda x: -x[0])[:top]:
        print(f"[gpu-audit]   {nb / 2**30:6.2f} GiB {dev} shape {tuple(o.shape)} {o.dtype} <- {owner(o)}", flush=True)
    del arrs
    gc.collect()


def main(cache, outroot, K, zk, jobs, inbox=None):
    os.environ.setdefault("ZK_WARM", "0")
    os.environ.setdefault("ZK_L1CKPT", "0")
    from zk.recur_glm import cachefile, layerdist
    import scripts.glm_outer as GO
    cachefile.KEEP[0] = True
    layerdist.KEEP[0] = True
    import scripts.outer_cached_glm as OC
    _LOAD0[:] = [OC.load_proof]
    GO.KEEP[0] = True                       # the release, model view and vmodel per file (glm_outer)
    load0 = cachefile.load

    def run(proof, spec, name):
        out = os.path.join(outroot, name)
        t0 = time.time()
        try:
            GO.main(proof, cache, out, K, zk, spec)
        finally:
            cachefile.load = load0              # glm_outer wraps it per call
            release()
            if os.environ.get("ZK_GPU_AUDIT"):
                gpu_audit(name)
        dt = time.time() - t0
        print(f"[zkserve] {name}: {dt:.0f}s", flush=True)
        return dt
    try:
        for proof, spec in jobs:
            run(proof, spec, os.path.basename(os.path.dirname(os.path.abspath(proof))) + f"_{int(time.time())}")
        while inbox:
            for req in sorted(glob.glob(os.path.join(inbox, "*.json"))):
                r = json.load(open(req))
                name = r.get("name") or os.path.splitext(os.path.basename(req))[0]
                if os.path.exists(os.path.join(inbox, name + ".done")):
                    continue
                dt = run(r["proof"], r.get("spec"), name)
                with open(os.path.join(inbox, name + ".done"), "w") as f:
                    f.write(f"{dt:.1f}\n")
            time.sleep(2)
    finally:
        t0 = time.time()
        layerdist.wait_removals()           # the last proofs' shared-memory directories deleted before exit
        print(f"[zkserve] shared memory removed ({time.time() - t0:.1f}s wait)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    cache, outroot, K, zk = a[0], a[1], int(a[2]), a[3] == "zk"
    rest = a[4:]
    if rest and rest[0] == "--inbox":
        main(cache, outroot, K, zk, [], inbox=rest[1])
    else:
        main(cache, outroot, K, zk, [(x.split("@")[0], x.split("@")[1] if "@" in x else None) for x in rest])
