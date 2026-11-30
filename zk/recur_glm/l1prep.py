"""Per-shape precomputation of the layer-1 build (ZK_L1PREP=DIR).

The fixed columns of layer 1 (ids, multiplicities, flags, constant limbs: every public column that is not
statement data) depend only on the model and shape; their caps are the layer-1 verification key.  The host
build recomputes them from the plan tables for every proof.  capture() runs the domain builders once with a
proof's witness and writes the fixed columns to DIR, with a skeleton of the domains in which every column is
a descriptor: ("F", file) a fixed column, ("W", path) a witness column (its entry in the witness dicts W, WA),
("S",) statement data.  assemble() builds a proof's domains from the skeleton: fixed columns memory-mapped
from DIR, witness columns from this proof's W and WA, and the statement data recomputed (the p2pub and algsel
domains, which are small, and the algsrc sv columns).  Witness columns that are not a witness-dict entry are
an error, never mistaken for fixed ones."""
import os
import pickle
import time
import numpy as np
from ..field import P
from .. import domain as dm
from . import trxchip as T, p2chip as PC, algchip as AC, layer
from .lazycol import LazyCol

SKEL = "skeleton.pkl"
RECOMPUTED = ("p2pub", "algsel")                 # statement domains rebuilt for every proof


def _leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _leaves(v, path + (i,))
    elif isinstance(obj, (np.ndarray, LazyCol)):
        yield path, obj


def _get(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def _host_fixed(a):
    """A fixed column as the host build stores it (trxchip._dev with HOST): canonical, narrowed."""
    a = np.asarray(a)
    if a.dtype.kind in "iub" and (a.size == 0 or (int(a.min()) >= 0 and int(a.max()) < P)):
        return T._narrow(a) if a.dtype not in (np.uint8, np.uint16) else a
    return T._narrow((np.asarray(a, dtype=np.int64) % P).astype(np.int32))


def capture(plan, ap, W, WA, label, statement, store, log=print):
    """Write the fixed columns of this shape and the skeleton to store (a new directory)."""
    from . import codeid
    codeid.guard_dir(store, f"the layer-1 preparation {store}")   # stamped before the first fixed column (K3)
    ids = {id(v): ("p2",) + p for p, v in _leaves(W)}
    ids.update({id(v): ("alg",) + p for p, v in _leaves(WA)})
    orig = dm.Domain.col
    nf = [0, 0]
    t0 = time.time()

    last = [None]

    def col(self, name, data=None, kind=dm.FULL, c=0, shared=False, role="commit"):
        if self.name != last[0]:                         # progress (a 16K capture runs ~20 min)
            last[0] = self.name
            log(f"  [prep] capturing {self.name} ({time.time() - t0:.0f}s)")
        if data is not None:
            r = layer._role(self, dm.Column(name, kind, c, shared, role, None))
            if r == "w":
                key = ids.get(id(data))
                assert key is not None, f"witness column {self.name}.{name} is not a witness-dict entry"
                data = ("W", key)
            elif r == "f":
                a = _host_fixed(data)
                fn = f"f{nf[0]}.npy"
                np.save(os.path.join(store, fn), a)
                nf[0] += 1
                nf[1] += a.nbytes
                data = ("F", fn)
            else:
                data = ("S",)
        return orig(self, name, data, kind, c, shared, role)
    T.CAPTURE[0] = True
    dm.Domain.col = col
    try:
        doms = PC.domains(plan, W, label) + AC.domains(ap, WA, statement=statement)
    finally:
        dm.Domain.col = orig
        T.CAPTURE[0] = False
    os.sync()                                   # the fixed columns on disk before the skeleton marks them done
    with open(os.path.join(store, SKEL + ".tmp"), "wb") as f:
        pickle.dump(doms, f, protocol=5)
        f.flush()
        os.fsync(f.fileno())
    from . import codeid
    codeid.write(store)                         # before the skeleton: a skeleton under no stamp is never this code's
    os.replace(os.path.join(store, SKEL + ".tmp"), os.path.join(store, SKEL))
    log(f"  [prep] captured {len(doms)} domains, {nf[0]} fixed columns ({nf[1] / 2**30:.1f} GiB) in "
        f"{time.time() - t0:.0f}s")
    return store


_KEPT = {}


def _pinned(a):
    """a copied into page-locked host memory (CuPy's pinned pool): its uploads run at full bus speed.  a itself
    when there is no card."""
    try:
        import cupy as cp
        if a.size == 0 or cp.cuda.runtime.getDeviceCount() == 0:
            return a
        mem = cp.cuda.alloc_pinned_memory(a.nbytes)
    except Exception:                       # noqa: BLE001
        return a
    b = np.frombuffer(mem, dtype=a.dtype, count=a.size).reshape(a.shape)
    b[...] = a
    return b


def keep_load(path, pin=False):
    """np.load of a per-shape preparation array: memory-mapped when it is in /dev/shm (tmpfs pages stay; layer 1's
    ranks map them by reference), else, in a long-running prover (cachefile.KEEP), read whole into RAM once and
    kept by (path, mtime, size): file pages on disk were evicted at each proof's layer-1 memory peak and the outer
    layers then faulted their ~22 GB back at ~90 MB/s (16K layer 2: 60 + 82 s instead of 17 + 15 s).
    ZK_PREP_RAM=0: always memory-mapped.  pin: the kept copy in page-locked memory (arrays uploaded to the card at
    every proof, the outer layers' DAG arrays; ZK_PREP_PIN=0: pageable)."""
    from . import cachefile
    rp = os.path.realpath(path)
    if rp.startswith("/dev/shm/") or not cachefile.KEEP[0] or os.environ.get("ZK_PREP_RAM", "1") == "0":
        return np.load(path, mmap_mode="r")
    st = os.stat(rp)
    key = (rp, st.st_mtime_ns, st.st_size)
    a = _KEPT.get(key)
    if a is None:
        a = np.load(rp)
        if pin and os.environ.get("ZK_PREP_PIN", "1") != "0":
            a = _pinned(a)
        a.setflags(write=False)                   # as the read-only map it replaces
        _KEPT[key] = a
    return a


def assemble(plan, ap, W, WA, label, statement, store):
    """This proof's domains (unsplit) from the skeleton in store."""
    from . import codeid
    codeid.check_dir(store, f"the layer-1 skeleton {store}")
    with open(os.path.join(store, SKEL), "rb") as f:
        doms = pickle.load(f)
    data = {"p2": W, "alg": WA}
    sv = None
    out = []
    for d in doms:
        if d.name in RECOMPUTED:
            out.append(PC.pub_domain(plan, label, True) if d.name == "p2pub" else
                       AC.sel_domain(ap, WA["sel"], statement=statement))
            assert [c.name for c in out[-1].cols] == [c.name for c in d.cols]
            continue
        for c in d.cols:
            desc = c.data
            if desc is None:
                continue
            if desc[0] == "F":
                c.data = keep_load(os.path.join(store, desc[1]))
            elif desc[0] == "W":
                c.data = T._dev(_get(data, desc[1]))
            else:
                assert d.name == "algsrc" and c.name.startswith("sv"), (d.name, c.name)
                stv = statement if statement is not None else ap.g.rt.statement
                if T.HOST[0] and T.STORE[0] is None and os.environ.get("ZK_SV_SCATTER", "1") != "0":
                    if sv is None:                  # _dev's narrow host columns, scattered directly
                        sv = AC.statement_columns(ap, stv, d.n)
                    c.data = sv[int(c.name[2:])]
                    continue
                if sv is None:
                    v = AC.statement_values(ap, stv)
                    sv = np.zeros((4, 1 << d.n), dtype=np.int64)       # limb-major: each column contiguous
                    sv[:, :len(v)] = np.asarray(v).T
                c.data = T._dev(sv[int(c.name[2:])])
        out.append(d)
    return out
