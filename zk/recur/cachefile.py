"""Layer-1 structure caches (scripts/layer1_cached.py, outer_cached.py) with their arrays memory-mapped.

save(obj, path) pickles obj to path with every large contiguous array out of band, in path + ".bufs"
(64-byte aligned, offsets in the pickle's header); load(path) maps that file read-only and hands the
arrays back as views of it.  A 4x4K cache is ~60 GiB: mapped, it is page cache the kernel can drop
instead of resident memory the build has to hold beside the witness.  A cache without a .bufs file
(an older plain pickle) loads as before."""
import mmap
import os
import pickle
import struct
import sys
import numpy as np

_MAGIC = b"L1CACHE1"
_ALIGN = 64
_MIN = 1 << 16          # smaller buffers stay in band


def _numpy_ops(obj):
    """alg.OpStore keeps its op arrays as array.array (not out-of-band picklable): numpy views of them."""
    from .alg import OpStore
    seen = set()

    def walk(o):
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, OpStore):
            for k, v in vars(o).items():
                if type(v).__name__ == "array" and hasattr(v, "typecode"):
                    setattr(o, k, np.frombuffer(v, dtype=np.dtype(v.typecode)) if len(v)
                            else np.zeros(0, dtype=np.dtype(v.typecode)))
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif hasattr(o, "__dict__") and not isinstance(o, type) and not isinstance(o, np.ndarray):
            for v in vars(o).values():
                walk(v)
    walk(obj)


def save(obj, path):
    _numpy_ops(obj)
    bufs = []

    def cb(pb):
        m = pb.raw()
        if m.nbytes < _MIN:
            return True                  # in band
        bufs.append(m)
        return False
    body = pickle.dumps(obj, protocol=5, buffer_callback=cb)
    offs, off = [], 0
    with open(path + ".bufs", "wb") as f:
        for m in bufs:
            pad = -off % _ALIGN
            f.write(b"\0" * pad)
            off += pad
            offs.append((off, m.nbytes))
            f.write(m)
            off += m.nbytes
    with open(path, "wb") as f:
        f.write(_MAGIC + struct.pack("<Q", len(offs)))
        f.write(np.array(offs, dtype=np.int64).reshape(-1, 2).tobytes())
        f.write(body)


def load(path):
    with open(path, "rb") as f:
        head = f.read(len(_MAGIC))
        if head != _MAGIC:                # an older plain pickle
            f.seek(0)
            return pickle.load(f)
        n, = struct.unpack("<Q", f.read(8))
        offs = np.frombuffer(f.read(16 * n), dtype=np.int64).reshape(-1, 2)
        body = f.read()
    bufs = []
    if n:
        fd = os.open(path + ".bufs", os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        mv = memoryview(mm)
        bufs = [mv[o:o + nb] for o, nb in offs.tolist()]
    return pickle.loads(body, buffers=bufs)


if __name__ == "__main__":       # python -m zk.recur.cachefile convert OLD NEW
    assert sys.argv[1] == "convert", sys.argv
    sys.path.insert(0, ".")
    import scripts.layer1_cached as L1   # noqa: F401  (classes the pickle names)
    import __main__
    __main__.AlgData, __main__.Stmt = L1.AlgData, L1.Stmt
    save(load(sys.argv[2]), sys.argv[3])
