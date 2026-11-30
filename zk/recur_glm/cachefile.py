"""Layer-1 structure caches (scripts/layer1_cached_glm.py, outer_cached.py) with their arrays memory-mapped.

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
_PIECE = 256 << 20      # parallel reads and writes of zstd buffers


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


_ZMAGIC = b"L1CACHEZ"     # buffers as zstd frames (ZK_CACHE_ZSTD=1 or compress=True): loaded into memory


def save(obj, path, compress=None):
    if compress is None:
        compress = os.environ.get("ZK_CACHE_ZSTD") == "1"
    if compress:
        return _save_z(obj, path)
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
        f.flush()
        os.fsync(f.fileno())             # on disk before a rename makes it the saved file (power-offs)
    with open(path, "wb") as f:
        f.write(_MAGIC + struct.pack("<Q", len(offs)))
        f.write(np.array(offs, dtype=np.int64).reshape(-1, 2).tobytes())
        f.write(body)
        f.flush()
        os.fsync(f.fileno())


def _save_z(obj, path):
    """The recorder's arrays are small integers and indices: zstd level 1 keeps ~5% (segments read 20x faster)."""
    import zstandard as zstd
    from concurrent.futures import ThreadPoolExecutor
    _numpy_ops(obj)
    bufs = []

    def cb(pb):
        m = pb.raw()
        if m.nbytes < _MIN:
            return True
        bufs.append(m)
        return False
    body = pickle.dumps(obj, protocol=5, buffer_callback=cb)
    comp = lambda m: zstd.ZstdCompressor(level=1, threads=4).compress(m)
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(comp, bufs))
    offs, off = [], 0
    for m, fr in zip(bufs, frames):
        offs.append((off, len(fr), m.nbytes))
        off += len(fr)
    # written by 16 threads in 256 MiB pieces (one writer reached ~190 MB/s on the VM's disk)
    fd = os.open(path + ".bufs", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o664)
    try:
        os.ftruncate(fd, off)
        pieces = [(o + a, memoryview(fr)[a:a + _PIECE]) for (o, _, _), fr in zip(offs, frames)
                  for a in range(0, len(fr), _PIECE)]

        def wr(p):
            pos, mv = p
            while len(mv):
                k = os.pwrite(fd, mv, pos)
                pos, mv = pos + k, mv[k:]
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(wr, pieces))
        os.fsync(fd)
    finally:
        os.close(fd)
    del frames
    with open(path, "wb") as f:
        f.write(_ZMAGIC + struct.pack("<Q", len(offs)))
        f.write(np.array(offs, dtype=np.int64).reshape(-1, 3).tobytes())
        f.write(body)
        f.flush()
        os.fsync(f.fileno())


def _load_z(f, path):
    import zstandard as zstd
    from concurrent.futures import ThreadPoolExecutor
    n, = struct.unpack("<Q", f.read(8))
    offs = np.frombuffer(f.read(24 * n), dtype=np.int64).reshape(-1, 3).tolist()
    body = f.read()
    raw = bytearray(0)
    if n:                               # read by 16 threads in 256 MiB pieces
        size = os.path.getsize(path + ".bufs")
        raw = bytearray(size)
        rv = memoryview(raw)
        fd = os.open(path + ".bufs", os.O_RDONLY)
        try:
            def rd(a):
                pos, end = a, min(a + _PIECE, size)
                while pos < end:
                    k = os.preadv(fd, [rv[pos:end]], pos)
                    if k <= 0:
                        raise EOFError(path + ".bufs")
                    pos += k
            with ThreadPoolExecutor(16) as ex:
                list(ex.map(rd, range(0, size, _PIECE)))
        finally:
            os.close(fd)
    mv = memoryview(raw)

    def dec(o):                         # read-only buffers, as the memory-mapped ones
        off, cn, rn = o
        return zstd.ZstdDecompressor().decompress(mv[off:off + cn], max_output_size=rn)
    with ThreadPoolExecutor(16) as ex:
        bufs = list(ex.map(dec, offs))
    return pickle.loads(body, buffers=bufs)


KEEP = [False]          # a long-running prover (scripts/zkserve.py): loads kept in memory, by path and mtime
_KEPT = {}


def load(path):
    if KEEP[0]:
        key = (os.path.realpath(path), os.path.getmtime(path))
        if key not in _KEPT:
            _KEPT[key] = _load_full(path)
        return _KEPT[key]
    return _load_full(path)


def _load_full(path):
    R = _load(path)
    if isinstance(R, dict) and "__base__" in R:   # a manifest: a structure and memo files (glm_layer1_seg precompute)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:        # the memo files read in parallel with the structure
            fut = ex.submit(_load, R["__base__"])
            memos = list(ex.map(_load, R["__memos__"]))
            B = fut.result()
        for f, c in zip(R["__memos__"], memos):
            name, v = os.path.basename(f), c["v"]
            if "k" in c:                          # one memo entry (a narrowed column) of the algebra plan
                B["ap"].__dict__.setdefault("_memo", {})[c["k"]] = v
            elif name == "plan":
                B["plan"].__dict__.setdefault("_memo", {}).update(v)
            elif name == "dag":
                B["ap"].g._arr = v
            else:
                B["ap"].__dict__.setdefault("_memo", {}).update(v)
        return B
    return R


def _load(path):
    with open(path, "rb") as f:
        head = f.read(len(_MAGIC))
        if head == _ZMAGIC:
            return _load_z(f, path)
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


if __name__ == "__main__":       # python -m zk.recur_glm.cachefile convert OLD NEW
    assert sys.argv[1] == "convert", sys.argv
    sys.path.insert(0, ".")
    import scripts.layer1_cached_glm as L1   # noqa: F401  (classes the pickle names)
    import __main__
    __main__.AlgData, __main__.Stmt = L1.AlgData, L1.Stmt
    save(load(sys.argv[2]), sys.argv[3])
