"""Rewrite saved caches/segments with zstd buffers (cachefile ZK_CACHE_ZSTD format), in place; files already
compressed are skipped.  Each file is replaced only once its compressed copy is on disk (resumable).

  python -m scripts.cache_zstd PATH ..."""
import os
import sys
import time
from zk.recur_glm import cachefile


def convert(path):
    with open(path, "rb") as f:
        if f.read(8) == cachefile._ZMAGIC:
            return print(f"{path}: compressed")
    t0 = time.time()
    before = os.path.getsize(path) + os.path.getsize(path + ".bufs")
    obj = cachefile.load(path)
    cachefile.save(obj, path + ".z", compress=True)
    back = cachefile.load(path + ".z")          # check: it loads
    del obj, back
    for e in (".bufs", ""):                        # .bufs first: the header names the format
        os.replace(path + ".z" + e, path + e)
    after = os.path.getsize(path) + os.path.getsize(path + ".bufs")
    print(f"{path}: {before / 2**30:.1f} -> {after / 2**30:.2f} GiB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        convert(p)
