"""Re-save cachefiles whose arrays went in band (ndarray subclasses before trxchip.Reduced pickled out of
band): zstd, arrays out of band.  Files with a small header are skipped (resumable).

  python -m scripts.memo_resave FILE ..."""
import os
import sys
import time
from zk.recur_glm import cachefile

LIMIT = 64 << 20


def resave(path):
    if os.path.getsize(path) < LIMIT:
        return
    t0 = time.time()
    before = os.path.getsize(path) + (os.path.getsize(path + ".bufs") if os.path.exists(path + ".bufs") else 0)
    obj = cachefile.load(path)
    cachefile.save(obj, path + ".rs", compress=True)
    del obj
    for e in (".bufs", ""):
        os.replace(path + ".rs" + e, path + e)
    after = os.path.getsize(path) + os.path.getsize(path + ".bufs")
    print(f"{os.path.basename(path)}: {before / 2**30:.1f} -> {after / 2**30:.2f} GiB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        resave(p)
