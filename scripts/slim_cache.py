"""Drop the structure memos that are rebuilt from others (algchip's lin_pub, src_pub: only their narrowed
columns are used per proof) from a saved layer cache or per-shape plans file, in place.

  python -m scripts.slim_cache PATH ..."""
import os
import sys
from zk.recur_glm import cachefile

DROP = ("lin_pub", "src_pub")


def slim(path):
    R = cachefile.load(path)
    ap = R.get("ap")
    m = getattr(ap, "_memo", {}) if ap is not None else {}
    gone = [k for k in DROP if m.pop(k, None) is not None]
    if not gone:
        print(f"{path}: nothing to drop")
        return
    before = os.path.getsize(path) + os.path.getsize(path + ".bufs")
    cachefile.save(R, path + ".slim")
    del R
    for e in ("", ".bufs"):
        os.replace(path + ".slim" + e, path + e)
    after = os.path.getsize(path) + os.path.getsize(path + ".bufs")
    print(f"{path}: dropped {gone}, {before / 2**30:.1f} -> {after / 2**30:.1f} GiB")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        slim(os.path.realpath(p))
