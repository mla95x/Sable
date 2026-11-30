"""Compact saved fork segments (segrec.Rows: only the permutation rows merge() reads), in place.

  python -m scripts.seg_compact SEG.pkl ..."""
import os
import sys
import numpy as np
from zk.recur_glm import cachefile, segrec


def compact(path):
    s = cachefile.load(path)
    if s["main"] or isinstance(s["ins"], segrec.Rows):
        print(f"{path}: skipped")
        return
    names, own = s["tagnames"], set(s["own"])
    ownt = np.array([len(t) == 1 and t[0] in own for t in names], dtype=bool)
    maint = np.array([t == () for t in names], dtype=bool)
    tags = s["tags"]
    keep = ownt[tags]
    keep[np.flatnonzero(maint[tags])[:8]] = True
    idx = np.flatnonzero(keep)
    for k in ("ins", "alt", "sel", "spg"):       # spg: the sponge tags (p2chip.coverage), when recorded
        if k in s:
            s[k] = segrec.Rows(np.asarray(s[k]), idx)
    before = os.path.getsize(path + ".bufs")
    cachefile.save(s, path + ".c")
    del s
    for e in ("", ".bufs"):
        os.replace(path + ".c" + e, path + e)
    print(f"{path}: {before / 2**30:.1f} -> {os.path.getsize(path + '.bufs') / 2**30:.1f} GiB, kept {len(idx):,} rows")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        compact(p)
