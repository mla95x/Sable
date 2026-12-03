"""Drop the by-value exports merge() never reads from saved segments (segrec.lookup_values), in place:
a full GLM's are ~10^8 dict entries, most of a segment's load time.  Resumable: the looked-up values are
saved once (DIR/need.pkl), and each segment is marked when filtered.

  python -m scripts.seg_byval DIR"""
import glob
import os
import pickle
import sys
import time
from zk.recur_glm import cachefile, segrec


def main(d):
    files = sorted(glob.glob(os.path.join(d, "seg*.pkl")))
    np_ = os.path.join(d, "need.pkl")
    if not os.path.exists(np_):
        t0 = time.time()
        need = set()
        for f in files:
            need |= segrec.lookup_values([cachefile.load(f)])
        with open(np_ + ".tmp", "wb") as fh:
            pickle.dump(need, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(np_ + ".tmp", np_)
        print(f"{len(need):,} looked-up values, {time.time() - t0:.0f}s", flush=True)
    need = pickle.load(open(np_, "rb"))
    for f in files:
        s = cachefile.load(f)
        if s.get("byval_filtered"):
            continue
        t0 = time.time()
        n0 = len(s.get("byval", {}))
        s["byval"] = {v: n for v, n in s.get("byval", {}).items() if v in need}
        s["byval_filtered"] = True
        k = len(s["byval"])
        cachefile.save(s, f + ".f", compress=True)
        del s
        for e in (".bufs", ""):
            os.replace(f + ".f" + e, f + e)
        print(f"{os.path.basename(f)}: byval {n0:,} -> {k:,}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
