"""The structure comparison of two layer-1 recordings (scripts/glm_layer1.py record): layer 1's circuit must
not depend on the proof, so two proofs of one model and shape (different statements) must give the same
permutation list, draws, query bits, grinds, roots, pinned words, message order and algebra op DAG;
constants that differ are proof-dependent values that entered the trace untraced.

  python -m scripts.l1_compare CACHE_A CACHE_B"""
import sys
import numpy as np
from zk.recur_glm import cachefile


def same(name, a, b):
    ok = (np.shape(a) == np.shape(b)) and np.array_equal(np.asarray(a), np.asarray(b))
    print(f"  {name:28s} {'same' if ok else 'DIFFERS'} {np.shape(a)}{'' if ok else ' vs ' + str(np.shape(b))}")
    return ok


if __name__ == "__main__":
    A, B = cachefile.load(sys.argv[1]), cachefile.load(sys.argv[2])
    pa, pb = A["plan"], B["plan"]
    ok = True
    print("Poseidon2 structure:")
    for nm in ("ins", "alt", "sel"):
        ok &= same(nm, getattr(pa, nm), getattr(pb, nm))
    ok &= same("draws (ids)", np.concatenate([i for i, _ in pa.draws]) if pa.draws else [],
               np.concatenate([i for i, _ in pb.draws]) if pb.draws else [])
    ok &= same("query ids", pa.qids, pb.qids)
    ok &= same("grinds", [b for _, b in pa.grinds], [b for _, b in pb.grinds])
    ok &= same("roots", [(m, s) for _, m, s in pa.roots], [(m, s) for _, m, s in pb.roots])
    ok &= same("pinned messages", sorted(pa.pinned), sorted(pb.pinned))
    ok &= all(same(f"pinned words {m}", pa.pinned[m], pb.pinned[m]) for m in sorted(pa.pinned) if m in pb.pinned)
    oa, ob = [(tuple(p), i) for p, i in A["order"]], [(tuple(p), i) for p, i in B["order"]]
    print(f"  {'message order':28s} {'same' if oa == ob else 'DIFFERS'} ({len(oa):,} messages)")
    ok &= oa == ob
    ga, gb = A["g"].ops, B["g"].ops
    print("algebra op DAG:")
    for nm in ("k", "d", "a", "b", "s"):
        ok &= same(f"ops.{nm}", np.frombuffer(getattr(ga, nm), dtype=np.int8 if nm in "kd" else np.int64),
                   np.frombuffer(getattr(gb, nm), dtype=np.int8 if nm in "kd" else np.int64))
    ca, cb = np.frombuffer(ga.cpool, dtype=np.int64), np.frombuffer(gb.cpool, dtype=np.int64)
    if ca.shape == cb.shape:
        nd = int((ca != cb).sum())
        sites = A.get("sites")
        if nd and sites is not None:      # the const ops whose limbs differ, by call site (record with ALG_SITES=1)
            import collections
            k, aa = np.frombuffer(ga.k, dtype=np.int8), np.frombuffer(ga.a, dtype=np.int64)
            dd = np.frombuffer(ga.d, dtype=np.int8)
            bad = np.flatnonzero(ca != cb)
            ci = np.flatnonzero(k == 0)
            off = 8 * aa[ci]                 # a const's limbs: cpool[8 a : 8 a + D]
            o = np.argsort(off, kind="stable")
            off, ci = off[o], ci[o]
            hit = set()
            for b_ in bad:
                j = np.searchsorted(off, b_, side="right") - 1
                if j >= 0 and off[j] <= b_ < off[j] + 8:
                    hit.add(int(ci[j]))
            cnt = collections.Counter(sites[i] for i in hit)
            for st_, n in cnt.most_common(30):
                print(f"    {n:7,}  {st_}")
        print(f"  constant pool               {'same' if nd == 0 else f'{nd:,} of {len(ca):,} limbs differ'}")
        ok &= nd == 0
    else:
        print(f"  constant pool               DIFFERS in size {ca.shape} vs {cb.shape}")
        ok = False
    print("STRUCTURE", "SAME" if ok else "DIFFERS")
