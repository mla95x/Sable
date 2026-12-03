"""Structural check of a recorded layer-1 circuit (no proof needed): every bit product in the query checks
(alg.fold_checks_traced bitprod: twiddle factors and domain points) must start from the constant 1 scaled by
its factor, never from a source.  A random-looking constant start is linked to any equal value, e.g. a
message element of the recorded proof (segmented merge, segrec.merge_alg_vec), and the circuit then rejects
every other proof's query checks.

  python -m scripts.l1_bitprod_check CACHE"""
import sys
import time
import collections
import numpy as np


def main(cache):
    from zk.recur_glm import cachefile, alg
    from zk.recur_glm.alg import _KIND as K
    t0 = time.time()
    R = cachefile.load(cache)
    g = R["ap"].g
    kind, Dn, a, b, sc, (cn, crow), srcs, asr = alg._dag_arrays(g)
    kind, a, b = np.asarray(kind), np.asarray(a), np.asarray(b)
    print(f"loaded {time.time() - t0:.0f}s, {len(kind):,} nodes", flush=True)
    qn = np.unique(np.asarray(srcs["q"])[:, 0])
    bm = np.flatnonzero(kind == K["bmul"])
    bm = bm[np.isin(b[bm], qn)]                                  # steps on a query bit
    bm = bm[kind[a[bm]] == K["smul"]]                            # bitprod's bmul(smul(node, fac - 1), bit)
    j = a[a[bm]]
    for _ in range(64):                                          # down the add chain to its start
        s = kind[j] == K["add"]
        if not s.any():
            break
        j[s] = a[j[s]]
    starts = np.unique(j)
    ks = kind[starts]
    cnt = collections.Counter(alg._KNAME[int(x)] for x in ks)
    print(f"bit-product steps {len(bm):,}, distinct starts {len(starts):,}: {dict(cnt)}")
    ok = True
    sm = starts[ks == K["smul"]]
    if len(sm):
        one_ok = kind[a[sm]] == K["const"]
        print(f"  smul starts on a constant: {int(one_ok.sum()):,} of {len(sm):,}")
        ok &= bool(one_ok.all())
    bad = starts[(ks != K["smul"]) & (ks != K["const"])]
    if len(bad):
        ms = np.asarray(srcs["m"])
        hit = np.isin(ms[:, 0], bad)
        print(f"  FAIL: {len(bad):,} starts are not constants ({int(hit.sum()):,} message-element limbs), e.g.",
              [(int(r[0]), R["order"][int(r[2])], int(r[3])) for r in ms[hit][:3]])
        ok = False
    print("bitprod check:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
