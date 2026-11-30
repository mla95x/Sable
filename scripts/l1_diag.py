"""Which inputs feed layer 1's failing assertions on a proof (another proof of a recorded shape that fails the
recorded verifier): evaluates the DAG and walks the failing assertions' cones back to their leaves.

  ZK_HASH=poseidon2 python -m scripts.l1_diag CACHE PROOF SPECJSON [NBAD]"""
import os
import sys
import time
import collections
import numpy as np


def log(*a):
    print(*a, flush=True)


def cone(kind, a, b, so, roots, n, limit=5_000_000):
    """Nodes reachable backward from roots (sel operands patched in so)."""
    from zk.recur_glm.alg import _KIND as K
    seen = np.zeros(n, dtype=bool)
    fr = np.unique(np.asarray(roots, dtype=np.int64))
    out = []
    while len(fr) and sum(len(x) for x in out) < limit:
        fr = fr[(fr >= 0) & ~seen[fr]]
        seen[fr] = True
        out.append(fr)
        k = kind[fr]
        nxt = []
        two = np.isin(k, [K["add"], K["sub"], K["mul"], K["bmul"]])
        one = np.isin(k, [K["emb"], K["neg"], K["inv"], K["smul"]])
        nxt += [a[fr[two | one]], b[fr[two]]]
        sel = np.isin(k, [K["sacc"], K["spick"]])
        for i in fr[sel].tolist():
            if kind[i] == K["sacc"]:
                nxt.append(np.array([a[i]]))
            if i in so:
                nxt.append(np.array([so[i][1]]))
        fr = np.unique(np.concatenate(nxt)) if nxt else np.zeros(0, np.int64)
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def main(cache, proof_path, specjson, nbad=200):
    from zk import proofio
    from zk.recur_glm import cachefile, p2rec, alg, p2chip as PC
    from zk.recur_glm.dagdev import evaluate_dev
    from zk.recur_glm.alg import _KIND as K
    from scripts.glm_layer1 import inputs, statement, label_of
    t0 = time.time()
    R = cachefile.load(cache)
    log(f"loaded {time.time() - t0:.0f}s")
    order = R["order"]
    proof = proofio.load_proof(open(proof_path, "rb").read())
    _, rel, _, toks, targets = inputs(specjson)
    st, label = statement(toks, targets), label_of(rel, toks, targets)
    msgs = p2rec.flatten(proof, order)
    g = R["ap"].g
    t0 = time.time()
    W = PC.witness(R["plan"], msgs, label)
    log(f"witness {time.time() - t0:.0f}s")
    draws, qs = W["draws"], W["qs"]
    del W
    t0 = time.time()
    V, bad = evaluate_dev(g, msgs, draws, qs, st, keep=False)
    proof_obj = proof
    log(f"evaluate {time.time() - t0:.0f}s: {len(bad)} failing of {len(g.asserts)} assertions")
    kind, Dn, a, b, sc, (cn, crow), srcs, asr = alg._dag_arrays(g)
    n = len(kind)
    bad = np.asarray(bad, dtype=np.int64)
    if not len(bad):
        bad = np.array([0], dtype=np.int64)          # (a passing proof: served for comparisons)
    log("failing assertion indices: min %d max %d; deciles %s" % (bad.min(), bad.max(),
        np.percentile(bad, np.arange(0, 101, 10)).astype(int).tolist()))
    # runs of consecutive failing indices
    runs = np.split(bad, np.flatnonzero(np.diff(bad) != 1) + 1)
    log(f"{len(runs)} runs; first runs: " + ", ".join(f"{r[0]}+{len(r)}" for r in runs[:30]))
    so = alg.sel_operands(g, st)
    for i in bad[:5].tolist():
        x, y = asr[i]
        log(f"assert {i}: nodes {x} ({alg._KNAME[kind[x]]}) {y} ({alg._KNAME[kind[y]]}); values "
            f"{V[x][:Dn[x]].tolist()} vs {V[y][:Dn[y]].tolist()}")
    cmd = os.environ.get("ZK_DIAG_CMD")              # serve analysis snippets: CMD.py (exec'd here), output CMD.out
    if cmd:
        import io
        import contextlib
        import traceback
        log("serving " + cmd)
        while True:
            if os.path.exists(cmd + ".py"):
                src = open(cmd + ".py").read()
                os.remove(cmd + ".py")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    try:
                        exec(src, dict(globals(), **locals()))
                    except Exception:            # noqa: BLE001
                        traceback.print_exc(file=buf)
                open(cmd + ".tmp", "w").write(buf.getvalue())
                os.replace(cmd + ".tmp", cmd + ".out")
            time.sleep(1)
    pick = bad[np.linspace(0, len(bad) - 1, min(nbad, len(bad))).astype(int)]
    roots = np.concatenate([asr[pick, 0], asr[pick, 1]])
    c = cone(kind, a, b, so, roots, n)
    inc = np.zeros(n, dtype=bool)
    inc[c] = True
    log(f"cone of {len(pick)} failing assertions: {len(c)} nodes; kinds " +
        str(collections.Counter(alg._KNAME[k] for k in kind[c].tolist()).most_common()))
    for s, arr in srcs.items():
        m = arr[inc[arr[:, 0]]] if len(arr) else arr
        if not len(m):
            continue
        if s == "m":
            mi = np.unique(m[:, 2])
            paths = collections.Counter(order[j][0] for j in mi.tolist())
            log(f"  src m: {len(m)} limbs from {len(mi)} messages; forks {dict(paths)}; global indices "
                f"{mi[:10].tolist()} .. {mi[-10:].tolist()}")
            for j in np.unique(np.concatenate([mi[:5], mi[-5:]])).tolist():
                mm = msgs[j]
                log(f"    msg {j} at {order[j]}: {type(mm).__name__} {getattr(mm, 'shape', len(mm) if hasattr(mm, '__len__') else '')}")
        elif s in ("s", "p"):
            for key in np.unique(m[:, 2]).tolist():
                r = m[m[:, 2] == key]
                log(f"  src {s} key {g.ops.strkeys[key]}: {len(r)} limbs, indices {r[:, 3].min()}..{r[:, 3].max()}")
        else:
            log(f"  src {s}: {len(m)} limbs, keys {np.unique(m[:, 2])[:10].tolist()}")
    cm = inc[cn]
    pool = np.frombuffer(g.ops.cpool, dtype=np.int64).reshape(-1, 8)
    cv = pool[crow[cm]]
    big = ((cv != 0).sum(axis=1) >= 2) | ((cv[:, 0] > 1 << 20) & (cv[:, 0] < (2**31 - 2**24) - (1 << 20)))
    log(f"  constants in the cone: {cm.sum()}, random-looking {big.sum()}; examples {cv[big][:5].tolist()}")
    sel = np.isin(kind[c], [K["sacc"], K["spick"]])
    _, _, A0, B0, _ = g.ops.arrays()
    lists = [int(B0[i]) if kind[i] == K["sacc"] else int(A0[i]) for i in c[sel][:100000].tolist()]
    log(f"  selector ops in the cone: {sel.sum()}; statement keys {collections.Counter(g.ops.lskey.get(l) for l in lists)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 200)
