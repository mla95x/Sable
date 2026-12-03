"""Synthetic benchmark of the setup-time writer check (zk/recur/writers.check) on the host.

Builds layer-1-like domains (pieces of 2^rl rows, as big.split makes them) with the lookup and constraint shapes of
the algebra and Poseidon2 chips: algchip lin / src / bmul / mul4 / mul8 (VAL 82, identifier (n mod 2^30, n >> 30, h),
two or more dynamic reads per row, numerator -mult), p2chip permutation pieces (16 MID writers and readers per row,
numerator -act), the last permutation segment (VAL 90, identifier 16 tid + j), and one cap-word-like domain whose
multiplicity is committed and forced to zero on its padding rows by a constraint (the forced-zero analysis).  Public
columns are narrowed as trxchip._narrow does; witness columns carry no data (the check never reads them).  src's sv
columns are statement columns declared by a Support (layer 1's stmtmap declaration).

The numbers this prints are synthetic (this generator's instance), not measurements of a GLM layer 1.

  python scripts/writers_bench.py [--rl 23] [--pieces lin=40,src=12,...] [--impl new,ref] [--dup] [--profile]"""
import argparse
import os
import threading
import time
import numpy as np

KINDS = ("lin", "src", "bmul", "mul4", "mul8", "perm", "last", "cap")
DEFAULT = "lin=40,src=12,bmul=12,mul4=8,mul8=4,perm=2,last=1,cap=1"


def _narrow(a):
    a = np.asarray(a, dtype=np.int64)
    m = int(a.max()) if a.size else 0
    return a.astype(np.uint8) if m < 1 << 8 else a.astype(np.uint16) if m < 1 << 16 else a.astype(np.int32)


class _Nodes:
    """Distinct node indices below 2^32 in a scattered order (an odd multiplier is a bijection mod 2^32)."""

    def __init__(self):
        self.c = 1

    def take(self, k):
        out = ((np.arange(self.c, self.c + k, dtype=np.uint64) * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF))
        self.c += k
        return out.astype(np.int64)


def build(rl=23, pieces=DEFAULT, seed=1, dup=False, pad=0.05):
    """(domains, statement declaration)."""
    from zk import domain as dm
    from zk.recur_glm.writers import Support
    from zk.recur_glm.algchip import VAL_TAG
    from zk.recur_glm.p2chip import MID_TAG, VAL_TAG as P2VAL, CAPW_TAG
    rng = np.random.default_rng(seed)
    cnt = {k: 0 for k in KINDS}
    for it in pieces.split(","):
        k, v = it.split("=")
        cnt[k] = int(v)
    N = 1 << rl
    nodes = _Nodes()
    doms, stmt, tids = [], {}, [0]

    def mult():
        m = rng.integers(1, 4, N)
        m[rng.random(N) < pad] = 0
        return m

    def nid(pub, nm, n):
        return pub(nm, n & ((1 << 30) - 1)), pub(nm + "_hi", n >> 30)

    def mk(name):
        d = dm.Domain(name, rl, 1)
        pub = lambda nm, a: d.col(nm, _narrow(a), role="public")
        return d, pub

    for i in range(cnt["lin"]):
        d, pub = mk(f"alglin#{i}")
        a, b, c = ([d.col(f"{x}{j}") for j in range(4)] for x in "abc")
        al, be = pub("alpha", rng.integers(0, 1 << 20, N)), pub("beta", rng.integers(0, 1 << 20, N))
        kk = [pub(f"k{j}", rng.integers(0, 3, N)) for j in range(4)]
        for j in range(4):
            d.zero(c[j] - al * a[j] - be * b[j] - kk[j])
        ha = pub("ha", rng.integers(0, 2, N))
        d.lookup(VAL_TAG, *nid(pub, "na", rng.integers(0, 1 << 32, N)), ha, *a,
                 num=pub("ra", rng.integers(0, 2, N)), dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "nb", rng.integers(0, 1 << 32, N)), ha, *b,
                 num=pub("rb", rng.integers(0, 2, N)), dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "n", nodes.take(N)), pub("h", np.zeros(N, np.int64)), *c,
                 num=-pub("mult", mult()))
        doms.append(d)
    for i in range(cnt["src"]):
        d, pub = mk(f"algsrc#{i}")
        c = [d.col(f"c{j}") for j in range(4)]
        for j in range(4):
            rd = (rng.random(N) < 0.5).astype(np.int64)
            t = pub(f"t{j}", rd * rng.choice([75, 83, 84], N))
            d.zero((1 - pub(f"r{j}", rd)) * (c[j] - pub(f"sv{j}", rng.integers(0, 2, N))))
            stmt[("algsrc", f"sv{j}")] = Support(np.flatnonzero(rng.random(N * cnt["src"]) < 0.01))
            d.lookup(t, pub(f"key{j}", rng.integers(0, 1000, N)), pub(f"idx{j}", rng.integers(0, 1 << 20, N)), c[j],
                     num=pub(f"rd{j}", rd), dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "n", nodes.take(N)), pub("h", np.zeros(N, np.int64)), *c, num=-pub("mult", mult()))
        doms.append(d)
    for i in range(cnt["bmul"]):
        d, pub = mk(f"algbmul#{i}")
        a, c = [d.col(f"a{j}") for j in range(4)], [d.col(f"c{j}") for j in range(4)]
        x = d.col("x")
        for j in range(4):
            d.zero(c[j] - a[j] * x)
        ac = pub("act", (rng.random(N) > pad).astype(np.int64))
        hv = np.arange(N) & 1
        h = pub("h", hv)
        n = np.repeat(nodes.take(N // 2), 2)                  # both halves of a product: (n, 0) and (n, 1)
        d.lookup(VAL_TAG, *nid(pub, "na", rng.integers(0, 1 << 32, N)), h, *a, num=ac, dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "nx", rng.integers(0, 1 << 32, N)), 0, x, 0, 0, 0, num=ac * (1 - h),
                 dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "n", n), h, *c, num=-pub("mult", mult()))
        doms.append(d)
    for i in range(cnt["mul4"]):
        d, pub = mk(f"algmul4#{i}")
        a, b, c = ([d.col(f"{x}{j}") for j in range(4)] for x in "abc")
        for j in range(4):
            d.zero(c[j] - a[j] * b[(j + 1) % 4] - a[(j + 2) % 4] * b[(j + 3) % 4])
        ac = pub("act", (rng.random(N) > pad).astype(np.int64))
        d.lookup(VAL_TAG, *nid(pub, "na", rng.integers(0, 1 << 32, N)), 0, *a, num=ac, dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "nb", rng.integers(0, 1 << 32, N)), 0, *b, num=ac, dynamic=True)
        d.lookup(VAL_TAG, *nid(pub, "n", nodes.take(N)), 0 * pub("z", np.zeros(N, np.int64)), *c,
                 num=-pub("mult", mult()))
        doms.append(d)
    for i in range(cnt["mul8"]):
        d, pub = mk(f"algmul8#{i}")
        a, b, c = ([d.col(f"{x}{j}") for j in range(8)] for x in "abc")
        for j in range(8):
            d.zero(c[j] - a[j] * b[(j + 1) % 8])
        ac = pub("act", (rng.random(N) > pad).astype(np.int64))
        na, nb, nn = (nid(pub, nm, v) for nm, v in (("na", rng.integers(0, 1 << 32, N)),
                                                    ("nb", rng.integers(0, 1 << 32, N)), ("n", nodes.take(N))))
        for h in range(2):
            d.lookup(VAL_TAG, *na, h, *a[4 * h:4 * h + 4], num=ac, dynamic=True)
            d.lookup(VAL_TAG, *nb, h, *b[4 * h:4 * h + 4], num=ac, dynamic=True)
            d.lookup(VAL_TAG, *nn, h, *c[4 * h:4 * h + 4], num=-pub(f"mult{h}", mult()))
        doms.append(d)
    for i in range(cnt["perm"]):
        k = 1 + i % 4
        d, pub = mk(f"p2perm{k}#{i}")
        V = {f"m{j}": d.col(f"m{j}") for j in range(16)}
        outs = [d.col(f"o{j}") for j in range(16)]
        for j in range(16):
            d.zero(outs[j] - V[f"m{j}"] * V[f"m{(j + 1) % 16}"])
        act = (rng.random(N) > pad).astype(np.int64)
        tid = np.arange(tids[0], tids[0] + N)
        tids[0] += N
        ac, tc = pub("act", act), pub("tid", tid)
        for j in range(16):
            d.lookup(MID_TAG, tc, 16 * (k - 1) + j, V[f"m{j}"], num=ac, dynamic=True)
        for j, o in enumerate(outs):
            d.lookup(MID_TAG, tc, 16 * k + j, o, num=-ac)
        doms.append(d)
    for i in range(cnt["last"]):
        d, pub = mk(f"p2perm5#{i}")
        outs = [d.col(f"o{j}") for j in range(16)]
        tid = np.arange(tids[0], tids[0] + N)
        tids[0] += N
        tc = pub("tid", tid)
        for j, o in enumerate(outs):
            d.lookup(P2VAL, 16 * tc + j, o, num=-pub(f"om{j}", mult()))
        doms.append(d)
    for i in range(cnt["cap"]):                         # committed multiplicity, zero on padding rows by a constraint
        d, pub = mk(f"p2capw#{i}")
        live = (np.arange(N) < N - N // 8).astype(np.int64)
        lv = pub("live", live)
        m = d.col("cm")
        d.zero((1 - lv) * m)
        d.lookup(CAPW_TAG, pub("msg", ((np.arange(N) >> 3) + i * (N >> 3)) * live), pub("j", (np.arange(N) & 7) * live), d.col("v"),
                 num=-m)
        doms.append(d)
    if dup:                                             # a second live writer of a VAL 82 node and of a MID id
        d, pub = mk("algdup")
        n = np.zeros(N, np.int64)
        n[:2] = [(5 * 0x9E3779B1) & 0xFFFFFFFF, (7 * 0x9E3779B1) & 0xFFFFFFFF]     # nodes of the first lin piece
        mm = np.zeros(N, np.int64)
        mm[:2] = 1
        d.lookup(VAL_TAG, *nid(pub, "n", n), 0, d.col("c0"), num=-pub("mult", mm))
        doms.append(d)
    return doms, stmt


class Peak:
    """Peak resident memory of this process and its children (sum of PSS, sampled), above the level at start."""

    def __init__(self, dt=1.0):
        self.dt, self.peak, self.stop = dt, 0, False

    @staticmethod
    def _pss(pid):
        try:
            with open(f"/proc/{pid}/smaps_rollup") as fh:
                for ln in fh:
                    if ln.startswith("Pss:"):
                        return int(ln.split()[1]) << 10
        except OSError:
            pass
        return 0

    @staticmethod
    def _tree(pid):
        out, todo = [pid], [pid]
        while todo:
            p = todo.pop()
            try:
                with open(f"/proc/{p}/task/{p}/children") as fh:
                    ch = [int(x) for x in fh.read().split()]
            except OSError:
                ch = []
            out += ch
            todo += ch
        return out

    def now(self):
        return sum(self._pss(p) for p in self._tree(os.getpid()))

    def __enter__(self):
        self.base = self.now()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self.stop:
            self.peak = max(self.peak, self.now())
            time.sleep(self.dt)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()
        self.peak = max(self.peak, self.now())
        self.extra = self.peak - self.base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", type=int, default=23)
    ap.add_argument("--pieces", default=DEFAULT)
    ap.add_argument("--impl", default="new,ref")
    ap.add_argument("--dup", action="store_true")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    doms, stmt = build(a.rl, a.pieces, dup=a.dup)
    print(f"synthetic instance: {len(doms)} domains of 2^{a.rl} rows, built in {time.time() - t0:.0f}s", flush=True)
    from zk.recur_glm import writers, writers_ref
    phase = {}

    def timed(nm, f):
        def g(*x, **k):
            t = time.time()
            try:
                return f(*x, **k)
            finally:
                phase[nm] = phase.get(nm, 0) + time.time() - t
        return g
    writers._scan_all = timed("scan domains", writers._scan_all)
    writers._dups = timed("repeat search", writers._dups)
    res = {}
    for impl in a.impl.split(","):
        mod = writers if impl == "new" else writers_ref
        prof = None
        if a.profile:
            import cProfile
            prof = cProfile.Profile()
        t0 = time.time()
        with Peak() as pk:
            if prof:
                prof.enable()
            try:
                out = ("ok", mod.check(doms, stmt=stmt, log=print), mod.LAST[1])
            except mod.WriterError as e:
                out = ("refused", str(e), None)
            if prof:
                prof.disable()
        dt = time.time() - t0
        res[impl] = out
        if impl == "new":
            print(f"[new] phases (s): {', '.join(f'{k} {v:.1f}' for k, v in phase.items())}", flush=True)
        print(f"[{impl}] {dt:.1f}s, peak extra memory {pk.extra / 2 ** 30:.1f} GiB (PSS, process tree): "
              f"{out[0]} {str(out[1])[:300]} digest {out[2]}", flush=True)
        if prof:
            import pstats
            pstats.Stats(prof).sort_stats("cumulative").print_stats(30)
            pstats.Stats(prof).sort_stats("tottime").print_stats(25)
    if len(res) == 2:
        same = res["new"] == res["ref"]
        print(f"identical results: {same}")
        assert same


if __name__ == "__main__":
    main()
