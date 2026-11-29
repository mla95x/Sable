"""The parallel writer check (zk/recur/writers.check) against the sequential one it replaced (zk/recur/writers_ref.py,
the check of glm53-zk dc64692; port of origin/glm53-zk's test, docs/spec-2026-11-29-k8-qwen.md): on random instances the same outcome, summary, summary digest (writers.LAST, which a
kept verification key records) and error message, including the rows an error lists.

Instances: a few domains with random sizes, memory tags of identifier arity 0..4 (small identifier values, so that ids
repeat within and across domains), table tags, writers with known multiplicities (zero on some rows), committed
multiplicities forced to zero on padding rows by a constraint (or left free), a selector-gated multiplicity, Boolean
committed numerators (reads), dynamic reads with constant or column tags, statement columns declared by a Support,
and now and then a defect the check refuses (an undeclared tag, a committed identifier component, a committed table
component, an unknown writer tag, a table tag read dynamically).  Large identifier values force the reference search
for arity > 2 (fields over writers.KEYBITS bits).  Each instance runs with the default parameters and with tiny
buckets and chunks (the bucketed search on a few keys), on 1 and 8 threads."""
import os
import numpy as np

MEM = {300: 0, 301: 1, 302: 2, 303: 3, 304: 4}
TABS = (310,)


def _instance(rng):
    from zk import domain as dm
    from zk.recur.writers import Support
    doms, stmt = [], {}
    big = rng.random() < 0.25                      # identifier values near p: fields over KEYBITS bits
    for di in range(int(rng.integers(1, 5))):
        n = int(rng.integers(2, 7))
        N = 1 << n
        d = dm.Domain(f"w{di}" if rng.random() < 0.8 else f"algsrc#{di}", n, 1)
        pub = lambda nm, a: d.col(nm, np.asarray(a, dtype=np.int64), role="public")
        if d.name.startswith("algsrc"):            # a statement column (layer.STATEMENT_COLS) with a declaration
            sv = d.col("sv0", rng.integers(0, 3, N), role="public")
            stmt[("algsrc", "sv0")] = Support(np.flatnonzero(rng.random(N * 8) < 0.2))
            c = d.col("c")
            d.zero((1 - pub("r", rng.integers(0, 2, N))) * (c - sv))
        for l in range(int(rng.integers(1, 5))):
            u = rng.random()
            tag = int(rng.choice([300, 301, 301, 302, 302, 303, 303, 303, 304, 310]))
            tcol = rng.random() < 0.15             # a tag column (one writer lookup, several tags)
            if rng.random() < 0.03:
                tag = 320                          # undeclared
            a = 4 if tcol else MEM.get(tag, 2)
            hi = (1 << 30) + 7 if big and rng.random() < 0.5 else int(rng.integers(1, 5))
            ids = [pub(f"id{l}_{j}", rng.integers(0, hi, N) if rng.random() < 0.8 else np.full(N, int(rng.integers(0, 3))))
                   for j in range(a)]
            if a and rng.random() < 0.15:          # a component that is an expression of a fixed column, or a constant
                ids[0] = 16 * ids[0] + int(rng.integers(0, 16)) if rng.random() < 0.5 else int(rng.integers(0, 3))
            if a and rng.random() < 0.02:
                ids[-1] = d.col(f"cid{l}")         # a committed identifier component
            vals = ids + [d.col(f"v{l}")]
            if tag in TABS and rng.random() < 0.9:
                vals = ids                         # a table row of fixed columns
            tg = tag
            if tcol:
                tg = pub(f"tg{l}", rng.choice([301, 302, 303, 304] if rng.random() < 0.9 else [310, 301], N))
            if rng.random() < 0.02:
                tg = d.col(f"tgw{l}")              # an unknown writer tag
            if u < 0.35:                           # known multiplicity, zero on some rows
                m = rng.integers(0, 3, N) * (rng.random(N) < 0.7)
                d.lookup(tg, *vals, num=-pub(f"mult{l}", m))
            elif u < 0.55:                         # committed multiplicity, forced to zero on padding rows (or not)
                live = (np.arange(N) < int(rng.integers(0, N + 1))).astype(np.int64)
                m = d.col(f"m{l}")
                if rng.random() < 0.8:
                    d.zero((1 - pub(f"live{l}", live)) * m)
                d.lookup(tg, *vals, num=-m)
            elif u < 0.65:                         # selector-gated committed multiplicity
                d.lookup(tg, *vals, num=-(pub(f"sel{l}", rng.integers(0, 2, N)) * d.col(f"m{l}")))
            elif u < 0.75:                         # a Boolean committed numerator: a read
                b = d.col(f"b{l}")
                d.zero(b * (1 - b))
                d.lookup(tag, *vals, num=b, dynamic=True)
            elif u < 0.9:                          # a dynamic read with a known 0/1 numerator
                rt = tag if rng.random() < 0.97 else 310
                d.lookup(rt if rng.random() < 0.7 else pub(f"rt{l}", np.full(N, rt)), *vals,
                         num=pub(f"act{l}", rng.integers(0, 2, N)), dynamic=True)
            else:                                  # a table lookup (no numerator)
                d.lookup(310, *ids[:2])
        doms.append(d)
    return doms, stmt


def _run(mod, doms, stmt):
    try:
        s = mod.check(doms, stmt=stmt, arity=MEM, tables=TABS)
        return ("ok", s, mod.LAST[1])
    except Exception as e:                         # noqa: BLE001 (compared)
        return ("error", type(e).__name__, str(e))


def compare(n=400, seed=0):
    from zk.recur import writers as W, writers_ref as REF
    kinds = {}
    saved = (W.BUCKET_ROWS, W.CHUNK, os.environ.get("ZK_WRITERS_THREADS"))
    try:
        for i in range(n):
            doms, stmt = _instance(np.random.default_rng([seed, i]))
            ref = _run(REF, doms, stmt)
            for br, ch, nt in ((1 << 24, 1 << 22, "8"), (8, 4, "8"), (8, 4, "1"), (2, 3, "3")):
                W.BUCKET_ROWS, W.CHUNK = br, ch
                os.environ["ZK_WRITERS_THREADS"] = nt
                got = _run(W, doms, stmt)
                assert got == ref, (i, br, ch, nt, got, ref)
            k = ref[0] if ref[0] == "ok" else ("repeat" if "repeat a (tag, id)" in ref[2] else "other refusal")
            kinds[k] = kinds.get(k, 0) + 1
    finally:
        W.BUCKET_ROWS, W.CHUNK = saved[:2]
        if saved[2] is None:
            os.environ.pop("ZK_WRITERS_THREADS", None)
        else:
            os.environ["ZK_WRITERS_THREADS"] = saved[2]
    return kinds


def test_k8_wfast():
    kinds = compare()
    print(kinds)
    assert all(kinds.get(k, 0) >= 20 for k in ("ok", "repeat", "other refusal")), kinds


if __name__ == "__main__":
    print(compare())
