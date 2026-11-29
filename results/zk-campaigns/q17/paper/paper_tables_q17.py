"""LaTeX rows of tab:e2e of paper-zk from campaign q17 (three timed pipeline runs b, c, d per pair, zkbench/q17/e2e/e2e.json)
and the main-proof medians of campaign q16 (zkbench/q16/paper/extract_q16.py), plus the ranges the text quotes.
Components are medians over the three runs; Recursion is the median of the three runs' totals, with their range.
usage: python paper_tables_q17.py > paper_tables_q17.out"""
import io, contextlib, os, json, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
Q16 = os.path.join(HERE, "../../q16/paper/extract_q16.py")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    G = {"__name__": "extract_q16"}
    exec(open(Q16).read(), G)
MAIN = G["MAIN"]
E = json.load(open(os.path.join(HERE, "../e2e/e2e.json")))
NAME = {"q25": "Qwen2.5-32B", "q3": "Qwen3-32B", "a3b": "Qwen3-30B-A3B"}
SHAPE = {"1x4096": r"\(1 \times 4\)K", "2x4096": r"\(2 \times 4\)K", "4x4096": r"\(4 \times 4\)K", "1x16384": r"\(1 \times 16\)K"}
ORDER = [(mo, sh) for mo in ("q25", "q3", "a3b") for sh in ("1x4096", "2x4096", "4x4096", "1x16384")]
RUNS = ("run_b", "run_c", "run_d")
med = statistics.median


def r0(x):
    """round half up (after removing float noise), as in the text"""
    import math
    return str(math.floor(round(x, 6) + 0.5))


def m(x):
    return r"\(" + x + r"\)"


rows, X, REC, SPREAD, L2 = [], {}, {}, {}, {}
for mo, sh in ORDER:
    t = f"{mo}_{sh}"
    B = int(sh.split("x")[0])
    F = [E[t][r]["fields"] for r in RUNS]
    main = MAIN[t]["p2_med"]
    comp = {k: med([f[k] for f in F]) for k in ("l1_build", "l1_prove_warm", "l2_build", "l2_prove_warm", "final_layer")}
    recs = [f["recursion"] for f in F]
    rec = med(recs)
    pipe = main + rec
    X[t], REC[t], SPREAD[t], L2[t] = pipe / main, rec, (min(recs), max(recs)), [f["l2_build"] for f in F]
    lead = [NAME[mo] if sh == "1x4096" else "", SHAPE[sh]]
    rows.append(" & ".join(lead + [m(x) for x in (
        f"{main:.1f}", f"{comp['l1_build']:.0f}", f"{comp['l1_prove_warm']:.1f}", f"{comp['l2_build']:.1f}",
        f"{comp['l2_prove_warm']:.1f}", f"{comp['final_layer']:.1f}", r0(rec),
        (r0(min(recs)) if r0(min(recs)) == r0(max(recs)) else r0(min(recs)) + "\\text{--}" + r0(max(recs))), f"{pipe:.0f}", f"{pipe / main:.2f}", f"{pipe / B:.0f}")]) + r" \\")
print("%% tab:e2e (q17 runs b, c, d; main from q16)")
for i, r in enumerate(rows):
    if i and i % 4 == 0:
        print(r"\addlinespace")
    print(r)
print()
x = sorted(X.values())
print(f"recursion over main (x - 1): {100 * (x[0] - 1):.0f}% to {100 * (x[-1] - 1):.0f}%")
print("per pair x:", {t: round(v, 3) for t, v in X.items()})
print("recursion medians:", {t: round(v, 1) for t, v in REC.items()})
print("recursion ranges:", SPREAD)
print("l2 build per run:", L2)
rel = {t: (SPREAD[t][1] - SPREAD[t][0]) / REC[t] for t in REC}
print("relative spread of recursion (max-min)/median:", {t: round(v, 3) for t, v in rel.items()})
dev = {t: max(abs(x - REC[t]) / REC[t] for x in SPREAD[t]) for t in REC}
print("largest deviation of a run from the median:", {t: round(v, 3) for t, v in dev.items()})
# per-run trace of the layer-2 build interval (the progress lines of q17)
for line in open(os.path.join(HERE, "../progress")):
    if " run_" in line and "l2 build interval" in line and "1x16384" in line:
        print(line.rstrip()[20:])

# ------------------------------------------------------------------ shares of the main proof (medians over b, c, d)
print()
sh = {}
for mo, s in ORDER:
    t = f"{mo}_{s}"; F = [E[t][r]["fields"] for r in RUNS]; main = MAIN[t]["p2_med"]
    proofs = med([f["l1_prove_warm"] + f["l2_prove_warm"] + sum(f["l3_prove_warm"]) for f in F])
    l1b = med([f["l1_build"] for f in F])
    ob = med([f["l2_build"] + sum(f["l3_build"]) for f in F])
    per_client = med([(sum(f["l3_build"]) + sum(f["l3_prove_warm"])) / len(f["l3_build"]) for f in F])
    fin_prove = [x for f in F for x in f["l3_prove_warm"]]
    pipe = main + REC[t]; B = int(s.split("x")[0])
    nofinal = main + med([f["recursion"] - f["final_layer"] for f in F])
    sh[t] = dict(proofs=100 * proofs / main, l1b=100 * l1b / main, ob=100 * ob / main, per_client=per_client,
                 fin_prove=(min(fin_prove), max(fin_prove)), pipe=pipe, per_seq=pipe / B, nofinal_per_seq=nofinal / B,
                 builds=l1b + ob, proofs_s=proofs)
for k in ("proofs", "l1b", "ob"):
    v = [d[k] for d in sh.values()]; print(f"{k} % of main: {min(v):.1f} to {max(v):.1f}")
v = [d["per_client"] for d in sh.values()]; print(f"final layer per client (build + warm proof): {min(v):.1f} to {max(v):.1f} s")
v = [x for d in sh.values() for x in d["fin_prove"]]; print(f"final-layer warm proof: {min(v):.1f} to {max(v):.1f} s")
v = [d["pipe"] for d in sh.values()]; print(f"pipeline per batch: {min(v):.0f} to {max(v):.0f} s")
print("builds vs proofs (s):", {t: (round(d["builds"], 1), round(d["proofs_s"], 1)) for t, d in sh.items()})
for mo in ("q25", "q3", "a3b"):
    a, b2, b4 = (sh[f"{mo}_{s}"]["per_seq"] for s in ("1x4096", "2x4096", "4x4096"))
    print(f"{mo}: per-seq gain 4x4K/1x4K {a / b4:.2f}, 2x4K/1x4K {a / b2:.2f}; 1x4K without final layer {sh[mo + '_1x4096']['nofinal_per_seq']:.0f} s")
serve = {"1x4096": 4096 / 3300, "2x4096": 4096 / 3300, "4x4096": 4096 / 3300, "1x16384": 16384 / 3300}
v = [sh[f"{mo}_{s}"]["per_seq"] / serve[s] for mo, s in ORDER]
print(f"pipeline per sequence over FP8 serving time (3,300 positions/s): {min(v):.0f} to {max(v):.0f}")

# ------------------------------------------------------------------ sec-related: per-sequence baseline and cost per million positions
print()
for mo in ("q25", "q3", "a3b"):
    base = sh[mo + "_1x4096"]["nofinal_per_seq"]
    print(f"{mo}: baseline {base:.1f} s/seq; zk 4x4K {sh[mo + '_4x4096']['per_seq']:.1f} (factor {base / sh[mo + '_4x4096']['per_seq']:.2f}), "
          f"2x4K {sh[mo + '_2x4096']['per_seq']:.1f} (factor {base / sh[mo + '_2x4096']['per_seq']:.2f}); final layer at 1x4K {sh[mo + '_1x4096']['per_client']:.2f} s")
pos = {"1x4096": 4096, "2x4096": 4096, "4x4096": 4096, "1x16384": 16384}
v = [sh[f"{mo}_{s}"]["per_seq"] / pos[s] * 1e6 / 3600 * 2.5 for mo, s in ORDER]
print(f"USD per million positions at 2.50/GPU-hour: {min(v):.1f} to {max(v):.1f}")

# ------------------------------------------------------------------ host permutation chain per proof (from the traced step texts)
import re
print()
l1c, oc, alg = {}, {}, {}
for mo, s in ORDER:
    t = f"{mo}_{s}"; a, b, g = [], [], []
    for r in RUNS:
        tx = [x["text"] for x in E[t][r]["steps"]]
        p2 = [float(re.search(r"\[build\] Poseidon2: ([\d.]+)s", x).group(1)) for x in tx if x.startswith("[build] Poseidon2")]
        fills = [x for x in tx if x.startswith("[fill]")]
        a.append(p2[-1])
        b.append(sum(float(re.search(r"Poseidon2 ([\d.]+)s", x).group(1)) for x in fills))
        g.append(float(re.search(r"algebra ([\d.]+)s", fills[0]).group(1)))
    l1c[t], oc[t], alg[t] = med(a), med(b), g
v = list(l1c.values()); w = list(oc.values())
print(f"layer-1 permutation chain (median per pair): {min(v):.1f} to {max(v):.1f} s; outer layers: {min(w):.1f} to {max(w):.1f} s")
print("layer-2 fill algebra step per run:", alg)
