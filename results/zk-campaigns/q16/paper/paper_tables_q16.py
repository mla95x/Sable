"""LaTeX rows of tab:main, tab:l1, tab:outer, tab:e2e and the accuracy summary of paper-zk from extract_q16.py (campaign
q16) and acc_summary_q16.out, plus every range the text quotes. Style of zkbench/q14/paper_tables.py.
usage: python paper_tables_q16.py > paper_tables_q16.out"""
import io, contextlib, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    G = {"__name__": "extract_q16"}
    exec(open(f"{HERE}/extract_q16.py").read(), G)
MAIN, REC, SRC, PROBE, CHK, PAIRS = G["MAIN"], G["REC"], G["SRC"], G["PROBE"], G["CHK"], G["PAIRS"]
NAME = {"q25": "Qwen2.5-32B", "q3": "Qwen3-32B", "a3b": "Qwen3-30B-A3B"}
SHAPE = {"1x4096": r"\(1 \times 4\)K", "2x4096": r"\(2 \times 4\)K", "4x4096": r"\(4 \times 4\)K", "1x16384": r"\(1 \times 16\)K"}
ORDER = [(mo, sh) for mo in ("q25", "q3", "a3b") for sh in ("1x4096", "2x4096", "4x4096", "1x16384")]


def m(x):
    return r"\(" + x + r"\)"


def rng(v, f="{:.1f}"):
    a, b = f.format(min(v)), f.format(max(v))
    return a if a == b else a + r"\text{--}" + b


def mark(s, sym):
    return s + r"^{" + sym + r"}" if sym else s


rows = {k: [] for k in ("main", "l1", "outer", "e2e")}
for mo, sh in ORDER:
    t = f"{mo}_{sh}"; M, d = MAIN[t], REC[t]
    n = NAME[mo] if sh == "1x4096" else ""
    s = SHAPE[sh]
    lead = [n, s]
    if sh == "1x16384" or (sh == "1x4096" and mo != "q25"):
        pass
    rows["main"].append(" & ".join(lead + [m(x) for x in (
        f"{M['p2_med']:.1f}", rng(M['p2_runs']), f"{M['b3_med']:.1f}", rng(M['b3_runs']), f"{M['mib']:.1f}",
        f"{M['p2_verify']:.1f}", f"{M['p2_host']:.0f}", f"{M['p2_gpu']:.0f}")]) + r" \\")
    rec_sym = {"run 1 log": "", "run 1 (LOST-record-logs.txt)": ""}.get(SRC[t]["rec_min"], "a")
    prep_sym = "b" if SRC[t]["prep_s"].startswith("run 1") else ""
    host_sym = "c" if SRC[t].get("host_s", "").startswith("run 1") else ""
    host = mark(f"{d['host_s']:.0f}", host_sym) if d["host_s"] else r"\text{--}"
    rows["l1"].append(" & ".join(lead + [m(x) for x in (
        f"{d['ops']:.1f}", f"{d['perms']:.2f}", mark(f"{round(d['rec_min'])}", rec_sym) + f",\\ {d['rec_gib']}",
        mark(f"{round(d['prep_s'] / 60)}", prep_sym) + f",\\ {int(d['prep_gib'])}", host, f"{int(d['l1_build'])}",
        f"{int(d['l1_peak'])}", f"{d['cells']:.1f}", f"{d['l1_warm']:.0f}", f"{d['l1_mib']:.2f}")]) + r" \\")
    rows["outer"].append(" & ".join(lead + [m(x) for x in (
        f"{d['l2_ops']:.1f}", f"{int(d['l2_recbuild'])}", f"{d['l2_cells']:.2f}", f"{d['l2_warm']:.1f}", f"{d['l2_mib']:.2f}",
        rng(d['l3_prove']), f"{int(d['l3_kib'][0])}", rng(d['verify'], '{:.2f}'))]) + r" \\")
    rows["e2e"].append(" & ".join(lead + [m(x) for x in (
        f"{d['main']:.1f}", f"{int(d['l1_build'])}", f"{d['l1_warm']:.1f}", f"{d['l2_build']:.1f}", f"{d['l2_warm']:.1f}",
        f"{d['final']:.1f}", f"{round(d['recursion'])}", f"{round(d['pipeline'])}", f"{d['x']:.2f}", f"{round(d['pipe_per_seq'])}")]) + r" \\")
    if sh != "1x16384":
        pass
for name, key in (("tab:main", "main"), ("tab:l1", "l1"), ("tab:outer", "outer"), ("tab:e2e", "e2e")):
    print("%%", name)
    out = []
    for i, r in enumerate(rows[key]):
        if i and i % 4 == 0:
            out.append(r"\addlinespace")
        out.append(r)
    print("\n".join(out))

# ------------------------------------------------------------------ ranges for the text
V = [REC[t] for t in PAIRS]; W = [MAIN[t] for t in PAIRS]


def R(vals, f="{:.0f}"):
    vals = [x for x in vals if x is not None]
    return f.format(min(vals)) + " to " + f.format(max(vals))


def by(pred):
    return [t for t in PAIRS if pred(t)]


B1 = by(lambda t: t.endswith("_1x4096")); B2 = by(lambda t: t.endswith("_2x4096")); B4 = by(lambda t: t.endswith("_4x4096")); K16 = by(lambda t: t.endswith("1x16384"))
print("%% ranges over", len(V), "pairs")
for shp, ts in (("1x4K", B1), ("2x4K", B2), ("4x4K", B4), ("16K", K16)):
    print(f"%%   main p2 {shp}: {R([MAIN[t]['p2_med'] for t in ts], '{:.1f}')}  b3: {R([MAIN[t]['b3_med'] for t in ts], '{:.1f}')}"
          f"  MiB: {R([MAIN[t]['mib'] for t in ts], '{:.1f}')}  verify: {R([MAIN[t]['p2_verify'] for t in ts], '{:.1f}')}")
print("%%   main p2 all:", R([w['p2_med'] for w in W], "{:.1f}"), "MiB:", R([w['mib'] for w in W], "{:.1f}"))
print("%%   P2 over BLAKE3 (same machine, same runs):", R([100 * w['b3_over_p2'] for w in W], "{:.1f}"), "%")
print("%%   spread of the 3 timed runs (max-min)/median:", R([100 * (w['p2_max'] - w['p2_min']) / w['p2_med'] for w in W], "{:.1f}"), "% p2;",
      R([100 * (w['b3_max'] - w['b3_min']) / w['b3_med'] for w in W], "{:.1f}"), "% b3")
print("%%   GPU verify p2 (wiki) vs rand vs b3:", [(t, MAIN[t]['p2_verify'], MAIN[t]['rand_verify'], MAIN[t]['b3_verify']) for t in PAIRS])
print("%%   random-token warm-up vs wiki warm-up:", [(t, MAIN[t]['rand_warm'], MAIN[t]['p2_warmup'], MAIN[t]['p2_med']) for t in PAIRS])
print("%%   host peak:", R([w['p2_host'] for w in W]), "GPU peak:", R([w['p2_gpu'] for w in W]))
for k, f in (("ops", "{:.0f}"), ("perms", "{:.1f}"), ("l1_warm", "{:.0f}"), ("rec_min", "{:.0f}"), ("prep_s", "{:.0f}"),
             ("host_s", "{:.0f}"), ("l1_build", "{:.0f}"), ("l1_peak", "{:.0f}"), ("rec_gib", "{:.0f}"), ("prep_gib", "{:.0f}"),
             ("recursion", "{:.0f}"), ("rec_pct", "{:.1f}"), ("proofs_pct", "{:.1f}"), ("l1b_pct", "{:.1f}"), ("ob_pct", "{:.1f}"),
             ("l1_pct", "{:.1f}"), ("l1_verify_host", "{:.1f}"), ("cells", "{:.1f}"), ("l1_mib", "{:.2f}"), ("l2_ops", "{:.1f}"),
             ("l2_cells", "{:.2f}"), ("l2_mib", "{:.2f}"), ("l2_warm", "{:.1f}"), ("l2_build", "{:.1f}"), ("l2_recbuild", "{:.0f}"),
             ("cache_gib", "{:.0f}"), ("vk_s", "{:.0f}"), ("l1_p2chain", "{:.1f}"), ("l1_assemble", "{:.1f}"), ("x", "{:.2f}"),
             ("run_a_gib", "{:.0f}"), ("run_b_gib", "{:.0f}"), ("cross_gib", "{:.0f}"), ("l3_cells", "{:.2f}"), ("load_s", "{:.0f}"),
             ("prep_fixed_gib", "{:.1f}")):
    print(f"%%   {k}: {R([d[k] for d in V], f)}")
print("%%   rec_min by pair:", {t: round(REC[t]['rec_min']) for t in PAIRS})
print("%%   prep min by pair:", {t: round(REC[t]['prep_s'] / 60, 1) for t in PAIRS})
print("%%   final per client with build:", f"{min(min(b + p for b, p in zip(d['l3_build'], d['l3_prove'])) for d in V):.1f} to {max(max(b + p for b, p in zip(d['l3_build'], d['l3_prove'])) for d in V):.1f}")
print("%%   final prove:", f"{min(min(d['l3_prove']) for d in V):.1f} to {max(max(d['l3_prove']) for d in V):.1f}",
      "verify:", f"{min(min(d['verify'] + d['verify_a']) for d in V):.2f} to {max(max(d['verify'] + d['verify_a']) for d in V):.2f}",
      "KiB:", R([k for d in V for k in d['l3_kib']]), "key KiB:", R([d['key_kib'] for d in V]))
print("%%   final build:", f"{min(min(d['l3_build']) for d in V):.1f} to {max(max(d['l3_build']) for d in V):.1f}")
print("%%   speedup host/gpu build (1x4K, run-2 builds only):", {t: round(REC[t]['host_s'] / REC[t]['l1_build'], 1) for t in B1 if SRC[t].get('host_s') == 'run 2 build'})
print("%%   host build peak (1x4K):", {t: REC[t]['host_gib'] for t in B1}, "host warm l1 prove:", {t: REC[t]['host_prove_warm'] for t in B1})
print("%%   q25 1x4K run-2 cold host build:", REC['q25_1x4096'].get('host_s_run2_cold'), "s, major faults", REC['q25_1x4096']['host_major'])
print("%%   a3b 16K run-2 cold prep:", REC['a3b_1x16384'].get('prep_s_run2_cold'), "s, major faults", REC['a3b_1x16384']['prep_major'])
print("%%   prep major faults:", {t: REC[t]['prep_major'] for t in PAIRS})
print("%%   builds vs proofs:", [(t, round(d['allbuilds']), round(d['allproofs'])) for t, d in REC.items()])
print("%%   first build in run b (fixed columns read):", {t: REC[t]['l1_build_first'] for t in PAIRS})
print("%%   run-a resident l1 build:", {t: REC[t]['l1_build_a'] for t in PAIRS})
print("%%   per-sequence (main, recursion, pipeline) s:")
for mo in ("q25", "q3", "a3b"):
    print("%%     ", mo, [(b, round(REC[f'{mo}_{b}x4096']['main_per_seq'], 1), round(REC[f'{mo}_{b}x4096']['rec_per_seq'], 1),
                          round(REC[f'{mo}_{b}x4096']['pipe_per_seq'], 1)) for b in (1, 2, 4)])
    p1 = REC[f'{mo}_1x4096']['pipe_per_seq']; m1 = REC[f'{mo}_1x4096']['main_per_seq']
    print("%%       pipeline gain per seq B=2,4 over B=1:", round(p1 / REC[f'{mo}_2x4096']['pipe_per_seq'], 2), round(p1 / REC[f'{mo}_4x4096']['pipe_per_seq'], 2),
          " main:", round(m1 / REC[f'{mo}_2x4096']['main_per_seq'], 2), round(m1 / REC[f'{mo}_4x4096']['main_per_seq'], 2))
print("%%   probes B=8:", PROBE)
print("%%   checks:", {t: CHK.get(t) for t in PAIRS})
print("%%   fingerprints:", {t: REC[t]['fingerprint'] for t in PAIRS})
print("%%   rejected (run b):", {t: REC[t]['rejected'] for t in PAIRS})

# ------------------------------------------------------------------ accuracy summary
A = {}
p = f"{HERE}/acc_summary_q16.out"
if os.path.exists(p):
    for line in open(p):
        k, *v = line.split()
        A[k] = [float(x) for x in v]
    print("%% tab:acc-summary (Qwen2.5-32B from acc_summary_q16.out; Qwen3 from the Sable paper, tab:acc-qwen3)")
    print(" & ".join(["Qwen2.5-32B", m(f"{A['ppl_bf16'][0]:.3f} \\pm {A['ppl_bf16'][1]:.2f}"), m(f"{A['ppl_fp8'][0]:.3f}"),
                      m(f"{A['ppl_fo'][0]:.3f}"), m(f"+{A['excess_pct_fp8'][0]:.1f} \\pm {A['excess_pct_fp8'][1]:.1f}"),
                      m(f"+{A['excess_pct_fo'][0]:.1f} \\pm {A['excess_pct_fo'][1]:.1f}"),
                      m(f"{A['mmlu_bf16'][0]:.1f}"), m(f"{A['mmlu_d_fp8'][0]:+.1f} \\pm {A['mmlu_d_fp8'][1]:.1f}"),
                      m(f"{A['mmlu_d_fo'][0]:+.1f} \\pm {A['mmlu_d_fo'][1]:.1f}"),
                      m(f"{A['gsm8k_bf16'][0]:.1f}"), m(f"{A['gsm8k_d_fp8'][0]:+.1f} \\pm {A['gsm8k_d_fp8'][1]:.1f}"),
                      m(f"{A['gsm8k_d_fo'][0]:+.1f} \\pm {A['gsm8k_d_fo'][1]:.1f}")]) + r" \\")
