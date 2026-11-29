"""Table values of paper-zk (tab:main, tab:l1, tab:outer, tab:e2e, scaling in B) from campaign q16 (one machine, one
F_O per model; zkbench/q16/queue.sh documents the steps). Style of zkbench/q14/extract.py.

Sources (every value carries its source in SRC[pair][key]):
  main proofs   q16/main/bench_{p2,b3,rand}.jsonl (2026-11-25/26, commits 279880a/7544d0a; the main prover is unchanged
                up to 69f4162: the assignment pin acts only while layer 1 records the verifier). Records are in the order of
                queue.sh mains(); each pair is identified by order and checked by its static lookup count and the main_p2
                log. Median and range of the 3 timed runs (the warm-up excluded); random tokens: warm-up only (rand:0:0).
  recursion     q16 run 2 (2026-11-27/28, code 05269c9/d15cca9 with the LogUp-assignment pin; q3 1x16K with 69f4162, the
                memory-reduced layer-1 code, same circuits and proofs): logs/<pair>_{record,host,prep,cross,run_a,run_b}.log.
  record time   q16 run 1 (2026-11-26, sequential, pre-pin code 2b0de7b/e871d73; the pin adds constraints after the
                trace, the op and permutation counts are equal): logs-run1-20261126/<pair>_record.log (wall clock of the
                process, including loading the main proof and saving the cache), or LOST-record-logs.txt (q25/a3b/q3 1x4K,
                a3b 1x16K); q3 1x16K: run 2 (alone, memory-reduced code), the only completed record of that pair.
  record peak   run 2 logs ("plans ...: peak RSS"; per process; the parallel records do not share memory).
  host build    run 2 at the three 1x4K pairs only (user decision); q25 1x4K's run-2 host build had a cold page cache
                (675k major faults, 39 min) and is replaced by run 1's process wall time from progress timestamps
                (07:55:27 -> 08:03:07; the whole process: load, build, prove, verify), labeled.
  prep          run 2, except a3b 1x16K (run-2 prep with a cold cache, 38 min): run 1's prep log (pre-pin code), labeled.
usage: python extract_q16.py [--json out.json]"""
import re, os, sys, json, statistics
Q = "/home/moonmath/zkbench/q16"
L2, L1 = f"{Q}/logs", f"{Q}/logs-run1-20261126"
MODELS = ("q25", "q3", "a3b")
SHAPES = ("1x4096", "2x4096", "4x4096", "1x16384")
PAIRS = [f"{m}_{s}" for m in MODELS for s in SHAPES]
MAINS = ["q25_1x4096", "a3b_1x4096", "q3_1x4096", "q25_2x4096", "a3b_2x4096", "q3_2x4096", "a3b_4x4096", "a3b_1x16384",
         "q3_4x4096", "q25_4x4096", "q25_1x16384", "q3_1x16384"]          # queue.sh mains() order


def rd(p):
    return open(p).read() if os.path.exists(p) else None


def f(pat, s, k=float, all_=False):
    r = re.findall(pat, s)
    return [k(x) for x in r] if all_ else (k(r[-1]) if r else None)


def wall(s):
    m = re.search(r"Elapsed \(wall clock\).*: (?:(\d+):)?(\d+):([\d.]+)", s)
    h, mi, se = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + float(se)


def hms(s):
    p = [float(x) for x in s.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2]


def ts(a, b):
    from datetime import datetime
    F = "%Y-%m-%d %H:%M:%S"
    if len(b) == 8:                     # "HH:MM:SS" on the day of a
        b = a[:11] + b
    return (datetime.strptime(b, F) - datetime.strptime(a, F)).total_seconds()


# ------------------------------------------------------------------ main proofs
def mains():
    res = {}
    for kind in ("p2", "b3", "rand"):
        recs = [json.loads(l) for l in open(f"{Q}/main/bench_{kind}.jsonl")]
        groups, cur = [], None
        for r in recs:
            if r.get("warmup") is True:
                cur = {"warm": r, "timed": [], "verify": None}; groups.append(cur)
            elif "verify_gpu" in r:
                cur["verify"] = r["verify_gpu"]
            else:
                cur["timed"].append(r)
        assert len(groups) == len(MAINS), (kind, len(groups))
        for t, g in zip(MAINS, groups):
            b, s = map(int, t.split("_")[1].split("x"))
            assert (g["warm"]["B"], g["warm"]["S"]) == (b, s), (kind, t)
            res.setdefault(t, {})[kind] = g
    for t in MAINS:     # identify by the static lookups (equal across hashes and prompts) and the main_p2 log
        lk = {res[t][k]["warm"]["lookups"] for k in ("p2", "b3", "rand")}
        assert len(lk) == 1, t
        log = rd(f"{L2}/{t}_main_p2.log")
        for r in res[t]["p2"]["timed"]:
            assert f'"prove": {r["prove"]}' in log, (t, r["prove"])
    out = {}
    for t in MAINS:
        d, R = {}, res[t]
        for k in ("p2", "b3"):
            v = [r["prove"] for r in R[k]["timed"]]
            assert len(v) == 3, (t, k)
            d[f"{k}_runs"] = v; d[f"{k}_med"] = statistics.median(v); d[f"{k}_min"] = min(v); d[f"{k}_max"] = max(v)
            d[f"{k}_warm"] = R[k]["warm"]["prove"]; d[f"{k}_verify"] = R[k]["verify"]
            d[f"{k}_host"] = max(r["host_gib"] for r in R[k]["timed"]); d[f"{k}_hostruns"] = [r["host_gib"] for r in R[k]["timed"]]
            d[f"{k}_gpu"] = max(r["gpu_gib"] for r in R[k]["timed"])
        d["rand_warm"] = R["rand"]["warm"]["prove"]; d["rand_verify"] = R["rand"]["verify"]
        d["p2_warmup"] = R["p2"]["warm"]["prove"]
        mib = {r["mib"] for k in ("p2", "b3") for r in R[k]["timed"]} | {R["rand"]["warm"]["mib"]}
        assert len(mib) == 1, (t, mib)
        d["mib"] = mib.pop(); d["lookups"] = R["p2"]["warm"]["lookups"]
        d["b3_over_p2"] = d["p2_med"] / d["b3_med"] - 1
        out[t] = d
    return out


def probes():
    r = {}
    for m in MODELS:
        s = rd(f"{L2}/{m}_8x4096_probe8.log") or ""
        g = re.search(r"GUARD: MemAvailable (\d+) GiB", s)
        o = re.search(r"OutOfMemoryError: CUDA out of memory. Tried to allocate ([\d.]+ \w+)", s)
        lay = f(r"\[run\] prove layer (\d+) alloc", s, int, all_=True)
        r[m] = dict(host_guard=bool(g), host_avail=(int(g[1]) if g else None), gpu_oom=bool(o),
                    gpu_alloc=(o[1] if o else None), last_layer=(lay[-1] if lay else None))
    return r


# ------------------------------------------------------------------ recursion
LOST = {}
for line in open(f"{L1}/LOST-record-logs.txt"):
    m = re.match(r"(\w+_\d+x\d+)\s+(record|host|record_rand)\s+([\d:.]+|-)?\s*(?:(\d+) GiB|-)?\s*(\d{4}-\S+ \S+) -> (\S+)", line)
    if m:
        LOST[(m[1], m[2])] = dict(elapsed=(hms(m[3]) if m[3] and m[3] != "-" else None), gib=m[4], t0=m[5], t1=m[6])
# 'host' rows of the LOST file have no elapsed column: progress timestamps only
for line in open(f"{L1}/LOST-record-logs.txt"):
    m = re.match(r"(\w+_\d+x\d+)\s+host\s+(\d{4}-\S+ \S+) -> (\S+)", line)
    if m:
        LOST[(m[1], "host")] = dict(elapsed=None, t0=m[2], t1=m[3])


def recursion(MAIN):
    out, SRC = {}, {}
    for t in PAIRS:
        rec, host, prep, cross, ra, rb = (rd(f"{L2}/{t}_{x}.log") for x in ("record", "host", "prep", "cross", "run_a", "run_b"))
        if t not in ("q25_1x4096", "a3b_1x4096", "q3_1x4096"):
            host = None                                    # no host reference in run 2 (a stale run-1 log was moved away)
        d, src = {}, {}
        m = re.search(r"plans \d+s: ([\d,]+) permutations, ([\d,]+) algebra ops, peak RSS (\d+) GiB", rec)
        d["perms"], d["ops"], d["rec_gib"] = int(m[1].replace(",", "")) / 1e6, int(m[2].replace(",", "")) / 1e6, int(m[3])
        d["fingerprint"] = f(r"structure fingerprint (\w+)", rec, str)
        d["cache_gib"] = f(r"saved \d+s, ([\d.]+) GiB", rec)
        src["rec_gib"] = "run 2"
        # record wall time
        r1 = rd(f"{L1}/{t}_record.log")
        if t == "q3_1x16384":
            d["rec_min"] = wall(rec) / 60; src["rec_min"] = "run 2, alone, memory-reduced code (69f4162)"
        elif (t, "record") in LOST:
            d["rec_min"] = LOST[t, "record"]["elapsed"] / 60; src["rec_min"] = "run 1 (LOST-record-logs.txt)"
            d["rec1_gib"] = int(LOST[t, "record"]["gib"])
        else:
            d["rec_min"] = wall(r1) / 60; src["rec_min"] = "run 1 log"
            m1 = re.search(r"plans \d+s: ([\d,]+) permutations, ([\d,]+) algebra ops, peak RSS (\d+) GiB", r1)
            assert int(m1[2].replace(",", "")) / 1e6 == d["ops"] and int(m1[1].replace(",", "")) / 1e6 == d["perms"], t
            d["rec1_gib"] = int(m1[3])
        d["rec2_min_parallel"] = wall(rec) / 60          # run 2 (parallel records): not used in the paper
        # host build (1x4K only)
        d["host_s"] = d["host_gib"] = d["host_major"] = None
        if host:
            d["host_s"] = f(r"\nbuild (\d+)s, peak RSS", host); d["host_gib"] = f(r"\nbuild \d+s, peak RSS (\d+)", host)
            d["host_major"] = f(r"Major \(requiring I/O\) page faults: (\d+)", host, int)
            d["host_wall2"] = wall(host)
            d["l1_digest_eq"] = f(r"transcript sha256 (\w+)", host, str) == f(r"transcript sha256 (\w+)", prep, str)
            d["host_prove_warm"] = f(r"layer-1 prove \(warm\) ([\d.]+)s", host)
            src["host_s"] = "run 2 build"
            if t == "q25_1x4096":                          # cold page cache in run 2: run 1's process wall time
                L = LOST[t, "host"]; d["host_s"] = ts(L["t0"], L["t1"]); src["host_s"] = "run 1, process wall (progress)"
                d["host_s_run2_cold"] = f(r"\nbuild (\d+)s, peak RSS", host)
        # prep
        if t == "a3b_1x16384":
            p1 = rd(f"{L1}/{t}_prep.log")
            d["prep_s"] = f(r"\nbuild (\d+)s, peak RSS", p1); src["prep_s"] = "run 1 log (pre-pin code; run 2 cold cache)"
            d["prep_s_run2_cold"] = f(r"\nbuild (\d+)s, peak RSS", prep)
        else:
            d["prep_s"] = f(r"\nbuild (\d+)s, peak RSS", prep); src["prep_s"] = "run 2"
        d["prep_gib"] = f(r"\nbuild \d+s, peak RSS (\d+)", prep)
        d["prep_major"] = f(r"Major \(requiring I/O\) page faults: (\d+)", prep, int)
        d["prep_fixed_gib"] = f(r"fixed columns \(([\d.]+) GiB\)", prep)
        d["vk_s"] = f(r"setup \(verification key, once per shape\) (\d+)s", prep)
        d["cells"] = f(r"([\d.]+)G cells", prep)
        d["l1_verify_host"] = f(r"layer-1 verify ([\d.]+)s", prep)
        d["l1_mib_alone"] = f(r"layer-1 prove \d+s, proof ([\d.]+) MiB", prep)
        # cross-proof (the random-token main proof on the circuit recorded from the WikiText proof)
        d["cross_ok"] = bool(re.search(r"layer-1 verify [\d.]+s: True", cross or "")) and "recorded statement is this proof's: False" in cross
        d["cross_gib"] = f(r"Maximum resident set size \(kbytes\): (\d+)", cross, int) / 2**20
        # pipeline runs
        d["l1_build_first"] = f(r"layer 1: build (\d+)s, peak", rb)
        d["l1_build"] = f(r"layer 1: build \(fixed columns resident\) (\d+)s", rb)
        d["l1_peak"] = f(r"layer 1: build \(fixed columns resident\) \d+s, peak RSS (\d+)", rb)
        d["l1_build_a"] = f(r"layer 1: build \(fixed columns resident\) (\d+)s", ra)
        d["l1_p2chain"] = f(r"\[build\] Poseidon2: ([\d.]+)s", rb, all_=True)[-1]
        d["l1_assemble"] = f(r"\[build\] assemble: ([\d.]+)s", rb, all_=True)[-1]
        d["l1_warm"] = f(r"layer 1: prove \(warm\) ([\d.]+)", rb); d["l1_mib"] = f(r"layer 1: prove \d+s, proof ([\d.]+) MiB", rb)
        d["load_s"] = f(r"load structure (\d+)s", rb)
        d["l2_ops"] = f(r"layer 2: record \d+s: ([\d,]+) algebra ops", ra, str)
        d["l2_ops"] = int(d["l2_ops"].replace(",", "")) / 1e6
        d["l2_recbuild"] = f(r"layer 2: record (\d+)s", ra) + f(r"layer 2: build (\d+)s", ra)
        d["l2_cells"] = f(r"layer 2: build[^\n]*?([\d.]+)G cells", rb)
        d["l2_build"] = f(r"layer 2: build from the per-shape preparation \(GPU\) ([\d.]+)s", rb)
        d["l2_warm"] = f(r"layer 2: prove \(warm\) ([\d.]+)", rb); d["l2_mib"] = f(r"layer 2: prove \d+s, proof ([\d.]+) MiB", rb)
        d["l3_build"] = f(r"client \d\): build from the per-shape preparation \(GPU\) ([\d.]+)s", rb, all_=True)
        d["l3_prove"] = f(r"client \d\): prove \(warm\) ([\d.]+)s", rb, all_=True)
        d["l3_kib"] = f(r"client \d\): prove [\d.]+s, proof (\d+) KiB", rb, all_=True)
        d["l3_cells"] = f(r"client \d\): build[^\n]*?([\d.]+)G cells", rb)
        d["l3_cols"] = f(r"columns of 2\^(\d+)", rb, int)
        d["l3_recbuild"] = f(r"client \d\): record \+ build (\d+)s", ra, all_=True)
        d["key_kib"] = f(r"key: (\d+) KiB", rb, int)
        d["verify"] = f(r"final verify, client \d .*?([\d.]+)s: True", rb, all_=True)
        d["verify_a"] = f(r"final verify, client \d .*?([\d.]+)s: True", ra, all_=True)
        d["rejected"] = rb.count(": rejected"); d["rejected_a"] = ra.count(": rejected")
        d["run_a_gib"] = f(r"Maximum resident set size \(kbytes\): (\d+)", ra, int) / 2**20
        d["run_b_gib"] = f(r"Maximum resident set size \(kbytes\): (\d+)", rb, int) / 2**20
        b = int(t.split("_")[1].split("x")[0])
        assert len(d["l3_prove"]) == b and len(d["verify"]) == b and len(d["verify_a"]) == b, t
        fin = sum(d["l3_build"]) + sum(d["l3_prove"])
        d["final"] = fin
        rcs = d["l1_build"] + d["l1_warm"] + d["l2_build"] + d["l2_warm"] + fin
        mn = MAIN[t]["p2_med"]
        d["main"] = mn; d["recursion"] = rcs; d["pipeline"] = mn + rcs; d["x"] = d["pipeline"] / mn
        d["rec_pct"] = 100 * rcs / mn
        d["proofs_pct"] = 100 * (d["l1_warm"] + d["l2_warm"] + sum(d["l3_prove"])) / mn
        d["l1b_pct"] = 100 * d["l1_build"] / mn; d["ob_pct"] = 100 * (d["l2_build"] + sum(d["l3_build"])) / mn
        d["l1_pct"] = 100 * d["l1_warm"] / mn
        d["allbuilds"] = d["l1_build"] + d["l2_build"] + sum(d["l3_build"])
        d["allproofs"] = d["l1_warm"] + d["l2_warm"] + sum(d["l3_prove"])
        d["B"] = b; d["main_per_seq"] = mn / b; d["rec_per_seq"] = rcs / b; d["pipe_per_seq"] = d["pipeline"] / b
        out[t] = d; SRC[t] = src
    return out, SRC


def progress_checks():
    """Run-2 lines of q16/progress: l1digest (a = b hashes, verified counts), cross-proof, fingerprints."""
    lines = open(f"{Q}/progress").read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("== start 2026-11-27 11:08:01"))
    r = {}
    for l in lines[i:]:
        m = re.search(r" (\w+_\d+x\d+) l1digest host=(\w*) prep=(\w+).*layer1.proof a=(\w+) b=(\w+) layer2.proof a=(\w+) b=(\w+) verified_a=(\d+)/(\d+) verified_b=(\d+)/(\d+)", l)
        if m:
            t = m[1]
            r.setdefault(t, {}).update(l1a_eq_b=m[4] == m[5], l2a_eq_b=m[6] == m[7], verified=f"{m[8]}/{m[9]} {m[10]}/{m[11]}",
                                       hostref=("no host reference" not in l), host_eq_prep=(m[2] == m[3]))
        m = re.search(r" (\w+_\d+x\d+) structure fingerprint wiki=(\w+) rand=(\w+)", l)
        if m:
            r.setdefault(m[1], {})["fp_equal"] = m[2] == m[3]
        m = re.search(r" (\w+_\d+x\d+) cross-proof: .*layer-1 verify ([\d.]+)s: (\w+)", l)
        if m:
            r.setdefault(m[1], {})["cross"] = m[3]
    return r


MAIN = mains()
REC, SRC = recursion(MAIN)
PROBE = probes()
CHK = progress_checks()
if __name__ == "__main__":
    for t in PAIRS:
        print(t, "MAIN", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in MAIN[t].items()})
        print(t, "REC", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in REC[t].items()})
        print(t, "SRC", SRC[t], "CHK", CHK.get(t))
    print("PROBE", PROBE)
    if "--json" in sys.argv:
        json.dump(dict(main=MAIN, rec=REC, src=SRC, probe=PROBE, checks=CHK), open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
