#!/usr/bin/python3
"""q17 part 3: parse the timestamped pipeline logs and the 1 s traces into E/e2e.json (stdlib only).

usage: e2e_parse.py E              write E/e2e.json and print the table (all pairs and runs found in E/traces)
       e2e_parse.py E --line T R   print one summary line of pair T, run R

Per run (E/traces/<pair>_run_<r>.{ts.log,sample.tsv,gpu.csv}, also <pair>_prep):
  fields   the step times the programs print (seconds, their own clocks), named as tab:e2e:
           load_structure, l1_build_first (layer 1: build), l1_build (build, fixed columns resident), l1_setup,
           l1_prove (first), l1_prove_warm, l1_mib, l2_record / l2_build_first (run a), l2_build (from the preparation),
           l2_prove, l2_prove_warm, l2_mib, l3_build[k], l3_prove[k], l3_prove_warm[k], l3_verify[k] (client k),
           final_layer = sum_k (l3_build + l3_prove_warm), recursion = l1_build + l1_prove_warm + l2_build +
           l2_prove_warm + final_layer (the tab:e2e definition), wall (process elapsed, /usr/bin/time), peak_rss_gib
  steps    one entry per printed step line (sub=True: an indented sub-step line, interval since the previous line): its text, arrival time (epoch, from the timestamping filter), the interval
           since the previous step line (wall), and the deltas of the sampler over that interval: utime, stime (s),
           minflt, majflt, read_bytes, write_bytes (process tree), pgmajfault, compact_stall, allocstall,
           pgscan_direct, thp_fault_alloc (system); min MemAvailable and Cached, max tree RSS (GiB); mean GPU
           utilization (%) and max GPU memory (MiB) over the interval."""
import glob
import json
import os
import re
import sys
import time

NUM = r"([0-9]+(?:\.[0-9]+)?)"
PAT = [
    ("load_structure", rf"^load structure {NUM}s"),
    ("l1_build_first", rf"^layer 1: build {NUM}s"),
    ("l1_build", rf"^layer 1: build \(fixed columns resident\) {NUM}s"),
    ("l1_setup", rf"^layer 1: setup \(\w+\) {NUM}s"),
    ("l1_prove", rf"^layer 1: prove {NUM}s"),
    ("l1_prove_warm", rf"^layer 1: prove \(warm\) {NUM}s"),
    ("l2_record", rf"^layer 2: record {NUM}s"),
    ("l2_build_first", rf"^layer 2: build {NUM}s"),
    ("l2_build", rf"^layer 2: build from the per-shape preparation \(GPU\) {NUM}s"),
    ("l2_setup", rf"^layer 2: setup \(\w+\) {NUM}s"),
    ("l2_prove", rf"^layer 2: prove {NUM}s"),
    ("l2_prove_warm", rf"^layer 2: prove \(warm\) {NUM}s"),
]
L3 = [("l3_build", rf"^layer 3 \(zero knowledge, client (\d+)\): (?:build from the per-shape preparation \(GPU\)|record \+ build) {NUM}s"),
      ("l3_prove", rf"^layer 3 \(zero knowledge, client (\d+)\): prove {NUM}s"),
      ("l3_prove_warm", rf"^layer 3 \(zero knowledge, client (\d+)\): prove \(warm\) {NUM}s"),
      ("l3_verify", rf"^final verify, client (\d+) .* {NUM}s: True")]
DELTA = ("utime", "stime", "minflt", "majflt", "read_bytes", "write_bytes", "pgmajfault", "compact_stall", "allocstall",
         "pgscan_direct", "thp_fault_alloc")


def read_ts(f):
    out = []
    for l in open(f, errors="replace"):
        p = l.rstrip("\n").split(" ", 1)
        if len(p) == 2:
            try:
                out.append((float(p[0]), p[1]))
            except ValueError:
                pass
    return out


def read_tsv(f):
    if not os.path.exists(f):
        return []
    ls = open(f).read().splitlines()
    if not ls:
        return []
    h = ls[0].split("\t")
    rows = []
    for l in ls[1:]:
        v = l.split("\t")
        if len(v) == len(h):
            try:
                rows.append({k: float(x) for k, x in zip(h, v)})
            except ValueError:
                pass
    return rows


def read_gpu(f):
    rows = []
    if not os.path.exists(f):
        return rows
    for l in open(f):
        p = [x.strip() for x in l.split(",")]
        if len(p) < 3:
            continue
        try:
            ts, ms = p[0].split(".") if "." in p[0] else (p[0], "0")
            t = time.mktime(time.strptime(ts, "%Y/%m/%d %H:%M:%S")) + float("0." + ms)
            rows.append((t, float(p[1]), float(p[2])))
        except ValueError:
            pass
    return rows


def at(rows, t):
    """The last sample at or before t (else the first)."""
    best = rows[0] if rows else None
    for r in rows:
        if r["t"] <= t:
            best = r
        else:
            break
    return best


def parse_run(base):
    lines = read_ts(base + ".ts.log")
    smp = read_tsv(base + ".sample.tsv")
    gpu = read_gpu(base + ".gpu.csv")
    f, steps = {}, []
    l3 = {}
    t_prev = smp[0]["t"] if smp else (lines[0][0] if lines else 0)
    t_any = t_prev
    for t, txt in lines:
        if "Warning" in txt or not re.search(rf"{NUM}s\b", txt):
            continue
        sub = txt.startswith(" ")
        for k, pat in PAT:
            m = re.match(pat, txt)
            if m and k not in f:
                f[k] = float(m.group(1))
        for k, pat in L3:
            m = re.match(pat, txt)
            if m:
                l3.setdefault(k, {})[int(m.group(1))] = float(m.group(2))
        m = re.search(r"proof ([0-9.]+) MiB", txt)
        if m:
            f["l1_mib" if txt.startswith("layer 1") else "l2_mib" if txt.startswith("layer 2") else "_"] = float(m.group(1))
        t0 = t_any if sub else t_prev
        st = dict(text=txt.strip()[:200], sub=sub, t=round(t, 3), wall=round(t - t0, 3))
        if smp:
            a, b = at(smp, t0), at(smp, t)
            for k in DELTA:
                if k in a:
                    st[k] = b[k] - a[k]
            iv = [r for r in smp if t0 <= r["t"] <= t] or [b]
            st["memavail_min"] = min(r["memavail"] for r in iv)
            st["cached_min"] = min(r["cached"] for r in iv)
            st["rss_max"] = max(r["rss"] for r in iv)
        gv = [g for g in gpu if t0 <= g[0] <= t]
        if gv:
            st["gpu_util_mean"] = round(sum(g[1] for g in gv) / len(gv), 1)
            st["gpu_mem_max"] = max(g[2] for g in gv)
        steps.append(st)
        t_any = t
        if not sub:
            t_prev = t
    for k, d in l3.items():
        f[k] = [d[i] for i in sorted(d)]
    raw = open(base + ".log", errors="replace").read() if os.path.exists(base + ".log") else ""
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", raw)
    if m:
        p = [float(x) for x in m.group(1).split(":")]
        f["wall"] = round(p[-1] + 60 * p[-2] + (3600 * p[-3] if len(p) > 2 else 0), 2)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", raw)
    if m:
        f["peak_rss_gib"] = round(int(m.group(1)) / 2**20, 1)
    if "l3_build" in f and "l3_prove_warm" in f:
        f["final_layer"] = round(sum(f["l3_build"]) + sum(f["l3_prove_warm"]), 2)
    if all(k in f for k in ("l1_build", "l1_prove_warm", "l2_build", "l2_prove_warm", "final_layer")):
        f["recursion"] = round(f["l1_build"] + f["l1_prove_warm"] + f["l2_build"] + f["l2_prove_warm"] + f["final_layer"], 2)
    if smp:
        f["run_deltas"] = {k: smp[-1][k] - smp[0][k] for k in DELTA if k in smp[0]}
    return dict(fields=f, steps=steps)


def main():
    E = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "--line":
        t, r = sys.argv[3], sys.argv[4]
        d = parse_run(f"{E}/traces/{t}_run_{r}")
        f = d["fields"]
        s2 = next((s for s in d["steps"] if s["text"].startswith("layer 2: build") and not s["sub"]), {})
        g = lambda k: f.get(k, float("nan"))
        print(f"l1 build {g('l1_build')} prove(warm) {g('l1_prove_warm')} | l2 build {g('l2_build')} prove(warm) "
              f"{g('l2_prove_warm')} | final {g('final_layer')} | recursion {g('recursion')} | wall {g('wall')} s, "
              f"peak RSS {g('peak_rss_gib')} GiB | l2 build interval: majflt {s2.get('majflt', '?'):.0f}, "
              f"read {s2.get('read_bytes', 0) / 2**30:.1f} GiB, compact_stall {s2.get('compact_stall', '?'):.0f}, "
              f"utime {s2.get('utime', 0):.0f} s, stime {s2.get('stime', 0):.0f} s"
              if s2 else f"recursion {g('recursion')} wall {g('wall')}")
        return
    out = {}
    for fn in sorted(glob.glob(f"{E}/traces/*.ts.log")):
        b = fn[:-len(".ts.log")]
        name = os.path.basename(b)
        m = re.match(r"(\w+_\d+x\d+)_(run_[a-d]|prep)$", name)
        if not m:
            continue
        out.setdefault(m.group(1), {})[m.group(2)] = parse_run(b)
    json.dump(out, open(f"{E}/e2e.json.tmp", "w"), indent=1)
    os.replace(f"{E}/e2e.json.tmp", f"{E}/e2e.json")
    for t, runs in out.items():
        for r, d in sorted(runs.items()):
            f = d["fields"]
            if r == "prep":
                continue
            print(f"{t:12s} {r}: l1 {f.get('l1_build', '-')}/{f.get('l1_prove_warm', '-')} l2 {f.get('l2_build', f.get('l2_build_first', '-'))}"
                  f"/{f.get('l2_prove_warm', '-')} final {f.get('final_layer', '-')} recursion {f.get('recursion', '-')} wall {f.get('wall', '-')}")


if __name__ == "__main__":
    main()
