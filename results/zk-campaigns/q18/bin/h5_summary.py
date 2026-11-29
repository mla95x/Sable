"""(H5) evidence of campaign q18 (k8-qwen a418cd6, code id 50b7a4eea5afaa15) over both machines: per configuration the
layer-1 check (writer identifiers, largest per-identifier read bound and its tag, as a share of p, table lookups, check
time) from the prep, the layer-2 and final-layer checks from run a, and the byte identity with q16 run 2.
usage: python3 h5_summary.py  (reads q18/progress and q18/glm/progress; writes q18/h5_summary.txt and prints it)"""
import re

P = 2130706433
Q = "/home/moonmath/zkbench/q18"
PAIRS = ["q25_1x4096", "q25_2x4096", "q25_4x4096", "q25_1x16384", "q3_1x4096", "q3_2x4096", "q3_4x4096", "q3_1x16384",
         "a3b_1x4096", "a3b_2x4096", "a3b_4x4096", "a3b_1x16384"]
W = re.compile(r"\[writers\] (\d+) domains: (\d+) memory tags, ([\d,]+) writer identifiers .*?max reads of one identifier "
               r"per tag \(bound, \* exact\): (.*?); table-tag lookups: (.*?) \(total ([\d,]+)\); all < p = [\d,]+; "
               r"([\d.]+)s on (\d+) threads")


def parse(line):
    m = W.search(line)
    if not m:
        return None
    reads = {}
    for kv in m.group(4).split(", "):
        t, b = kv.split(": ")
        reads[int(t)] = int(b.rstrip("*").replace(",", ""))
    tag = max(reads, key=reads.get)
    return dict(domains=int(m.group(1)), ids=int(m.group(3).replace(",", "")), tag=tag, bound=reads[tag],
                tables=int(m.group(6).replace(",", "")), secs=float(m.group(7)), threads=int(m.group(8)))


def main():
    lines = [(src, l) for src, f in (("Qwen", f"{Q}/progress"), ("GLM", f"{Q}/glm/progress")) for l in open(f)]
    out, worst = [], 0
    for t in PAIRS:
        where = {s for s, l in lines if f" {t} hashes " in l and "(equal to q16 run 2)" in l}
        assert len(where) >= 1, f"{t}: no byte identity with q16"
        src = sorted(where)[0]
        ls = [l for s, l in lines if s == src]
        fp = [l for l in ls if f" {t} record: " in l][-1]
        dg = [l for l in ls if f" {t} prep: l1digest" in l][-1]
        assert "equal" in fp and "equal" in dg, t
        l1 = parse([l for l in ls if f" {t} prep: [writers]" in l][-1])
        ra = [parse(l) for l in ls if f" {t} run_a: [writers]" in l]
        ra = [x for x in ra if x]
        assert len(ra) >= 3, (t, len(ra))       # run a: layer 1 (key recomputed), layer 2, one final layer per client
        l2, fin = ra[1], ra[2:]
        hs = [l for l in ls if f" {t} hashes " in l][-1]
        h = re.findall(r"a=([0-9a-f]{16})", hs)
        allw = [l1] + ra
        worst = max(worst, max(x["bound"] for x in allw) / P)
        assert all(x["bound"] < P and x["tables"] < P for x in allw)
        out.append(f"{t:12s} {src:4s} L1 {l1['ids']:>13,} ids, max read {l1['bound']:>13,} (tag {l1['tag']}, "
                   f"{l1['bound'] / P:.3f} p), tables {l1['tables']:,}, check {l1['secs']:.1f}s/{l1['threads']}t; "
                   f"L2 {l2['ids']:,} ids {l2['secs']:.1f}s; final x{len(fin)} up to {max(x['ids'] for x in fin):,} ids "
                   f"{max(x['secs'] for x in fin):.1f}s each; "
                   f"layer1 {h[0]} layer2 {h[1]} = q16; layer 1 check in run a {ra[0]['secs']:.1f}s")
    out.append(f"12/12 configurations: record fingerprint, layer-1 digest and layer-1/2 proof hashes equal to q16 run 2; "
               f"every check passed; largest read bound {worst:.3f} p")
    open(f"{Q}/h5_summary.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
