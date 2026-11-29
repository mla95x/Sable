"""Recursion ablations on glm53-zk 96944ee, 1 x 4K, one request per zkserve process (glm_runs/bench/onceonly3.sh,
onceonly3b.sh): table from rec.log, no hand-typed numbers.  warm / warmctl: the process that builds the per-shape
layer-1 skeleton (cold).  ctl: default environment; noprepram: ZK_PREP_RAM=0 (outer-layer preparations not kept in
RAM); nop2ord: ZK_P2ORD=0 (level-ordered Poseidon2 evaluation; run with ZK_ALLOW_STALE=1, caches unchanged).  Every
process's layers 1-3 are byte-identical to the re-recording's (once.log, 'equal').
  python abl_rec_table.py [rec.log] > abl_rec.md"""
import re
import sys

P = sys.argv[1] if len(sys.argv) > 1 else __file__.rsplit("/", 1)[0] + "/rec.log"
PATS = (("struct", r"\[request\] structure ([\d.]+)s"), ("l1b", r"layer 1: build (\d+)s"), ("l1p", r"layer 1: prove (\d+)s"),
        ("l2b", r"layer 2: build from the per-shape preparation \(GPU\) ([\d.]+)s"), ("l2p", r"layer 2: prove (\d+)s"),
        ("l3b", r"layer 3: build from the per-shape preparation \(GPU\) ([\d.]+)s"), ("l3p", r"layer 3: prove (\d+)s"),
        ("wall", r"\[zkserve\] off\d+_\d+: (\d+)s"), ("perms", r"'ev:perms': ([\d.]+)"))
cur, rows = None, []
for line in open(P, errors="replace"):
    m = re.search(r"== process (\S+) \(offset (\d+)\)", line)
    if m:
        cur = dict(tag=m.group(1), off=m.group(2))
        rows.append(cur)
        continue
    if cur is None:
        continue
    for k, pat in PATS:
        m = re.search(pat, line)
        if m and k not in cur:
            cur[k] = float(m.group(1))
print("# GLM recursion ablations, 1 x 4K, glm53-zk 96944ee (one request per process)\n")
print("| Process | Offset | Request (s) | Structure load (s) | L1 build (s) | L1 prove (s) | L2 build (s) | L2 prove (s) | "
      "L3 build+prove (s) | Poseidon2 permutation evaluation, first layer build (s) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    g = lambda k: f"{r[k]:.0f}" if k in r else "-"
    print(f"| {r['tag']} | {r['off']} | {g('wall')} | {g('struct')} | {g('l1b')} | {g('l1p')} | {g('l2b')} | {g('l2p')} | "
          f"{r.get('l3b', 0) + r.get('l3p', 0):.1f} | {r.get('perms', '-')} |")
