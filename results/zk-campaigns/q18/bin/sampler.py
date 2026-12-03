#!/usr/bin/python3 -u
"""1 s sampler of a process tree and of system memory state (stdlib only).
usage: sampler.py ROOTPID OUT.tsv
Columns: t (epoch s), n (processes in the tree), utime stime (s, live tree + reaped children of the tree's processes),
minflt majflt (tree, incl. reaped children), read_bytes write_bytes (/proc/<pid>/io, tree, live processes),
rss (GiB, tree), memavail cached dirty (GiB, /proc/meminfo), pgmajfault pgfault compact_stall compact_fail
compact_success allocstall pgscan_direct pgsteal_direct thp_fault_alloc thp_fault_fallback pswpin (/proc/vmstat,
cumulative), disk_free (GiB, /).  Ends when ROOTPID is gone."""
import os
import sys
import time

root, out = int(sys.argv[1]), sys.argv[2]
TCK = os.sysconf("SC_CLK_TCK")
VM = ("pgmajfault", "pgfault", "compact_stall", "compact_fail", "compact_success", "allocstall", "pgscan_direct",
      "pgsteal_direct", "thp_fault_alloc", "thp_fault_fallback", "pswpin")
cols = ["t", "n", "utime", "stime", "minflt", "majflt", "read_bytes", "write_bytes", "rss", "memavail", "cached",
        "dirty"] + list(VM) + ["disk_free"]


def stat(pid):
    with open(f"/proc/{pid}/stat") as f:
        s = f.read()
    r = s[s.rindex(")") + 2:].split()
    # fields after comm: state(0) ppid(1) ... minflt(7) cminflt(8) majflt(9) cmajflt(10) utime(11) stime(12) cutime(13) cstime(14) rss(21)
    return int(r[1]), int(r[7]) + int(r[8]), int(r[9]) + int(r[10]), int(r[11]) + int(r[13]), int(r[12]) + int(r[14]), int(r[21])


def tree():
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    s = f.read()
                ppid = int(s[s.rindex(")") + 2:].split()[1])
                kids.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError):
                pass
    res, todo = [], [root]
    while todo:
        p = todo.pop()
        res.append(p)
        todo += kids.get(p, [])
    return res


def meminfo():
    m = {}
    with open("/proc/meminfo") as f:
        for l in f:
            k, v = l.split(":")
            m[k] = int(v.split()[0])
    return m


def vmstat():
    v = {}
    with open("/proc/vmstat") as f:
        for l in f:
            k, x = l.split()
            v[k] = int(x)
    v["allocstall"] = sum(x for k, x in v.items() if k.startswith("allocstall_"))
    v["pgscan_direct"] = v.get("pgscan_direct", 0)
    v["pgsteal_direct"] = v.get("pgsteal_direct", 0)
    return v


new = not os.path.exists(out)
f = open(out, "a", buffering=1)
if new:
    f.write("\t".join(cols) + "\n")
pg = os.sysconf("SC_PAGE_SIZE")
while os.path.exists(f"/proc/{root}"):
    t = time.time()
    ps = tree()
    a = [0] * 7
    for p in ps:
        try:
            _, mi, ma, ut, st, rss = stat(p)
            a[0] += mi; a[1] += ma; a[2] += ut; a[3] += st; a[6] += rss
            with open(f"/proc/{p}/io") as g:
                d = dict(l.split(":") for l in g)
            a[4] += int(d["read_bytes"]); a[5] += int(d["write_bytes"])
        except (OSError, ValueError, KeyError):
            pass
    m, v = meminfo(), vmstat()
    sv = os.statvfs("/")
    row = [f"{t:.3f}", len(ps), f"{a[2] / TCK:.2f}", f"{a[3] / TCK:.2f}", a[0], a[1], a[4], a[5],
           f"{a[6] * pg / 2**30:.2f}", f"{m['MemAvailable'] / 2**20:.2f}", f"{m['Cached'] / 2**20:.2f}",
           f"{m['Dirty'] / 2**20:.2f}"] + [v.get(k, 0) for k in VM] + [f"{sv.f_bavail * sv.f_frsize / 2**30:.1f}"]
    f.write("\t".join(map(str, row)) + "\n")
    time.sleep(max(0.05, 1.0 - (time.time() - t)))
