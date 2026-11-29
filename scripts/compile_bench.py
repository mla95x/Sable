"""Offline NVRTC compile timing of dumped kernel sources (kern.py ZK_COMPILE_DUMP / ZK_COMPILE_LOG) at
several fast-compile levels, each compile in its own process with an empty CuPy cache, all in parallel.

  python -m scripts.compile_bench LOG.jsonl SRCDIR OUT.json SHA[,SHA...] LEVEL[,LEVEL...]"""
import json
import os
import subprocess
import sys
import tempfile
import time

_ONE = r"""
import sys, time, json, cupy as cp
src = open(sys.argv[1]).read(); opts = tuple(json.loads(sys.argv[2]))
t = time.time(); cp.RawModule(code=src, options=opts).compile(); print(time.time() - t)
"""


def main(log, srcdir, out, shas, levels):
    rows = {}
    for line in open(log):
        r = json.loads(line)
        rows[r["sha"]] = r
    jobs = []
    for sha in shas.split(","):
        opts = [o for o in rows[sha]["opts"] if not o.startswith("-Ofc=")]
        for lv in levels.split(","):
            o = opts + ([f"-Ofc={lv}"] if lv != "none" else [])
            cache = tempfile.mkdtemp(prefix="cupyc_")
            env = dict(os.environ, CUPY_CACHE_DIR=cache)
            p = subprocess.Popen([sys.executable, "-c", _ONE, os.path.join(srcdir, f"{sha}.cu"), json.dumps(o)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            jobs.append((sha, lv, p, time.time()))
    res = []
    for sha, lv, p, t0 in jobs:
        o, e = p.communicate()
        secs = float(o.strip().splitlines()[-1]) if p.returncode == 0 else None
        res.append(dict(sha=sha, level=lv, secs=secs, chars=rows[sha]["chars"], err=None if secs else e[-500:]))
        print(res[-1], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
