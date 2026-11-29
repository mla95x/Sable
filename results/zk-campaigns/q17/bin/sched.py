#!/usr/bin/python3 -u
"""q17 scheduler (stdlib only; started by q17/run.sh under systemd unit zk-queue11).

Jobs are `bash q17/bin/job.sh NAME`, each resumable; the scheduler is the only writer of q17/state
("NAME RC TIME": RC 0 done, 2 check failed (no retry), P preempted, I interrupted (scheduler stopped), other: failure,
retried up to MAXTRY attempts).  Rules (user, 2026-11-28):
  * timed_<pair> (pipeline runs b, c, d) runs alone: when one is ready, no new non-preemptible job starts; running
    preemptible jobs (accuracy, resumable) keep the GPU busy until only they remain, then they are preempted
    (SIGTERM to the process group) and the timed job starts; nothing starts while it runs.
  * GPU: one job at a time (weights in q17/sched.conf may let accuracy jobs share it); Part 3 GPU steps (prep, run_a)
    preempt accuracy jobs.  Only one pair at a time is between its prep and the end of its timed runs.
  * host memory: a job starts if MemAvailable - sum over running jobs of (projected peak - current RSS) - its projected
    peak >= MEM_RESERVE GiB; below EMERG GiB the newest preemptible job is stopped, then the newest non-timed job.
  * disk: projected free = baseline - (caches of the pairs in flight + the largest prep/outprep/run set) >= 60 GiB, and
    df >= 60 GiB, at every admission; baseline = df + q17 working data at start.
  * gsm8k jobs (no checkpoint in scripts/acc.py, not preemptible) have the lowest priority of the required jobs and
    never start while a timed job waits: they fill the GPU when nothing else fits (e.g. beside a 16K record).
Runtime knobs (q17/sched.conf, JSON, read at every step): hold_gpu (true: start no GPU job), extra_reserve (GiB added
to MEM_RESERVE), gpu_weight ({job-name glob: weight}, default 1 = the whole GPU).
Status every minute: q17/status.  Log: q17/logs/sched.log."""
import fnmatch
import json
import os
import shutil
import signal
import subprocess
import sys
import time

Q = "/home/moonmath/zkbench/q17"
E = Q + "/e2e"
STATE, PROG, CONF, STATUS = Q + "/state", Q + "/progress", Q + "/sched.conf", Q + "/status"
SLOG = Q + "/logs/sched.log"
MEM_RESERVE, EMERG, DISK_MARGIN, MAXTRY, POLL = 20, 16, 60, 3, 10

PAIRS = ["q25_1x4096", "a3b_1x4096", "q3_1x4096", "a3b_1x16384", "q25_2x4096", "a3b_2x4096", "q3_2x4096",
         "a3b_4x4096", "q3_4x4096", "q25_4x4096", "q25_1x16384", "q3_1x16384"]
# projected host peaks (GiB): q16 run 2 maximum RSS (zkbench/q16/logs, /usr/bin/time) x 1.1; the current code's are
# lower (memory work, q3 4x4K check 111/135/117 -> 93/94/84 GiB), so these are upper bounds
_r = dict(q25_1x4096=(59, 65, 51), a3b_1x4096=(48, 44, 36), q3_1x4096=(63, 77, 61), a3b_1x16384=(88, 112, 91),
          q25_2x4096=(65, 77, 58), a3b_2x4096=(52, 53, 41), q3_2x4096=(78, 97, 76), a3b_4x4096=(58, 67, 56),
          q3_4x4096=(111, 135, 117), q25_4x4096=(94, 123, 102), q25_1x16384=(163, 171, 153), q3_1x16384=(162, 165, 152))
REC_MEM = {t: round(v[0] * (1.05 if t.endswith("16384") else 1.1)) for t, v in _r.items()}   # 16K: q3's 162 is the
# current code's own measurement (q16 ran that pair after the memory work); q25's 163 is an old-code upper bound
LOAD_S = 900
PREP_MEM = {t: round(v[1] * 1.1) for t, v in _r.items()}
RUNA_MEM = {t: round(v[2] * 1.1) for t, v in _r.items()}
# disk (GiB): R = record cache (.pkl + .bufs, q16 run 2 du + margin); G = prep + outprep (x 1.1) + two run outputs + 5
RDISK = dict(q25_1x4096=30, a3b_1x4096=21, q3_1x4096=35, a3b_1x16384=48, q25_2x4096=36, a3b_2x4096=25, q3_2x4096=44,
             a3b_4x4096=31, q3_4x4096=62, q25_4x4096=52, q25_1x16384=86, q3_1x16384=108)
# q16 run 2 record wall times (min): a running record projected to end within SOON s keeps new preemptible GPU jobs
# from starting (each preemption by a Part 3 GPU step costs a model reload)
REC_MIN = dict(q25_1x4096=24, a3b_1x4096=19, q3_1x4096=27, a3b_1x16384=48, q25_2x4096=29, a3b_2x4096=21, q3_2x4096=37,
               a3b_4x4096=28, q3_4x4096=55, q25_4x4096=48, q25_1x16384=116, q3_1x16384=115)
SOON = 600
GDISK = dict(q25_1x4096=50, a3b_1x4096=39, q3_1x4096=58, a3b_1x16384=96, q25_2x4096=61, a3b_2x4096=47, q3_2x4096=74,
             a3b_4x4096=64, q3_4x4096=112, q25_4x4096=101, q25_1x16384=150, q3_1x16384=187)


def build_jobs():
    J = []
    for t in PAIRS:
        J += [dict(name=f"rec_{t}", kind="rec", pair=t, mem=REC_MEM[t], gpu=0, prio=10, pre=False, deps=[]),
              dict(name=f"prep_{t}", kind="prep", pair=t, mem=PREP_MEM[t], gpu=1, prio=30, pre=False, deps=[f"rec_{t}"]),
              dict(name=f"runa_{t}", kind="runa", pair=t, mem=RUNA_MEM[t], gpu=1, prio=31, pre=False, deps=[f"prep_{t}"]),
              dict(name=f"timed_{t}", kind="timed", pair=t, mem=0, gpu=1, prio=40, pre=False, deps=[f"runa_{t}"])]
    for m in ("q25", "q3", "a3b"):
        J += [dict(name=f"p1_{m}_fo", kind="acc", mem=45, gpu=1, prio=22, pre=True, deps=[]),
              dict(name=f"p1_{m}_bf16", kind="acc", mem=8, gpu=1, prio=21, pre=True, deps=[])]
    J.append(dict(name="p1_summary", kind="cpu", mem=4, gpu=0, prio=50, pre=False,
                  deps=[f"p1_{m}_{v}" for m in ("q25", "q3", "a3b") for v in ("fo", "bf16")]))
    for m in ("q3", "a3b"):
        for task in ("wiki", "mmlu"):
            for v in ("fo", "bf16"):
                J.append(dict(name=f"p2_{m}_{task}_{v}", kind="acc", mem=45 if v == "fo" else 8, gpu=1,
                              prio=15 - (task == "mmlu"), pre=True, deps=[]))
        for v in ("fo", "bf16"):
            J.append(dict(name=f"p2_{m}_gsm8k_{v}", kind="acc", mem=45 if v == "fo" else 8, gpu=1, prio=6, pre=False,
                          deps=[]))   # no checkpoint: lowest required priority, never started while a timed job waits
    J.append(dict(name="p2_summary", kind="cpu", mem=8, gpu=0, prio=50, pre=False,
                  deps=[j["name"] for j in J if j["name"].startswith("p2_")]))
    for m in ("q25", "q3", "a3b"):
        for v in ("fo", "bf16"):
            J.append(dict(name=f"p1x_{m}_{v}", kind="acc", mem=45 if v == "fo" else 8, gpu=1, prio=5, pre=True,
                          deps=[f"p1_{m}_{v}"], optional=True))
    J.append(dict(name="p1x_summary", kind="cpu", mem=4, gpu=0, prio=50, pre=False, optional=True,
                  deps=[f"p1x_{m}_{v}" for m in ("q25", "q3", "a3b") for v in ("fo", "bf16")]))
    J.append(dict(name="e2e_summary", kind="cpu", mem=2, gpu=0, prio=50, pre=False, deps=[f"timed_{t}" for t in PAIRS]))
    return J


def now():
    return time.strftime("%F %T")


def slog(msg):
    with open(SLOG, "a") as f:
        f.write(f"{now()} {msg}\n")


def prog(msg):
    with open(PROG, "a") as f:
        f.write(f"{now()} {msg}\n")


def read_state():
    st = {}
    if os.path.exists(STATE):
        for l in open(STATE):
            p = l.split()
            if len(p) >= 2:
                st.setdefault(p[0], []).append(p[1])
    return st


def write_state(name, rc):
    with open(STATE, "a") as f:
        f.write(f"{name} {rc} {now()}\n")


def conf():
    try:
        return json.load(open(CONF))
    except (OSError, ValueError):
        return {}


def meminfo_gib(key="MemAvailable"):
    for l in open("/proc/meminfo"):
        if l.startswith(key + ":"):
            return int(l.split()[1]) / 2**20
    return 0.0


def df_gib():
    s = os.statvfs("/")
    return s.f_bavail * s.f_frsize / 2**30


def du_gib(paths):
    tot = 0
    for p in paths:
        if os.path.exists(p):
            r = subprocess.run(["du", "-sb", p], capture_output=True, text=True)
            try:
                tot += int(r.stdout.split()[0])
            except (ValueError, IndexError):
                pass
    return tot / 2**30


def tree_rss_gib(pid):
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                s = open(f"/proc/{d}/stat").read()
                kids.setdefault(int(s[s.rindex(")") + 2:].split()[1]), []).append(int(d))
            except (OSError, ValueError):
                pass
    tot, todo = 0, [pid]
    while todo:
        p = todo.pop()
        todo += kids.get(p, [])
        try:
            for l in open(f"/proc/{p}/status"):
                if l.startswith("VmRSS:"):
                    tot += int(l.split()[1])
        except OSError:
            pass
    return tot / 2**20


class Sched:
    def __init__(self):
        self.jobs = build_jobs()
        self.by = {j["name"]: j for j in self.jobs}
        self.run = {}          # name -> dict(proc, start, job)
        self.stopping = False
        self.excl_wait_logged = None
        self.status_t = 0
        self.wait_logged, self.idle_since, self.stall_logged, self.last_emerg = {}, None, False, 0
        st = read_state()
        self.baseline = df_gib() + du_gib([E + "/cache", E + "/prep", E + "/outprep", E + "/store", E + "/runs"])
        slog(f"start pid {os.getpid()}: disk baseline {self.baseline:.0f} GiB (df {df_gib():.0f}), "
             f"{sum(1 for j in self.jobs if 'rc0' in self.status(j, st))} jobs done")
        signal.signal(signal.SIGTERM, self.on_term)
        signal.signal(signal.SIGINT, self.on_term)

    def on_term(self, *_):
        self.stopping = True

    # ------------------------------------------------------------ state
    def status(self, j, st):
        rcs = st.get(j["name"], [])
        if "0" in rcs:
            return "rc0"
        if "2" in rcs:
            return "failed"
        fails = [r for r in rcs if r not in ("P", "I")]
        if len(fails) >= MAXTRY:
            return "failed"
        return "todo"

    def attempts(self, name, st):
        return len(st.get(name, [])) + 1

    def done(self, name, st):
        return "0" in st.get(name, [])

    def blocked(self, j, st, seen=None):
        """A job is blocked when one of its dependencies (transitively) failed."""
        for d in j["deps"]:
            dj = self.by[d]
            if self.status(dj, st) == "failed" or self.blocked(dj, st):
                return True
        return False

    def ready(self, j, st):
        return (self.status(j, st) == "todo" and j["name"] not in self.run and not self.blocked(j, st)
                and all(self.done(d, st) for d in j["deps"]))

    # ------------------------------------------------------------ resources
    def gpu_weight(self, j):
        w = j["gpu"]
        for pat, v in conf().get("gpu_weight", {}).items():
            if fnmatch.fnmatch(j["name"], pat):
                w = v
        return w

    def gpu_used(self):
        return sum(self.gpu_weight(r["job"]) for r in self.run.values())

    def jmem(self, j):
        """Projected host peak (GiB); sched.conf {"mem": {glob: GiB}} overrides.  BF16 acc jobs: 4.8 GiB measured
        (q17 validation, transformers loads the safetensors to the GPU), F_O: 35 GiB (torch.load of the model file)."""
        m = j["mem"]
        for pat, v in conf().get("mem", {}).items():
            if fnmatch.fnmatch(j["name"], pat):
                m = v
        return m

    def reserve(self, r):
        """Memory a running job may still take: projected peak - current RSS; accuracy jobs peak while loading the
        weights (torch.load / from_pretrained on the host), so after LOAD_S their reservation is 0."""
        if r["job"]["kind"] == "acc" and time.time() - r["start"] > LOAD_S:
            return 0.0
        return max(0.0, self.jmem(r["job"]) - tree_rss_gib(r["proc"].pid))

    def mem_ok(self, j, excl=()):
        """excl: running jobs counted as stopped (their RSS returned).  A job is admissible when no other job runs
        (the largest steps, 16K record and prep at 162-171 GiB, ran alone in q16 with the 12 GiB guard)."""
        if not [n for n in self.run if n not in excl]:
            return True
        res = sum(self.reserve(r) for n, r in self.run.items() if n not in excl)
        back = sum(tree_rss_gib(self.run[n]["proc"].pid) for n in excl if n in self.run)
        return meminfo_gib() + back - res - self.jmem(j) >= MEM_RESERVE + conf().get("extra_reserve", 0)

    def inflight(self, st):
        """Pairs whose record started (or finished) and whose timed job is not finished."""
        out = []
        for t in PAIRS:
            started = f"rec_{t}" in self.run or self.done(f"rec_{t}", st) or os.path.exists(f"{E}/cache/cache_{t}.pkl")
            if started and not self.done(f"timed_{t}", st) and self.status(self.by[f"timed_{t}"], st) != "failed":
                out.append(t)
        return out

    def gslot(self, st):
        """The pair between its prep start and the end of its timed runs (at most one)."""
        for t in PAIRS:
            if (f"prep_{t}" in self.run or self.done(f"prep_{t}", st)) and not self.done(f"timed_{t}", st) \
                    and self.status(self.by[f"timed_{t}"], st) != "failed":
                return t
        return None

    def disk_ok(self, t, st):
        fl = self.inflight(st)
        pairs = fl + ([t] if t not in fl else [])
        need = sum(RDISK[p] for p in pairs) + max(GDISK[p] for p in pairs)
        if self.baseline - need < DISK_MARGIN and not fl and not os.path.exists(Q + "/STALE_FREED"):
            self.free_stale()
        return self.baseline - need >= DISK_MARGIN and df_gib() >= DISK_MARGIN

    def free_stale(self):
        """q16 leftovers that no job reads (looked at 2026-11-28): q16/cache/*.pkl (record structures whose .bufs q16
        deleted, unusable for proving) and q16/out/*/layer1.pkl (layer-1 intermediates of finished runs whose proof
        hashes are logged; the proofs stay).  Deleted only when a pair (Qwen3-32B 16K) cannot fit otherwise."""
        import glob
        fs = glob.glob("/home/moonmath/zkbench/q16/cache/*.pkl") + glob.glob("/home/moonmath/zkbench/q16/out/*/layer1.pkl")
        n = sum(os.path.getsize(f) for f in fs) / 2**30
        for f in fs:
            os.remove(f)
        self.baseline += n
        open(Q + "/STALE_FREED", "w").write(f"{now()} {len(fs)} files {n:.0f} GiB\n")
        prog(f"disk: freed {n:.0f} GiB of stale q16 files ({len(fs)}: q16/cache/*.pkl, q16/out/*/layer1.pkl); "
             f"baseline now {self.baseline:.0f} GiB")

    # ------------------------------------------------------------ processes
    def launch(self, j, st):
        n = self.attempts(j["name"], st)
        env = dict(os.environ, Q17_ATTEMPT=str(n))
        out = open(f"{Q}/logs/job_{j['name']}.out", "a")
        out.write(f"== {now()} attempt {n}\n")
        out.flush()
        p = subprocess.Popen(["bash", f"{Q}/bin/job.sh", j["name"]], stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True, env=env, cwd="/home/moonmath/Sable-gpubuild")
        self.run[j["name"]] = dict(proc=p, start=time.time(), job=j, out=out)
        slog(f"launch {j['name']} pid {p.pid} attempt {n} (MemAvailable {meminfo_gib():.0f} GiB, df {df_gib():.0f} GiB)")
        prog(f"{j['name']} start" + (f" (attempt {n})" if n > 1 else ""))

    def kill(self, name, why, mark):
        r = self.run.get(name)
        if not r:
            return
        r["killed"] = mark
        slog(f"stop {name} ({why})")
        try:
            os.killpg(r["proc"].pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        r["term"] = time.time()

    def reap(self):
        for name, r in list(self.run.items()):
            rc = r["proc"].poll()
            if rc is None:
                if "term" in r and time.time() - r["term"] > 60:
                    try:
                        os.killpg(r["proc"].pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                continue
            try:                                      # leftovers of the group (tail, sampler)
                os.killpg(r["proc"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            r["out"].close()
            mins = (time.time() - r["start"]) / 60
            mark = r.get("killed")
            code = mark if mark else str(rc)
            write_state(name, code)
            del self.run[name]
            slog(f"exit {name} rc {rc} mark {mark} after {mins:.0f} min")
            prog(f"{name} " + ({"P": "preempted", "I": "interrupted"}.get(mark, f"exit {rc}")) + f" ({mins:.0f} min)")

    # ------------------------------------------------------------ policy
    def step(self):
        st = read_state()
        self.reap()
        st = read_state()
        todo = [j for j in self.jobs if self.status(j, st) == "todo" and not self.blocked(j, st)]
        req = [j for j in todo if not j.get("optional")]
        if not req and not self.run:
            opt = [j for j in todo if j.get("optional")]
            if not opt:
                return False
        # memory emergency
        ma = meminfo_gib()
        if ma < EMERG and self.run and time.time() - self.last_emerg > 60:
            pre = sorted([r for r in self.run.values() if r["job"]["pre"] and "term" not in r], key=lambda r: -r["start"])
            other = sorted([r for r in self.run.values() if r["job"]["kind"] != "timed" and "term" not in r],
                           key=lambda r: -r["start"])
            victim = (pre or other or [None])[0]
            if victim:
                prog(f"memory: MemAvailable {ma:.1f} GiB < {EMERG}: stopping {victim['job']['name']} (rerun later)")
                self.kill(victim["job"]["name"], f"MemAvailable {ma:.1f} GiB", "P")
                self.last_emerg = time.time()
        if any(r["job"]["kind"] == "timed" for r in self.run.values()):
            return True
        ready = [j for j in self.jobs if self.ready(j, st)]
        timed = [j for j in ready if j["kind"] == "timed"]
        if timed and not conf().get("hold_gpu"):
            nonpre = [n for n, r in self.run.items() if not r["job"]["pre"]]
            if not self.run:
                self.launch(timed[0], st)
                self.excl_wait_logged = None
                return True
            if not nonpre:
                for n in list(self.run):
                    if "term" not in self.run[n]:
                        self.kill(n, f"{timed[0]['name']} needs the machine alone", "P")
                return True
            if self.excl_wait_logged != tuple(sorted(nonpre)):
                self.excl_wait_logged = tuple(sorted(nonpre))
                slog(f"{timed[0]['name']} waits for {', '.join(nonpre)} (no new non-preemptible job meanwhile)")
            cands = [j for j in ready if j["pre"]]
        else:
            cands = [j for j in ready if j["kind"] != "timed"]
        p3_left = any(self.status(self.by[f"timed_{t}"], st) == "todo" and not self.blocked(self.by[f"timed_{t}"], st)
                      for t in PAIRS)
        cands = [j for j in cands if not (j.get("gate") == "after_p3" and p3_left)]
        # records: in pair order, one candidate (the first not started), disk- and memory-admitted
        recs = [j for j in cands if j["kind"] == "rec"]
        gs0 = self.gslot(st)
        pre_gpu0 = [n for n, r in self.run.items() if r["job"]["pre"] and r["job"]["gpu"]]
        starving = [j["name"] for j in cands if j["kind"] in ("prep", "runa") and (j["kind"] == "runa" or gs0 in (None, j["pair"]))
                    and not self.mem_ok(j, excl=pre_gpu0)]
        if starving and recs:
            if self.wait_logged.get("recs") != starving:
                self.wait_logged["recs"] = starving
                slog(f"no new record while {starving} waits for host memory")
            recs = []
        if recs:
            j = recs[0]
            if self.disk_ok(j["pair"], st) and self.mem_ok(j):
                self.launch(j, st)
                st = read_state()
        # CPU summaries
        for j in [c for c in cands if c["kind"] == "cpu"]:
            self.launch(j, st)
        # GPU: highest priority first
        gs = self.gslot(st)
        gpu = sorted([j for j in cands if j["gpu"]], key=lambda j: -j["prio"])
        if conf().get("hold_gpu"):            # sched.conf {"hold_gpu": true}: no GPU job starts (manual GPU work)
            gpu = []
        for j in gpu:
            if j["kind"] == "prep" and gs is not None and gs != j["pair"]:
                continue
            w = self.gpu_weight(j)
            if j["kind"] in ("prep", "runa"):
                pre_gpu = [n for n, r in self.run.items() if r["job"]["pre"] and r["job"]["gpu"] and "term" not in r]
                if self.gpu_used() - sum(self.gpu_weight(self.run[n]["job"]) for n in pre_gpu) + w > 1.0001:
                    break                                   # a non-preemptible GPU job runs
                if self.gpu_used() + w <= 1.0001 and self.mem_ok(j):
                    self.launch(j, st)
                    st = read_state()
                    continue
                if pre_gpu and self.mem_ok(j, excl=pre_gpu):
                    for n in pre_gpu:
                        self.kill(n, f"{j['name']} (Part 3 GPU step) has priority", "P")
                    break
                if not self.wait_logged.get(j["name"]):
                    self.wait_logged[j["name"]] = True
                    slog(f"{j['name']} waits for host memory (MemAvailable {meminfo_gib():.0f} GiB); "
                         "preemptible GPU jobs may fill the GPU meanwhile")
                continue
            if self.gpu_used() + w > 1.0001:
                break
            if not self.mem_ok(j):
                continue
            if j["pre"] and self.p3_soon(st):
                continue
            self.launch(j, st)
            st = read_state()
        if self.run:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = time.time()
        elif time.time() - self.idle_since > 1800 and not self.stall_logged:
            self.stall_logged = True
            prog(f"STALLED: nothing has run for 30 min; waiting: {[j['name'] for j in todo]} "
                 f"(MemAvailable {meminfo_gib():.0f} GiB, df {df_gib():.0f} GiB, baseline {self.baseline:.0f})")
        return True

    def p3_soon(self, st):
        """A Part 3 GPU step is about to become ready: a running record of a pair whose prep can follow it (the
        G slot is free or the pair's own) is projected (q16 wall time x 1.2) to end within SOON s."""
        gs = self.gslot(st)
        for n, r in self.run.items():
            j = r["job"]
            if j["kind"] == "rec" and gs in (None, j["pair"]):
                if -900 < r["start"] + 1.2 * 60 * REC_MIN[j["pair"]] - time.time() < SOON:   # not if 15 min overdue
                    return True
        return False

    def write_status(self):
        st = read_state()
        lines = [f"{now()}  MemAvailable {meminfo_gib():.0f} GiB  df {df_gib():.0f} GiB  baseline {self.baseline:.0f}"
                 f"  in flight {self.inflight(st)}  G slot {self.gslot(st)}"]
        for n, r in self.run.items():
            lines.append(f"  running {n:24s} {(time.time() - r['start']) / 60:6.0f} min  RSS {tree_rss_gib(r['proc'].pid):6.1f} GiB"
                         f"  (projected {self.jmem(r['job'])})")
        dn = [j["name"] for j in self.jobs if self.status(j, st) == "rc0"]
        fl = [j["name"] for j in self.jobs if self.status(j, st) == "failed"]
        td = [j["name"] for j in self.jobs if self.status(j, st) == "todo" and j["name"] not in self.run]
        lines += [f"  done {len(dn)}/{len(self.jobs)}", f"  failed {fl}", f"  waiting {td}"]
        open(STATUS + ".tmp", "w").write("\n".join(lines) + "\n")
        os.replace(STATUS + ".tmp", STATUS)

    def main(self):
        while True:
            if self.stopping:
                for n in list(self.run):
                    if "term" not in self.run[n]:
                        self.kill(n, "scheduler stopping", "I")
                t0 = time.time()
                while self.run and time.time() - t0 < 25:
                    self.reap()
                    time.sleep(1)
                for n in list(self.run):
                    write_state(n, "I")
                slog("stopped")
                return 1
            more = self.step()
            if time.time() - self.status_t > 60:
                self.write_status()
                self.status_t = time.time()
            if not more:
                st = read_state()
                fl = [j["name"] for j in self.jobs if self.status(j, st) == "failed" or
                      (self.status(j, st) == "todo" and self.blocked(j, st))]
                self.write_status()
                prog(f"== DONE {now()}" + (f" (not done: {' '.join(fl)})" if fl else ""))
                return 0
            time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(Sched().main())
