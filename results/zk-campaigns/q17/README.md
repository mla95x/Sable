# q17: long-context accuracy, Qwen3 accuracy re-run, end-to-end repeats with per-step traces

Measurements only, for the zk-Sable paper (user decisions 2026-11-28: no code or protocol changes). Code:
`/home/moonmath/Sable-gpubuild` at its HEAD (zk/ and scripts/ as merged at 69f4162; every job checks that the code
identity, `zk.recur.codeid.code_id()`, equals the one recorded in `CODEID` at the first job, and stops otherwise).
Nothing in any repository is edited; the wrappers here import the repository modules. Environment and per-model
settings as `zkbench/q16/queue.sh`.

## What runs

| part | jobs (`bin/job.sh NAME`) | what | outputs |
|---|---|---|---|
| 1 | `p1_<m>_fo`, `p1_<m>_bf16` (m = q25, q3, a3b) | WikiText-2 test, consecutive non-overlapping windows of 4,096 (72) and 16,384 (18) tokens; F_O through `zk.model.load_model / forward / final_logits` (the functions `zk/llm.py` `decode()` runs; final logits in chunks of 2,048 positions), BF16 through transformers; `fo` also checks the forward against the proofs: argmax of F_O at the last 16 positions of the q16 main-proof statements (1x4K, 1x16K) equals the proved targets | `ppl/<m>/<variant>/wiki_<S>/w*.npz` (per-token NLL, greedy predictions, per window), `proofcheck.txt`; `ppl/summary.{json,txt}` (`p1_summary`) |
| 1x | `p1x_<m>_<variant>` (optional, lowest priority) | PG-19 test (emozilla/pg19-test, offline in /huggingface_cache): the first 16,384 tokens of each of the first 32 books with at least 16,384 tokens (100 books in the split; `Q17_PG19_NWIN` in `job.sh`); WikiText-103 test is the same text as WikiText-2 test and WikiText-2 validation is shorter, so PG-19 is the only longer offline corpus | `ppl/<m>/<variant>/pg19_16384/` |
| 2 | `p2_<m>_<task>_<variant>` (m = q3, a3b; wiki, mmlu, gsm8k; fo, bf16) | `scripts/acc.py` as `zkbench/acc` ran it for Qwen2.5: wiki with ACC_MAXTOK=0 (145 windows of 2,048), MMLU (F_O with ACC_S2=3e7, the setting the Qwen2.5 F_O run finished with; BF16 with the defaults of the Sable runs, ACC_S2=3e7 after an OOM), GSM8K with ACC_GEN=1024 (paper, sec-eval); ACC_DETAIL=1 (also MMLU answer logits and GSM8K texts) | `acc/<m>/acc_*`; `acc/summary.{json,txt}` (`p2_summary`: paired standard errors, Sable paper values side by side) |
| 3 | `rec_<pair>`, `prep_<pair>`, `runa_<pair>`, `timed_<pair>` (12 pairs) | layer-1 record and GPU preparation from the q16 main proofs (`zkbench/q16/chains`), the outer preparation run a, then runs b, c, d of `scripts.outer_cached ... 3 zk` (ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP ZK_OUTPREP ZK_L1STORE, as q16 `pair()`); timed runs alone on the machine after prefetching the cache, the layer-1 preparation and the outer preparation into the page cache; every run traced | `e2e/traces/<pair>_{prep,run_a..d}.{log,ts.log,sample.tsv,gpu.csv}`, `e2e/hashes.tsv`, `e2e/e2e.json`, `e2e/summary.txt`, record logs in `e2e/logs/` |

Traces: `.log` is the program's output unchanged; `.ts.log` the same lines with their arrival time (a `tail -F` follower
with `bin/tsfilter.py`, so the program writes to a file as in q16); `.sample.tsv` the 1 s sampler (`bin/sampler.py`:
process-tree utime/stime/minflt/majflt/read_bytes/RSS, MemAvailable, Cached, Dirty, pgmajfault, compact_stall,
allocstall, direct reclaim, THP faults, free disk); `.gpu.csv` nvidia-smi every 1 s. `bin/e2e_parse.py` turns them into
`e2e/e2e.json`: per pair and run, the step times as tab:e2e (layer-1 build and warm prove, layer-2 build and warm
prove, final-layer builds and warm proofs per client, recursion total) and per printed step line the fault, I/O, CPU,
memory and GPU deltas over its interval.

Checks (Part 3): layer1.proof and layer2.proof sha256 equal over runs a, b, c, d and equal to q16 run 2 (16-hex
prefixes of its "l1digest" lines after "== start 2026-11-27 11:08:01"); every final proof verifies; prep's layer-1
transcript digest and the record's structure fingerprint compared with q16's (logged). A mismatch stops the pair
(rc 2, data kept).

## Scheduling (user rules of 2026-11-28)

`run.sh` (systemd user unit `zk-queue11`, restarted at boot while `ACTIVE` exists) waits for `zkbench/timing` to print
"== done", starts the watchdog and runs `bin/sched.py`:

- the timed runs (b, c, d of each pair) run alone: when one is ready, no new non-preemptible job starts; accuracy jobs
  (preemptible: per-window files and acc.py's MMLU checkpoint make them resumable) fill the GPU until only they remain,
  then they are stopped and the timed runs start;
- everything else may overlap: records (CPU, single-threaded) run in parallel under memory and disk admission; one GPU
  job at a time (Part 3 prep and run a first, then Part 1, Part 2 wiki/MMLU, PG-19); Part 3 GPU steps preempt accuracy
  jobs; GSM8K (acc.py has no checkpoint for it, so it is never preempted) has the lowest priority of the required jobs
  and never starts while a timed run waits: it fills the GPU when nothing else fits (e.g. beside a 16K record);
- host memory: a job starts if MemAvailable minus the not-yet-reached projected peaks of the running jobs (q16 run 2
  maxima x 1.1, 16K records x 1.05; accuracy jobs F_O 45, BF16 8 GiB, reserved only during their first 15 min, the
  weight load) minus its own projected peak stays >= 20 GiB (or nothing else runs); below 16 GiB the newest
  preemptible job is stopped (at most one per minute); each job keeps q16's 12 GiB guard;
- disk: caches of the pairs in flight plus the largest prep/outprep/run set stay 60 GiB below the free space; one pair
  at a time between its prep and the end of its timed runs; each pair's cache, prep and outprep are deleted after its
  hashes are logged, and each run's files above 64 MiB (layer1.pkl) right after its hashes. Qwen3-32B 16K needs about
  295 GiB at its peak: if it does not fit, the stale q16 files (q16/cache/*.pkl without their .bufs, q16/out/*/layer1.pkl,
  about 79 GiB) are deleted first (`STALE_FREED`, logged in `progress`).

Runtime knobs: `sched.conf` (JSON, read every 10 s): `hold_gpu` (start no GPU job), `extra_reserve` (GiB),
`gpu_weight` ({job glob: share of the GPU}, default 1), `mem` ({job glob: projected GiB}). Editing `bin/sched.py` needs
`systemctl --user restart zk-queue11` (running jobs are stopped and rerun); replace `bin/job.sh` only atomically
(write a copy, then `mv`), since running jobs' bash reads it incrementally.

## Monitoring

- `progress`: one line per job start/exit and per finished unit (results, hashes, check outcomes); "== DONE" at the end.
- `status`: refreshed every minute (running jobs with RSS, memory, disk, waiting jobs).
- `logs/sched.log` (scheduler decisions), `logs/job_<name>.out`, `logs/p1_*`, `logs/p2_*`, `e2e/logs`, `e2e/traces`.
- `systemctl --user status zk-queue11`; watchdog events: `zkbench/watchdog/events.log`.

## Resuming

`systemctl --user start zk-queue11` (or a reboot) resumes from `state`: finished jobs are skipped; Part 1 resumes at the
first missing window file; MMLU from acc.py's checkpoint; wiki and GSM8K acc.py runs restart; a record restarts; a
timed job skips runs already marked in `e2e/state`. To stop for good: `rm ACTIVE; systemctl --user stop zk-queue11`.

## Validation (2026-11-28, before launch; logs in val/)

- Part 1 wrapper against zkbench/acc (Qwen2.5-32B, acc_attribution = acc.py's evalfo engine and BF16): per-window NLL
  of the first two 2,048-token windows, F_O 2567.6805 / 1426.0976 vs 2567.6807 / 1426.0977, BF16 2400.9755 / 1019.4788
  vs 2400.9756 / 1019.4788 (relative differences 1.5e-8 to 5.2e-8: float32 summation order). `zk.model.forward` +
  `final_logits` is the function acc.py's engine computes.
- Proof check: argmax of F_O at the last 16 positions of the q16 Qwen2.5 1x4K main-proof statement = the proved targets
  (16/16). The campaign repeats it at 1x4K and 1x16K for every model.
- Speed and memory (Qwen2.5-32B, measured): F_O 6.5 s per 2K window, 12.4 s per 4K window, 73.7 s per 16K window
  (peak GPU 44 / 44 / 64 GiB, host RSS 35 GiB at load); BF16 0.8 s per 4K window, 3.7 s per 16K window (peak GPU 68 GiB,
  host RSS 4.8 GiB; loading 64 GB of safetensors from disk took 437 s).
- acc.py on Qwen3 (short samples): MMLU F_O at ACC_S2=3e7, 480 items in 321 s (Qwen3-32B) and 305 s (Qwen3-30B-A3B);
  GSM8K at ACC_GEN=1024: F_O 16 problems in 90 s (8,000 generated tokens), BF16 32 problems in 295 s (32,768 tokens, peak
  GPU 86 GB). Same answers alone and concurrent (F_O is deterministic).
- Two F_O acc.py processes at once (Qwen3-32B + Qwen3-30B-A3B, MMLU): 448 items in 266 s against about 408 run one
  after the other, with the A3B process starved (80 items) and GPU memory at 92.8 of 96 GB (OOM risk on the long
  prompts). Not used: one GPU job at a time.
- Records of the three 1x4K pairs (current code): structure fingerprints equal to q16's.
- Scheduler: dry runs with stand-in jobs (ordering, exclusivity, preemption, memory and disk admission).
- Live campaign, first pair (q25 1x4K, 12:36-13:16): record fingerprint, prep l1digest (d4bdf4427f626f74) and
  layer1/layer2 proofs of runs a-d (c233331bf0a5785e / 0128d16c55be320c) equal to q16 run 2; every final proof
  verified; recursion 33.6 / 34.5 / 34.5 s in runs b / c / d (tab:e2e: 34); the timed runs started 10 s after the
  last record ended, with the Part 1 job preempted (its 62 finished windows kept). layer3.zk*.proof differs between
  runs by design (zero-knowledge final layer, fresh randomness; q16's runs a and b differ too).
- Proof check of the F_O forward at 1x16K (Qwen2.5): 16/16 proved targets.

## ETA (projection from q16 run 2 step times and the validation measurements; not a measurement)

GPU work, one job at a time: Part 3 prep + run a + three timed runs + prefetch about 8.4 h (q16 run 2: preps 211 min,
runs a 103 min, runs b 53 min per set); Part 1 about 2.5 h (F_O about 40 min per model, BF16 about 10 min); Part 2 about
19 h (per Qwen3 model: wiki F_O 16 min, wiki BF16 8 min, MMLU F_O about 2.5-3 h, MMLU BF16 about 45 min, GSM8K F_O about
2 h, GSM8K BF16 about 3.4 h); PG-19 (optional) about 2.1 h. Records (about 6 h of CPU in parallel batches) overlap.
Total about 30 h of GPU work from 12:36 on 2026-11-28, plus gaps where host memory admits nothing beside a 16K record
(BF16 jobs, 8 GiB host, can fill them): required parts done about 2026-11-29 19:00-22:00, PG-19 about 2 h later.
Expected order of completion: Part 1 first (fills the GPU while Part 3 waits for records and timed slots, about
2026-11-28 18:00), Part 3 (about 2026-11-29 04:00-07:00: the two 16K records of about 2 h each run alone), Part 2
(GSM8K last, about 2026-11-29 evening).

## Disk plan

Free at start 315 GiB (baseline). Pairs in flight hold their record cache (q16 run 2 sizes: 19-106 GiB); one pair at a
time also holds its preparation and outer preparation (23-151 GiB) and one run's output (2-8 GiB, its files above 64 MiB
deleted after hashing). Admission keeps (caches + largest preparation set) 60 GiB below the baseline and df >= 60 GiB.
Qwen3-32B 16K needs about 295 GiB at its peak (q16 run 2: 334 -> 57 GiB free): before it, the stale q16 files (about
79 GiB) are deleted, leaving about 100 GiB free at the projected peak. Kept per run: logs, traces (about 1 MB),
hashes, the proofs below 64 MiB.
