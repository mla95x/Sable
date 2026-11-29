# Lock-step single transcript vs the forked main transcript: rounds, exchanges, prove-phase estimate

2026-11-28. This answers addendum 4 item 1 of `origin/zk-gpubuild:docs/audits/report-2026-11-24-glm.md`, which asked to measure or count the rounds and exchanges behind the "up to ~1.2x" lock-step estimate. Work was read-only and CPU-only. The code is glm53-zk at a23ba59, whose `zk/` and `scripts/` are identical to 2f61cc3. Everything here is in `<home>/<user>/glm_runs/lockstep/`.

Each number carries one of three labels:
- **[counted]**: exact, from a replay of the saved proof.
- **[measured]**: from logs or traces of real runs.
- **[model]**: computed from the counted and measured inputs under the assumptions stated with it.

## Result in brief

| shape | forked prove phase [measured] | sync points S [counted] | lower bound, c = 50 / 100 / 200 us [model] | as-ready schedule, c = 50 / 100 / 200 us [model, 1x4K profile] | naive lock-step [model, 1x4K profile] |
|---|---|---|---|---|---|
| 1 x 4K | 66.5 s | 167,709 | 1.20 / 1.33 / 1.58x | 1.16 / 1.34 / 1.73x | 3.0 / 3.1 / 3.3x |
| 4 x 4K | 213.1 s | 327,261 | 1.13 / 1.20 / 1.36x | not profiled | not profiled |
| 16K | 209.7 s | 327,261 | 1.13 / 1.21 / 1.36x | not profiled | not profiled |

The forked prove phase is timed from the grind mark to the open_top mark, in the `mainserve` run that made the proof.

Main findings:
- **The ~1.2x figure is a best case.** It holds only for an exchange of at most about 100 us per round and for a schedule in which no rank ever waits on another rank's heavy round.
- **A plain lock-step schedule costs about 3x.** Under a plain schedule (step k takes every rank's k-th round), the slowest-rank wait dominates. Work per round is very uneven: on the measured 1x4K profile the median round is 25 us, the 99.9th percentile is 36 ms, and the 1,000 heaviest rounds hold 35% of all work. Heavy rounds of different ranks fall on different steps, so their costs add up instead of overlapping.
- **A timing-driven schedule reaches about the lower bound.** In this schedule each step takes only the ranks that are ready, and it reaches 1.16x at 50 us and 1.34x at 100 us. The catch is that the message order then depends on timing. The proof bytes become nondeterministic, and layer 1's recorded message order (`p2rec` order and flatten), which the recursion circuit fixes per shape, would no longer be fixed. A schedule fixed offline from a profile would restore determinism. It would then need ranks to stall whenever a run is slower than the profile, and that cost was not modelled.
- **Exchange count: forked 2 versus lock-step 168K (1x4K) or 327K (4x4K, 16K).** The forked prove pass has one collection of fork results per rank plus one open_top exchange. A lock-step prover needs S exchanges: 167,709 at 1x4K and 327,261 at 4x4K and 16K [counted]. At 100 us each, that adds 16.8 s and 32.7 s.

## Method

### 1. Rounds and messages per fork [counted]

`trace_rounds.py` replays the GLM verifier on the host for each saved proof. It uses the same code path as the layer-1 recorder: `scripts.glm_layer1.inputs` and `verifier`, then `GD.verify` with `ext.CPU[0] = True`. Every Transcript call is logged per transcript (main and each fork): messages, recorded messages, other absorbs, challenge draws, bit draws and grind checks.

Two changes let the replay run without a GPU. Neither changes the transcript:
- The verifier's few `.cuda()` moves and stream calls are mapped to the host.
- The compiled sumcheck and GKR verifiers (`vcore`) are switched off. They read messages and draw challenges inside C, out of reach of the logging hooks. A first replay with `vcore` on missed about 94% of the messages.

**All three replays returned `verified=True`.** Each covered 94 transcripts: main plus 93 forks. Replay times were 314 s, 702 s and 709 s, logged in `trace_<shape>.log`. The replay was run on these proofs:
- `zk/rerec/1x4k/main/off4096/proof`
- `zk/rerec/4x4k/main/off4096/proof`
- `zk/rerec/16k/main/off0/proof`

As a cross-check, the counted messages, 4,885,037 in forks plus 401 sent and 2,128 recorded in main, sum to the 1x4K proof's 4,887,566 messages. That equals the opcounts figure.

A **round** is the set of prover messages absorbed between two challenge draws. A draw with no message since the previous draw adds no exchange. Messages after a fork's last draw count as one final round, because in a single transcript they must be absorbed before the next draw.

### 2. Forks and their ranks [counted]

The ranks' layer sets are the same in all three shapes (`[dist] layers per rank`). Each rank's prove order follows `glmdist.Rank._prove`, then fork tab on card 0, then open_top:

| rank | forks in prove order |
|---|---|
| 0 | L31, L30, M30, L29, M29, L28, M28, L0, emb, tab, then open_top M31, M0 |
| 1 | L12, L11, M11, L10, M10, L9, M9, L5, L4, M4, then M12, M5 |
| 2 | fin, L44, M44, L43, M43, L42, M42, L27, L26, M26, then M27 |
| 3 | L19, L18, M18, L17, M17, L16, M16, L15, M15, then M19 |
| 4 | L41, L40, M40, L39, M39, L38, M38, L14, L13, M13, then M41, M14 |
| 5 | L37, L36, M36, L35, M35, L34, M34, L33, M33, L32, M32, then M37 |
| 6 | L8, L7, M7, L6, M6, L3, L2, M2, L1, M1, then M8, M3 |
| 7 | L25, L24, M24, L23, M23, L22, M22, L21, M21, L20, M20, then M25 |

There are 93 forks: fin, L0-L44, M0-M44, emb and tab.

### 3. Per-fork counts [counted]

Columns are messages / draws / rounds / absorbed bytes. Forks of the same kind have identical counts.

| fork kind | 1 x 4K | 4 x 4K and 16K |
|---|---|---|
| L, KDA+MoE | 123,170 / 37,427 / **30,079** / 2.91 MB | 219,561 / 67,036 / **55,183** / 5.57 MB |
| L, MLA+MoE | 65,308 / 20,750 / 16,594 / 1.96 MB | 163,747 / 60,949 / 51,058 / 5.25 MB |
| L, KDA+MLP (layers 0-2) | 112,546-112,582 / 33,139-33,162 / 27,010 / 2.42 MB | 192,777-192,897 / 56,251 / 47,078 / 4.42 MB |
| M (one top mix group) | 96-120 / 144-188 / 96-120 / 6-7 KB | 48 / 57-71 / 48 / 6 KB |
| fin | 1,297 / 589 / 466 / 150 KB | 1,563 / 689 / 562 / 157 KB (4x4K); 1,297 / 581 / 466 (16K) |
| emb | 535 / 427 / 358 / 373 KB | 630 / 521 / 419 / 955 KB |
| tab | 3,461 / 3,558 / 3,380 / 141 KB | 12,821 / 13,308 / 12,740 / 534 KB |
| all forks | 4.885 M / 1.501 M / 1.206 M / 120 MB | 9.203 M / 2.935 M / 2.429 M / 246 MB |

- **Longest fork:** L44 (KDA+MoE), with 30,079 rounds at 1x4K and 55,183 at 4x4K and 16K.
- **Main transcript:** 43 rounds and 47 draws, including 2 grinds and 1 query draw. These happen outside the prove pass.

### 4. Lock-step schedule [counted]

| | 1 x 4K | 4 x 4K | 16K |
|---|---|---|---|
| rounds per rank (ranks 0-7) | 138,179 / 167,709 / 124,467 / 124,025 / 167,709 / 167,709 / 148,086 / 167,709 | 277,084 / 327,261 / 268,467 / 267,905 / 327,261 / 327,261 / 306,926 / 327,261 | as 4 x 4K (rank 2: 268,371) |
| sync points S (max over ranks) | 167,709 | 327,261 | 327,261 |
| bytes per sync point, all ranks: mean / median / p99 / max | 715 / 272 / 6,208 / 258,976 B | 751 / 288 / 7,078 / 348,704 B | 751 / 288 / 7,040 / 348,704 B |
| total fork bytes exchanged | 120 MB | 246 MB | 246 MB |

Messages are small. A typical round is one (2,4) or (3,4) sumcheck message per rank, i.e. 32 to 48 bytes. Per-round cost is therefore latency, not bandwidth.

### 5. Prove-phase model

**Inputs [measured].**
- Per-layer prove times come from the `ZK_LAYERT=1` lines (`[layer] prove rank r layer l ... t s`). They cover the L and M forks plus set_wit, and come from the first request in `zk/rerec/<shape>/main.log`, which is the run that wrote these proofs.
- The fin and emb share is the rank time minus its layers.
- Tab time is the tab-fork mark minus the grind mark minus rank 0's time: 8.1 s, 32.4 s and 32.2 s.
- Open_top is 1.2 s, 3.2 s and 3.9 s.
- Host Poseidon2 transcript cost, measured on this host: absorbing n elements takes about 3.3 + 0.138·n us (4.5 us for 8 elements, 145 us for 1,024), and one D=4 draw takes 2.6 us. At the counted round sizes this totals 5.1 s at 1x4K and 10.4 s at 4x4K and 16K, if done serially on one host.

**Exchange latency c per round [assumption].** This is the all-gather of the round's messages plus the challenge back.
- 50 us: an in-stream NCCL all-gather with each rank keeping a replicated device transcript, so no challenge broadcast is needed.
- 100 us: the middle value.
- 200 us: a host-coordinated exchange, with D2H, inter-process transfer and H2D.

The GPUs are on PCIe, with no NVLink.

**Lower bound [model].** This assumes the slowest rank never waits for another rank's work:

T = T_forked + absorb + S·c.

**Per-round work profile [measured, other code].** The only per-round timeline available is the Nsight trace `speed/s13/trace.nsys-rep`:
- It covers a 1x4K main proof on 8 ranks at code 82e1e45 (2026-11-24, before the port). Under nsys the forked prove phase took 80.6 s.
- I exported it to `nsys/s13.sqlite`.
- Per rank, the draw kernels in the prove window give each round's time, from the previous draw's end to its own. `sc_round` is a fused sumcheck send and draw; `tr_chal` counts as a new round only if a send kernel ran since the previous draw.
- Its round counts agree with the counted ones: 167,780 for the busiest rank against 167,709 counted.
- `nsys_rounds.py` then simulates three schedules on these timelines, as ratios to the traced forked phase:
  - naive: the sum over steps of the maximum over ranks of the k-th round's work, plus S·(c + absorb), giving 2.91x with c = 0;
  - as-ready: an event simulation in which a step closes when all active ranks are ready, or tau after the first ready rank, and only ready ranks take part;
  - lower bound: 1.03x + S·c.

| schedule on the 1x4K profile [model] | c = 0 | 50 us | 100 us | 200 us |
|---|---|---|---|---|
| naive fixed-step lock-step | 2.91x | 3.01x | 3.12x | 3.32x |
| as-ready, tau = 0 (order set by timing) | 1.00x | 1.16x | 1.34x | 1.73x |
| as-ready, tau = 200 us | 1.34x | 1.44x | 1.53x | 1.74x |
| as-ready, tau = 1 ms | 2.45x | 2.55x | 2.63x | 2.80x |
| lower bound (no waits) | 1.03x | 1.13x | 1.24x | 1.45x |

Two simple models of work per round bracket the measured profile on the current 1x4K counts. With a flat split inside each unit, the naive work is 90.7 s against 62.8 s forked, or 1.44x. With all of each sumcheck's work in its early rounds, it is 224 s, or 3.6x. The measured profile, at 2.9x, sits closer to the second model. For 4x4K and 16K the same two models give 1.34x and 3.6x at 4x4K, and 1.40x and 3.7x at 16K. Without a profile at those shapes, the table at the top gives only their lower bound.

## Assumptions and limits

- **Per-round work at 1x4K comes from pre-port code (82e1e45) under nsys.** Only ratios are used. The round counts match the current code within 0.05%. Per-round times at 4x4K and 16K were not measured.
- **The as-ready schedule is an optimistic stand-in for a fixed schedule.** At tau = 0 the message order depends on timing, so the proof is not deterministic and the layer-1 order is not fixed. A schedule fixed offline from a profile keeps determinism but stalls when timings drift. Rank prove times vary by about 5% between requests in `bench2`.
- **Lock-step also gives up the fork overlaps.** These are tab running on card 0 after rank 0, and open_top's deferred groups. The lane model keeps them in their forked order.
- **Absorb is costed serially on one host.** With replicated device transcripts it runs inside each GPU stream instead.
- **c is assumed, not measured.** No GPU was used for this work. One measurement would settle it: an 8-card all-gather of 32 to 48 B messages plus a transcript kernel, timed in a loop.

## Implications for the paper's lem:forks paragraph

The 1.2x figure can stand only as "at least about 1.13 to 1.2x (lower bound at 50 to 100 us per exchange; 168K to 327K exchanges counted)". It should note that a simple lock-step implementation measured on the 1x4K round profile costs about 3x, because the slowest rank waits on every heavy round. Reaching the bound needs either a timing-dependent message order, which breaks the fixed layer-1 message order, or a profiled static schedule.

The forked design needs 2 exchanges per proof in the prove pass and keeps the transcript on each device.

## Files

All in `<home>/<user>/glm_runs/lockstep/`:
- `trace_rounds.py`, `run_traces.sh`, `trace_<shape>.log`, `ev_<shape>.pkl`: the replays and their event lists.
- `analyze.py`, `model_<shape>.json`: the counts, lanes and models.
- `nsys_rounds.py`, `nsys_rounds.out`, `nsys_model.json`, `nsys/s13.sqlite` (2.4 GB, can be deleted): the profile-based schedules.
- `old_vcore/`: the first, incomplete replay logs with vcore on, kept for the record.

## Addendum (addendum 6 follow-ups)

### A. Exchange-latency microbenchmark (script ready, not yet run on the cards)

`xbench.py` is the benchmark and `xbench.sh` its launcher. It runs 8 processes, one card each; every process sees only its own card, as the prover's ranks do. Each round, every rank produces one 48-byte message, a (3,4) sumcheck message that depends on the previous challenge, so the rounds form a dependent chain as in a sumcheck. The script times four variants:

| variant | what one round does |
|---|---|
| `ag` | NCCL `all_gather_into_tensor` alone |
| `ag_tr` | the all-gather, then the gathered (8,3,4) block absorbed as one message and one D=4 challenge drawn, on every card, with the repo's device Poseidon2 transcript kernels (`zk.devtr.DevTr`, via `Transcript.begin_device`). This replicates the transcript per card, so no challenge broadcast is needed. |
| `tr` | the device transcript step alone, with no exchange |
| `host` | host-coordinated, over multiprocessing pipes, which is the prover's own transport (`glmdist.Pool`): D2H, send to rank 0, host transcript absorb and draw on rank 0, send back, H2D |

- **Timing.** The card variants are timed by CUDA events at consecutive round ends; the chain runs in the stream. The host variant uses wall time per round on each rank. Defaults are 20,000 rounds after 2,000 warm-up rounds. The output gives mean, median, p99, p99.9 and max in us, for rank 0 and the worst rank.
- **Checks.** The script checks that all ranks drew identical challenges. For `ag_tr` on the cards it also checks that the device transcript's challenges for the first 64 rounds equal a host replay.
- **Transport.** The prover has no torch.distributed or NCCL path today; `ag` and `ag_tr` are what a lock-step prover would add.

**Command, to run when the cards are free (about 2 to 5 minutes):**

    <home>/<user>/glm_runs/lockstep/xbench.sh

It writes `xbench_gpu.json` and `xbench_gpu.log`. Set `CARDS=...` to choose the cards and `ROUNDS=...` to change the round count.

**CPU test [measured, correctness only].** `./xbench.sh cpu` uses gloo, 8 processes and 500 rounds. Every variant passed the identical-challenge check. The latencies are not meaningful on CPU: on a loaded host, gloo took a median of 6.9 ms per round and pipes 1.5 ms.

### B. Stall cost of a profiled static schedule [model]

The script is `static.py`; results are in `static.json` and `static.out`, and the noise fit is in `unit_noise.py` / `unit_noise.json`.

**Run-to-run variation [measured].** The source is the per-layer ZK_LAYERT prove times of 11 1x4K requests with the same settings:
- `bench2/1x4k` ×4
- `zk/rerec/1x4k` ×2
- `bench2/once/abl_main/ctl` ×5

Fitting log t = layer effect + request effect + residual gives:
- **per-unit residual: σ = 4.9%** (p95 |dev| 8.8%, max 20%);
- **per-request common factor: σ = 3.0%**.

Including the nolimbs and nosparse ablation requests (17 in total) gives 5.0% and 3.3%.

**Model.**
- **Schedule.** The as-ready schedule (section 5) is built once on the measured 1x4K nsys per-round profile, for each c, and its step order and membership are then frozen. Replaying it on the profile reproduces the simulation exactly for tau = 0.
- **Noise.** It is evaluated on the profile with lognormal noise, 8 samples per setting, in three structures:
  - **unit:** one factor per work unit;
  - **round:** independent per-round factors, scaled so that each unit's total still has σ = 4.9%. This is pessimistic, because it implies large jitter on small rounds (capped at σ = 2).
  - **both:** half of the variance in each.

  All three include the request factor. Unit boundaries come from the counted rounds per fork of the current code.
- **Replay rule.** A late rank delays its own step and, because the transcript is serial, every later step.
- **Reference.** The factor is taken against the forked prove phase on the same noisy work: the maximum over ranks of prove-pass work, plus open_top. Without noise this reference is 77.5 s on the profile; the traced window was 80.6 s. The noiseless factors below are therefore slightly above the as-ready ones in section 5.

**Results [model]: frozen schedule built at tau = 0, factor against forked (mean, with the min-max over 8 samples)**

| c | without noise | unit noise | both | round noise | steps |
|---|---|---|---|---|---|
| 50 us | 1.20x | 1.24x (1.21-1.25) | 1.59x (1.56-1.64) | 1.79x (1.76-1.84) | 901,752 |
| 100 us | 1.40x | 1.43x (1.40-1.45) | 1.79x (1.75-1.85) | 1.98x (1.95-2.04) | 747,425 |
| 200 us | 1.80x | 1.82x (1.78-1.85) | 2.18x (2.15-2.26) | 2.37x (2.33-2.43) | 589,026 |

A schedule built with tau = 200 us has fewer steps (357K to 425K) but is worse in every case. Under unit noise it gives 1.48x, 1.57x and 1.79x at c = 50, 100 and 200 us.

**Reading.**
- **Unit noise costs little.** Measured unit-level noise alone adds only about 2 to 4% on top of the frozen schedule's noiseless cost. The noiseless cost itself is 1.20x, 1.40x and 1.80x at c = 50, 100 and 200 us, driven by the 0.6 to 0.9 million serial steps.
- **Per-round jitter could cost much more.** If jitter within a unit is independent per round, the stalls rise to 1.6 to 2.4x.
- **Range.** A profiled static lock-step at 1x4K is therefore about **1.2 to 1.8x at c = 50 us, 1.4 to 2.0x at 100 us, and 1.8 to 2.4x at 200 us**. The forked prove pass needs none of these exchanges.

**Limits.**
- The profile is pre-port code under nsys, so only ratios are used. Per-round jitter was not measured; the "round" column is a bracket.
- A schedule built with deliberate slack, or one regenerated per request, was not modelled.
- The xbench result (A) will replace the assumed c.
