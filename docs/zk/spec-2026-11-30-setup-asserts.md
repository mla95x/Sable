# Setup- and verifier-time checks: LogUp tuple bound and GPCS properties GP1-GP4 (2026-11-29; code id 20c722213957a306)

## Problem

Two inputs of the soundness argument in paper-zk were read from the code rather than enforced by it.

1. **LogUp tuple bound.** The budget (sec-security.tex, tab:budget) charges each layer's single LogUp identity
   `2D/|Fq|` after a proof of work. For layers 1 and 2 the bound is `D <= 2^33.48`: with 14 bits the row is
   `2D/|Fq| * (127*2^10+1)/p <= 2^-103.4`. For the final layer it is `D < 2^26`: with 14 bits the row is 110.9 bits.
   The caption said "the setup does not check this count". The Qwen setup did not count D at all. GLM's setup
   (origin/glm53-zk `layer.check_logup`) counts D and refuses a circuit above its bound.
2. **GP1-GP4.** app-proofs.tex ("Mixed lengths") states four properties of `zk/gpcs.py`, "read from it and not checked
   at runtime". Commitment soundness (lem:pcs-ud) relies on them for mixed-length openings:
   - GP1: per-class coefficients alpha are drawn after commitment and values; per-unit weights kappa are drawn after
     every unit is opened, all before the first fold.
   - GP2: the class words and the claim V are fixed when BaseFold starts; every class enters at `L_c <= L_f` (`c >= 5`).
   - GP3: at an oracle level the verifier compares before adding; at `L_f` it adds, then compares with `Enc(M_f)`.
   - GP4: oracles sit at the even levels below `L_f`, `M_f` comes after the last, and `L_f >= 2` in every layer.

## Change

No message, transcript, challenge or proof byte changes. Every check reads only Python integers, sets and dict keys
(shapes, lookup counts, unit names, classes). It raises a `ValueError` subclass before the transcript is touched and
reads no lazy or device value. Keys are the same functions of the circuit; the code id changes because `zk/` changed.

### Check 1: LogUp tuple bound (`LogUpBoundError`)

| Where | What |
|---|---|
| `zk/recur/layer.py:40-60` constants | `LOG2_FQ = 4 log2 p` (exact); `LOGUP_TARGET = 103.4`; `LOGUP_D_MAX = floor(2^33.48) = 11,980,756,866`. An import-time check confirms that the row at `D_MAX` with 14 bits gives 103.47 bits, at least the target. |
| `layer.logup_terms` | D is the sum over domains of `len(lookups) * K * 2^n`, the port of GLM's count. It includes table sides, dynamic lookups, padding rows and every `big.split` piece. Each slot is one term, so D bounds the identity's distinct tuples. |
| `layer.check_logup` / `check_logup_bound` | Refuses `D > LOGUP_D_MAX`, or fewer bits than `LOGUP_TARGET` at this process's `LOGUP_GRIND` (bits = `log2|Fq| - 1 - log2 D + pow_bits(g)`, where `pow_bits(g) = -log2(ceil(p/2^g)/p)`). Logs one `[logup]` line with D. |
| `layer.setup` | Runs `check_logup` first, before the writer check, on every setup. |
| `layer.verify` | Runs `check_logup(vdoms)` before reading any message. This is Python outside the recorded trace. |
| `scripts/outer_cached._setup` | Runs `layer.check_shape` before it reuses a kept layer key (`setup()` is not called on that path). |
| `zk/recur/zkl.py` (`LOGUP_D_BOUND = 2^26`, `LOGUP_TARGET = 110.9`, `logup_slots`, `check_shape`) | D is the sum of `len(lookups) * 2^n` over the domains in zero-knowledge form. These are the extended sizes, so padding is counted. This is at most two per fraction base entry, the paper's `2*30*2^20` count. Refuses `D >= 2^26`, or fewer than 110.9 bits. Runs in `zkl.setup` on every setup, including with a kept `checked` record, and in `zkl.verify` before any message. |

**No-wrap and bound reasoning.**
- D is an exact Python integer, so there is no field arithmetic.
- `log2` is applied to `max(D, 1)`.
- `pow_bits` uses the exact count of elements whose g low bits are zero: `ceil(p/2^g) = 127*2^(24-g) + 1`.
- Margins: at `D = 2^33.48` the row is 103.475 bits. At `2^26 - 1` with 14 bits it is 110.95 bits.
- The budget itself would allow up to `D = 2^33.555` at 103.4 bits. The constant is the paper's tighter 2^33.48.

### Check 2: GP1-GP4 (`gpcs.GPCSError`)

| Property | Check | Where |
|---|---|---|
| GP4 (`L_f >= 2`), GP2 (`c >= FLOG`, so `L_c <= L_f`) | `gpcs.check_layout(classes)` | `layer.setup` after the writer check, over every unit of the proof (witness and fixed); `GPCS.finish`, prover and verifier, before any message; `zkl.check_shape` for zkpcs (main opening and Libra opening, start level 1) |
| GP1 | an opening needs its set's caps sent (`self.sent`), happens once per unit, and happens before `finish`; a second commit of a sent set is refused; a segment is closed only once and only after its units are opened; `finish` needs every unit opened and every segment closed (previously `assert`, which `python -O` drops); one weight per opened class | `GPCS.commit`, `commit_caps`, `open`, `segment`, `finish` |
| GP2 (fixed when BaseFold starts) | `self.final`, set at the start of `finish`: a later commit, opening, segment or second `finish` is refused | `GPCS._not_final` |
| GP2-GP4 plan | `check_fold_plan`: `FL = NV - FLOG >= 2`; oracles at exactly the even levels below FL (none at FL); each class entered exactly once at `NV - c` in `[start, FL]`; then `len(chal) == FL` and one oracle per level | `GPCS._basefold`, `gpcs._fold_checks`, `zkpcs.PCS._basefold`. These are defensive: the plan is computed by the same formulas just above, so they catch future edits, not inputs. |
| GP3 | Code order in `_fold_checks` (compare before inject). The runtime part is its precondition: no oracle at `L_f`, and every class entered by `L_f`. | `_fold_checks` |

### Test change in `tests/test_k8_qwen.py`

The synthetic writer forgeries in that test have 2^5 rows. They are still refused by the writer check, which now runs
before the layout check. An honest synthetic circuit refused only by the GP4 layout counts as passing the writer
check (`_setup`).

## Tests (CPU; `tests/test_setup_asserts.py`; logs in the commit message)

- **logup_layer:** each of these is refused by `layer.setup`:
  - one domain, `6 * 2^31` slots (`2^33.585`);
  - one domain of 8 blocks of `2^28` rows;
  - two domains of `3 * 2^31` slots.

  `5 * 2^31` slots pass, and `LOGUP_LAST` is checked. The exact boundary is tested: `D_MAX` passes and `D_MAX + 1`
  is refused. 13-bit grinding is refused with 102.6 bits.
- **logup_final:** `zkl.setup` refuses `64 * 2^20 = 2^26` slots and accepts `63 * 2^20` (110.98 bits). The writer check
  and the fixed commitment are stubbed because they need data and a GPU.
- **logup_kept:** `outer_cached._setup` with a kept key refuses `2^33.585` slots.
- **logup_verifiers:** `layer.verify` and `zkl.verify` refuse before reading any message.
- **gp_layout, gp_setup:** `layer.setup` refuses a 2^6-row layer (`L_f = 1`) and, with `CMIN = 3`, classes {3, 10}.
- **gp_plan:** seven corrupted fold plans are refused, plus two zkpcs plans.
- **gp_verifier:** each of these is refused with no message read:
  - open before commit;
  - second open;
  - finish with an unopened unit;
  - finish with NV = 6;
  - commit or open after finish started;
  - second commit;
  - open of a merged set's member before the last member's commit;
  - a segment closed twice.

**Control** (this file in a temporary worktree of 2ac8796): all 8 tests fail.
- `gp_setup`, `logup_layer`, `logup_final` and `logup_kept` fail because the old code accepts the forgery: it returns a
  key, or reuses the kept key.
- `logup_verifiers` fails because the old verifiers start reading messages ("a message is missing").
- `gp_verifier` fails because the old open proceeds into the opening (it reaches the GPU and fails there).
- `gp_layout` and `gp_plan` fail because the functions are missing.

**Existing tests on the new code:** all pass.
- `tests/test_zkl_kept.py` cpu and spec.
- `tests/test_k8_qwen.py` p2, r3 and kept. The p2 output equals the 2ac8796 output apart from the `[logup]` lines.
- `runtests.py` over `tests.test_fanout`, `tests.test_k8_wfast`, `tests.test_codeid` and `tests.test_setup_asserts`
  (13 PASS).
- `test_k8_qwen.py b3` fails the same way on 2ac8796 (`_T.ev`); it is not part of this change.

**Real layer 2:** a3b 1x4K, from the zklkeep prep, `outer.vdomains`: `D = 127,052,108 = 2^26.92` (110.0 bits), layout
`(NV, L_f) = (23, 18)`.

## Why proofs are unchanged

- The checks add only refusals. They do not reorder any transcript call. Every check reads structure only and runs
  before `tr.absorb`, `tr.send` or `tr.challenge` at its call site.
- The finish check moved `fe(DO)`/`gops(DO)` after the checks. Those are pure constructors.
- `check_layout` returns the same NV as `self.NV`, and finish compares the two.
- The recorded verifier (layer 2 tracing `layer.verify`) sees no new field operation: `check_logup` is integer Python.
- A GPU byte check of the main proof, layer 1/2 and zkl proofs (hash equality against 2ac8796) follows separately.

## Risks

1. **The layer-1 D margin is 0.25%.** The paper's 1.195e10 for Qwen3-32B 16K layer 1 is against `D_MAX = 1.198e10`.
   This branch has no log of how 1.195e10 was counted. If that count differs from `logup_terms` (for example, it
   excluded padding), the 16K layer-1 setup will refuse. The real configuration run logs D at setup, before proving.
   The fallback is to raise `LOGUP_D_MAX` to `2^33.55` (row 103.40) together with a paper edit.
2. **GLM merge.** GLM uses 16-bit grinding and `D <= 2^35.5`. The constant here is Qwen's; merging needs a per-pipeline
   bound.
3. **Kept artifacts.** The code id changes, so kept keys, preps and zkl records made by 2ac8796 are refused and must be
   remade. The re-recordings should be batched.
4. **Paper is stale.** Two sentences are now false: sec-security.tex caption "(the setup does not check this count)"
   and app-proofs.tex "not checked at runtime".

## Review round 1 (fresh context, 2026-11-29): defect -> fix

| # | Defect | Severity | Fix |
|---|---|---|---|
| 1 | Layer-1 margin 0.25%; the paper's count method is unverified | material (unverified) | Risk 1 above; the real run logs D at setup; layer 2 measured |
| 2 | Verifiers did not check D or the layout | minor | `layer.verify` and `zkl.verify` call the checks; the GPCS verifier's finish checks the layout |
| 3 | Paper sentences stale | minor | Listed in Risk 4 for the paper session |
| 4 | Plan checks in `_basefold` cannot fire on current code | minor | Documented as defensive; enforcement is `check_layout` in setup and finish |
| 5 | Second commit of a sent set not refused | minor | Refused in `commit` and `commit_caps`; test added |
| 6 | finish counts segments, not which ones | minor | `segment()` refuses a second close; the graph path's re-inserted segments are prover-internal, and the verifier always uses `segment()` |
| 7 | Recorded verifier replaces `_fold_checks` | none | The plan is checked in `_basefold` |
| 8 | D count | none | Correct (K, tables, dynamic, padding, splits) |
| 9 | `D_MAX` fixed under other grinding | minor | The bits check refuses lower grinding; a higher bound for GLM is Risk 2 |
| 10 | Weak test words; vacuous controls for new functions; missing merged/segment cases | minor | Exact GP words; added merged-set, second-commit, segment-twice and verifier tests; the setup-level tests have real "accepted" controls |
