# Spec (2026-11-27): pin the LogUp chunk assignment in layer 1; absorbed-message coverage check

User decision 2026-11-27 (option 1): fix the harness finding (docs/audits/bug-2026-11-27-assign-pin.md) in the
circuit, batched with the Qwen3-32B 16K memory work (branch mem, no proof change) into one re-run of the recursion of
all twelve q16 pairs. This document is the written soundness review that precedes the code (rule 5).

## 1. Statement and current behaviour

Layer 1 proves R_1(st) = { messages m : the recorded verifier circuit C_s (shape s) is satisfied by the witness built
from m, with public input st }. The paper's `ass:faithful` (paper-zk sec-security) requires: a satisfying assignment of
C_s determines a main proof that the main verifier V accepts for st, every proof check of V being a constraint.

The main proof sends, after the commitment of the unit "fin", one byte message A (llm.py `_run`): the LogUp chunk
assignment, text lines "domain \t lookup \t chunk". V parses it, checks every chunk index in [0, n), derives n (the
number of multiplicity units mult0..mult{n-1}) and the lookup-to-chunk map, and commits n units. Under the recorder these
Python values become the structure of C_s. The bytes of A are absorbed into the Poseidon2 sponge (p2rec
`P2RecTranscript.absorb`): the header element enc[0] (2|A| for the word form, 2|A| + 1 for the half-word form) is a
circuit constant, and the payload elements are witness values with ids of kind W (words, when |A| is a multiple of 4
and every little-endian word is below p) or H (16-bit halves otherwise), range-checked in the words / limb domains and
read by the sponge permutations only. No constraint ties the payload to the recorded assignment A_s.

Consequence (harness, all three model kinds): a proof whose assignment message differs from A_s (V rejects it) has a
satisfying layer-1 witness. `ass:faithful` fails as stated.

## 2. Threat model

The prover of layers 1-2 is malicious and chooses every message of the main proof and every witness value of layer 1.
The circuit C_s and its verification key (its fixed units, which hold the public columns pin / pinv) are honest, made by
the setup from an honest record of shape s; layer 2's record pins layer 1's fixed caps (layer._pin_vk), and the shape is
selected by h_circ (the model and shape digest in the main label, which layer 2 asserts, C10). The client checks the
final proof.

## 3. Change

3.1 Pin. While V is recorded (transcript is a `p2rec.P2RecTranscript`), `_run` registers the assignment message's
index i_A in `tr.pinned_msgs` with its recorded payload: the list enc(A_s)[1:] of absorbed elements and the form
(W or H). `PC.Plan` carries the pins of both kinds (`pinned` for words, existing; `pinned_h` for halves, new):
- words domain (existing code path, `layer._pin_vk` / `_pin_caps`): rows of message i_A get pin = 1 and
  pinv = the recorded word; constraint pin * (v - pinv) = 0.
- limb domain (new): public columns pin, pinv; rows whose id is (i_A, k) get pin = 1, pinv = enc(A_s)[1 + k];
  constraint pin * (lo + 256 hi - pinv) = 0.
pin and pinv are public (fixed) columns of the domain: part of the verification key and of h_circ.

3.2 Coverage check (fail-closed, in `PC.Plan` for every Poseidon2 recording: layer 1's record of the main verifier and
layer 2's record of layer 1's verifier; a Plan of a recording without the algebra reads or the absorbed set is refused).
With the absorbed message indices and the proof-of-work nonce indices recorded by `P2RecTranscript`:
- (a) every absorbed byte message is a commitment cap read by a Merkle root check (`plan.cap_msgs`), a proof-of-work
  nonce (`rt.grind_msgs`, recorded in `verify_grind_bytes`), or pinned; every absorbed byte message in the half-word form
  is pinned (its header fixes the form, but a witness could choose halves that the native encoder would absorb as words,
  and padding halves are otherwise free);
- (b) every element of every absorbed field message is read by the algebra chip (`ap.mval`);
- (c) every payload id of a non-empty message that is not absorbed (Merkle openings) is read at least once.
The check is necessary, not sufficient, for faithfulness: an element read by the algebra chip may feed a node that no
assertion reaches (a cone-of-influence check would close that; not implemented), and a message that is read by a check
and also steers the structure in Python passes it (the review found no such site: the byte parses are the assignment,
caps whose length the absorbed header fixes, and paths whose length is checked).
A violation raises `ValueError("layer 1: message i absorbed but read by no check ...")`: the record stops. On db16838
the tiny Qwen2 record has exactly one violation, the assignment message (22 byte and 18,327 field messages absorbed;
every field element read by the algebra chip). This turns the class of the bug (a message whose content steers the
structure and is otherwise unread) into a recording error instead of a silent constant.

3.3 The pinned rows of both domains must cover every element of the pinned message (asserted; a wrong index or form
would otherwise pin nothing; this also guards the existing cap pins). The structure fingerprint hashes the half-word pins,
and the record logs the sha256 of the assignment. Recording the main verifier under BLAKE3 (trx.RecTranscript,
development scripts layer1.py and trxcheck.py) now stops at the assignment (no pin exists there); layer 1 records the
Poseidon2 main verifier. Nothing else changes: the main prover and native verifier are unchanged (the pin acts only under
the recorder);
the main proof bytes must be identical by hash (tiny models: sha256 of the message list against db16838; full scale:
the q16 main proofs are reused and verified again by every record).

## 4. Correctness of the pin (faithfulness for A)

No-wrap (rule 3). Limb domain: lo, hi are range-checked to [0, 256) by RANGE8 lookups, so lo + 256 hi is in
[0, 2^16) as an integer; pinv is in [0, 2^16); both are below p = 2^31 - 2^27 + 1, so the field equation
lo + 256 hi = pinv is the integer equation. Words domain: v is a field element; the word form is used only when every
word is below p (p2rec.encode), and pinv is such a word, so v = pinv in F_p is the equality of the word.

Injectivity. The header enc[0] is a circuit constant, so the form and the byte length |A_s| are fixed; with every
payload element pinned, the absorbed element sequence equals enc(A_s), and enc is injective for a fixed header (word form:
the bytes are the little-endian words; half-word form: the bytes are the halves, the zero padding of the last word
included). Hence in every satisfying assignment of C_s the absorbed assignment message has the bytes of A_s, V parses
A_s, and V's range check passes (A_s is the honest assignment, which passed it when recorded). Every later check of V
uses the structure derived from A_s, which is C_s's structure: the assignment no longer separates C_s from V.

Completeness. Pinning A_s requires that every honest proof of shape s sends A_s. The prover's assignment
(logup.Chunks.take) packs lookups greedily in the order of the code with counts fixed by the shape (cnt per (domain,
lookup)); it does not read the statement or the data (review: the callers tables.py:289 and llm.py:2357 use keys and
counts fixed by the shape; MoE domain sizes depend on the shape only; ZK_TILE_MERGE changes the assignment together
with the domain structure). Checks: the assignment messages of the WikiText and the random-token main proofs of q16 are
byte-identical for all twelve pairs (2026-11-27, 223-305 KB each); the harness's record A (another statement) accepts
the honest proof B; the q16 cross-proofs at q25 1x4K, a3b 1x4K, a3b 16K verify; the last two are repeated after the
change. A future data-dependent assignment would be a
completeness failure caught by these checks, not a soundness failure.

## 5. Soundness budget

No term changes. In the half-word form the limb domain gains one constraint and two fixed columns (pin, pinv) in its
fixed unit: a slightly larger key and two more opened claims of fixed columns, no new challenge, round, witness column,
lookup or domain size (the word form reuses the words domain's existing pin columns). The rows of tab:budget are
uniform bounds: the domain sumchecks are bounded at degree 19 and the zerocheck term (49/|F|) does not depend on the
degree; the number of gamma challenges is max(1, number of constraints), which stays 1 when the limb domain goes from 0
to 1 constraint. ZK_DOMDEG before and after is a sanity check only. Transcript binding (rule 8): pin and pinv are in
layer 1's fixed units, which layer 2's record pins (layer._pin_vk); nothing new needs absorbing.

## 6. Tests (forgery tests with each fix, rule 3; cross-instance, rule 9)

- T1 forgery: tiny Qwen2, Qwen3, MoE: proof B with the assignment's last byte XOR 1 by a cheating prover (harness hook,
  consistent transcript): layer-1 host check fails at the pin constraint (limb or words domain) under records A and B.
  Control: db16838 (no pin) gives 0 failing (as the harness found).
- T2 coverage: the record of the three tiny kinds passes the check with the pin; with the pin disabled (env switch for
  the test only, or the db16838 code) the check raises at the assignment message.
- T3 harness: full rerun of the harness on the fixed code: the `assign` row caught for all three kinds; every other row
  unchanged; controls unchanged.
- T4 equality: main proofs of the tiny models byte-identical to db16838 (sha256); layer-1 structure fingerprints change
  (expected: new constraints and columns); q16 recursion re-run gives cross-proofs, prep = host digests, a = b.
- T6 full scale: before the twelve-pair queue, the record (with the coverage check) of one dense and one MoE 16K shape
  runs alone; layer 2's records of the three tiny kinds pass the coverage check (test_outer and the tiny pipeline).
- T5 the existing suites (test_layer1, test_l1prep, test_outer, test_query_levels, test_p2layer1, test_zkl, the module
  checks of p2chip, trxchip, algchip, codeid).

## 7. Paper

`ass:faithful` stays as stated. The composition section's list of checks gains the harness (keeps the transcript valid
and breaks one equation per check class; found the assignment message; fixed by the pin; coverage check), replacing the
sentence that such a test was not built. sec-l1-record: the pinned assignment. tab:budget unchanged (unless 5 finds a
degree change).

## 8. Other workloads (rule 22)

GLM branch: same message, same fix (pin through its p2rec), and the same coverage check. Sable paper: unaffected.

## 9. Alternatives considered

- Paper-only: restate faithfulness against a verifier V' that ignores A's content; needs a new lemma (not in the
  literature), rejected by the user.
- Protocol change: drop A from the main proof (V derives the per-shape assignment): main-proof format change, re-run of
  every main proof; same circuit effect as the pin. Kept as the cleaner long-term design; cost ~35 h of machine time now.

## Review

| # | defect | fix |
|---|--------|-----|
| R1 | coverage (a) used "read at least twice" for nonces; the forked sponge of verify_grind_bytes also reads pending ids, so a short message absorbed before a grind passed | nonce indices recorded explicitly (rt.grind_msgs); (a) is cap / nonce / pinned |
| R2 | coverage (b) "read by the algebra chip" does not imply constrained (no cone-of-influence pruning) | stated as necessary, not sufficient (3.2); cone-of-influence check left as a follow-up |
| R3 | an unpinned half-word byte message is not faithful (form chosen by content, padding halves free) | every absorbed half-word byte message must be pinned (3.2 a) |
| R4 | the words-domain pin fails open (no row-count check) | both domains assert that the pinned rows cover every element (3.3) |
| R5 | the coverage check ran only when mval and the absorbed set were present | Plan refuses a recording without them (3.2) |
| R6 | the check also runs at layer 2; full-scale false positives untested | scope stated (3.2); T6: tiny layer-2 records and full-scale 16K records before the queue |
| R7 | section 2 misnamed the binding (h_circ is the model/shape digest; layer 2 pins layer 1's fixed caps) | section 2 and 5 reworded |
| R8 | section 5 said "no committed column" | reworded: two fixed columns in the limb fixed unit; budget unchanged (uniform bounds) |
| R9 | the structure fingerprint omitted the half-word pins | hashed; the record logs sha256 of the assignment |
| R10 | tests may exercise one pin form only | T1 reports the form per model kind; the word-form path is the existing cap-pin path (test_outer) |
| R11 | completeness checked at 3 of 12 pairs | assignment bytes compared for all twelve q16 pairs: identical (section 4) |
| R12 | the coverage check misses messages that are read and also steer the structure | stated (3.2); no such site found |
| R13 | the pin refuses BLAKE3 recordings of the main verifier | stated (3.3) |

Code-step findings (2026-11-27, after the review):

| # | finding | fix |
|---|---------|-----|
| C1 | the first coverage rule ((a)-(c) as written above) counted the algebra chip only for field messages and permutation reads only for unabsorbed ones: it flagged layer 2's unabsorbed Merkle openings read by the algebra chip, and could not tell a sponge read from a Merkle read | rule restated per element: every element of every non-empty message is read by something other than the sponge (algebra chip, non-sponge permutation, draw, decomposition, root check); sponge permutations are tagged in p2rec.Perms (the grind fork included); exempt: caps, nonces, pinned messages; half-word byte messages must be pinned |
| C2 | the check found, in layer 2's record of the layer-1 verifier (tiny Qwen2 chain), one element of layer 1's public input X read by no check: X's zero padding (stmtmap.public pads the statement's elements to a multiple of 4; layer 2 publishes commitments of the head and of the sequences only, and the native layer-1 verifier ignores the padding too). Faithful (circuit and verifier agree) but a free element of the public input | layer 2's statement check asserts the padding elements zero (stmtmap._pad_zero); forgery test: a layer-1 public input with padding 1 is rejected in layer 2; control: without the padding check the coverage check stops the record, and without both the padding passes every layer (tests/test_zk_stmt.py) |
| C3 | the synthetic hash-chip protocol of the tests (tests/test_p2chip.protocol) sends field messages its verifier never reads | the synthetic recordings opt out by name (Plan(..., coverage_check=False)); every recording of the main verifier and of a layer verifier runs the check |
