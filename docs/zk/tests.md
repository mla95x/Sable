# Tests of the recorded circuits

This note accompanies the zk-Sable paper. The paper's composition theorem rests
on Assumption (H3), *faithful circuits*: an assignment that satisfies a layer's recorded circuit determines
a proof that the previous layer's verifier (for layer 1, the main verifier's proof checks) accepts. The
recorder makes this plausible by construction; this note describes the tests that support it and what they
leave open. The paper keeps a one-paragraph summary (Appendix C, paragraph "Tests", label `app:faithful`).

## Running the tests

Each test module runs as a script or under a test runner from the repository root with `PYTHONPATH=.`. The
transcript hash is fixed per process by `ZK_HASH`. Most recursion tests use `ZK_HASH=poseidon2`, as the pipeline
does. Four modules build BLAKE3-transcript circuits and fail under `ZK_HASH=poseidon2` with
`'_T' object has no attribute 'ev'`; run them with `ZK_HASH=blake3`:
`tests/test_layer1_host.py`, `tests/test_query_levels.py`, `tests/glm/test_layer1_host.py` and
`tests/glm/test_query_levels.py` (all 12 checks pass on the release tree, `results/zk-campaigns/validation/keyind25/b3tests.log`).
GPU tests need the GPU to themselves; on the eight-GPU machine run one warm-up proof after creating a worktree
(README, known issues).

## Faithful circuits

**Pin of the LogUp chunk assignment.** The pin of the main proof's LogUp chunk-assignment message
(paper, Section 5, recording of layer 1) constrains each absorbed 16-bit half `v`, recomposed from two bytes
range-checked to `[0, 256)`, by

    pin * (v - pinv) = 0,

which holds over the integers since `v, pinv < 2^16 < p`. Each record asserts that the pinned rows cover the
whole message. Test: `tests/test_assign_pin.py` (forgery with a changed assignment byte, coverage with the
pin removed).

**Coverage check.** The record checks that every message element is read by some check other than the
transcript sponge (apart from caps, nonces and pinned messages). The coverage check is a necessary condition
only:

- an element read by the algebra may feed a node that no assertion reaches, which a cone-of-influence check
  would exclude and which we have not implemented;
- an element may steer the circuit's structure (of the verifier's byte parses, only the pinned assignment is
  known to).

**Malicious-prover harness.** The harness applies one fault to a message as the prover sends it, so that
every later challenge is derived from the changed message, and continues from the prover's honest values.
It faults every class of check of the main verifier at the first and the last message of each class:

- commitments and caps;
- LogUp bookkeeping and balance, and the table side;
- proofs of work;
- sumcheck, zerocheck and GKR rounds and final evaluations;
- claim consistency;
- the statement's indicator columns;
- every check of the opening.

It also faults the committed witness (a multiplicity column, a BaseFold oracle) and uses statements that
name other tokens. For each fault it checks that the native verifier rejects and that layer 1's constraints
fail under records made from the same statement and from another statement.

On a dense Qwen2-shaped, a QK-normalized Qwen3-shaped and a mixture-of-experts small model it catches every
class (53, 53 and 52 faulty proofs), and control runs confirm that each test detects its defect.

**Cross-statement records.** Layer 1 recorded from main proofs of different statements must be the same
circuit (`tests/test_rec_cross.py`); at full scale, the evaluation section of the paper reports the
cross-record tests on the measured shapes.

## What the tests do not show

- The point-reduction rounds of the opening are sent on the commitment's device transcript, which the
  harness cannot change; they are exercised only through the column values they reduce.
- Each class is faulted at one or two messages and one element.
- For checks reached first by an earlier check (a sumcheck's final values read after its own final check,
  the dynamic-set LogUp sums, the fixed public columns) the liveness of the later assertion is not tested.
- The harness runs on small models with layer 1's witness evaluated on the host; the full-scale shapes are
  covered only by the cross-record tests.

## The prefix formula

The verifier evaluates the prefix-sum formula of `eq` (paper, Appendix B, `lem:prefix`) with `O(k)`
operations, by the algorithm given there. Its outputs equal brute-force sums for every `K <= 2^k`, `k <= 4`, in `F_{p^4}` and
`F_{p^8}`, with and without `y` (`tests/test_prefix_eq.py`).
