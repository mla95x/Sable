# Recursive compression: overview of the layers

zk-Sable compresses a Sable main proof by recursion into one zero-knowledge proof per client. Every layer is
proved with the main proof's own stack: domains, LogUp and a multilinear commitment. This note describes the
layers, how each layer's circuit is obtained from the previous verifier, and the checks that tie the
circuits to the verifiers they replace. The paper gives the protocol and the proofs.

## Layers and hashes

| layer | proves | public input | transcript and commitment hash |
|---|---|---|---|
| main proof | inference of B sequences by the committed model (Sable) | the main statement | Poseidon2 (`ZK_HASH=poseidon2`) |
| layer 1 | the main verifier accepts the main proof | the main statement | Poseidon2 |
| layer 2 | layer 1's verifier accepts, with the statement checked in the circuit | the commitments of the statement's head and of each sequence | Poseidon2 |
| final layer, per client | layer 2's verifier accepts, in zero knowledge | the head's commitment and the client's own sequence's commitment | BLAKE3 |

Layers 1 and 2 hash with Poseidon2 over KoalaBear (`p = 2^31 - 2^24 + 1`) so that the next layer can
arithmetize their verifiers at a few hundred cells per permutation. The final layer is verified by the client
only, never inside a circuit, so it hashes with BLAKE3, and its hiding and its own binding do not rest on
Poseidon2. `zk/recur/outer.py` also supports further outer layers (from layer 3 on the verified proof has the
same shape at every layer); the pipeline uses layer 1, layer 2 and the final layer.

## Layer 1: chips joined by a memory

Layer 1 is a fixed set of domains ("chips") that share one LogUp memory. Every value has an identifier;
producers write `(tag, id, value...)` with the number of reads as multiplicity, and consumers read it with
multiplicity 1. The identifiers, operation types and multiplicities depend only on the main circuit (model
and shape): they are fixed columns, committed once per shape, and their caps are layer 1's verification key.
The values are the witness. Layer 1's circuit is therefore specific to a (model, shape) pair, as the main
proof's fixed units already are.

### The Poseidon2 chip (`zk/recur/p2chip.py`)

Recording the main verifier (`zk/recur/p2rec.py`) yields the transcript and the commitment's Merkle checks
as one list of Poseidon2 permutations whose 16 inputs each name the value they read: a constant, an element
of the transcript's first message (the protocol prefix and the statement), an element of a field message, a
32-bit word or a 16-bit limb of a byte message, or an output of an earlier permutation. Besides the
permutations it records the challenge draws, the query draw, the proof-of-work checks and the Merkle root
checks. The chip proves that the challenges, the query positions and the proof-of-work checks are those of
the Poseidon2 transcript over the proof's messages, and that every Merkle query check holds. Its domains:

- `perm`: one row per permutation in each segment, segments joined by `(MID, t, 16 k + j, value)`; segment 0
  reads the 16 inputs (a Merkle path node reads its order bit and takes `(current, sibling)` or
  `(sibling, current)`), the last segment writes the 16 outputs;
- `const`, `pub`, `elem`, `words`, `limbs`: public constants, statement elements, message elements (also
  written for the algebra chip), 32-bit words of byte messages (caps, siblings, nonces; cap words are also
  written with a committed multiplicity, since the number of root checks that land on an entry depends on the
  queries), and range-checked 16-bit limbs of byte messages that are not field words;
- `chal`: one row per challenge coordinate;
- `dec`: query positions and proof-of-work checks, from the bits of each squeezed element;
- `root`: per root check and query, the digest equals cap entry `q >> shift`;
- `table`: the 7- and 8-bit range tables.

Compact identifiers: output `j` of permutation `t` is `16 t + j`; other values follow.

### The algebra recorder and chip (`zk/recur/alg.py`, `zk/recur/algchip.py`)

During recording, `fe.fe(4)` and `fe.fe(8)` return values that carry a node identifier, and every primitive
(add, sub, neg, multiplication by a public scalar, mul, inv) is an operation. Comparisons of traced values
(`==`, `!=`, and `np.array_equal` on extension arrays) become assertions. Values enter as sources:

- messages and challenges: a sent or recorded message, or a challenge array, is traced to its elements;
- array code: the verifier's array routines run unchanged, and a shadow recomputes each result with traced
  operations and registers the result with the nodes of its values; copies and views carry the registration;
- query positions: BaseFold's query checks run as `fold_checks_traced`, with positions tracked symbolically,
  window offsets selected by query bits, and twiddles and domain points written as products over the bits,
  so the trace has the same shape for every proof;
- the statement: token and target values enter as bits (public inputs), and the vocabulary indicators run as
  `vocab_indicator_traced`, with no branch on the statement.

An extension value that enters an operation with no provenance and no node of its value is refused at
recording. `algchip` proves the resulting DAG: node values in the memory `(VAL, node, half, 4 limbs)`, one
domain per operation type (linear combinations, F4 and F8 products, base-times-F8 products, inverses,
sources, assertions), message elements read from the Poseidon2 chip, challenge coordinates relayed from it,
query bits from its query rows, and statement bits as public columns.

### Challenge draws with a fixed shape

A draw squeezes a fixed number of words, `transcript.chal_words(k)`, for `k` base challenges and keeps the
first `k` values below `p`. Every draw therefore has the same shape for every proof. Fewer than `k` accepted
values occur with probability at most about `2^-44` per draw; the verifier then rejects and the prover proves
again with another 256-bit salt (part of the statement), so layer 1 has no retry path.

### Recorded byte messages

Byte messages whose content steers the verifier's structure are pinned in the circuit, and a coverage check
refuses recordings in which an absorbed message is read by no check: see [assignment-pin.md](assignment-pin.md).

## Layer 2 and the private statement

Layer 1's public input is the statement itself: the transcript label (policy, `C_W`, `h_circ`, token
hashes, nonce, salt) and the token arrays. It reads the statement in three places (`zk/recur/stmtmap.py`):
the label's elements in `p2pub`, statement bits in the algebra sources, and the block sums of `algsel`,
whose wiring follows a sort of the statement's arrays. Layer 2's circuit is the recorded verifier of layer 1
followed by the statement check (`StatementMap.check`): from layer 1's public input, private in layer 2, and
the prover's hints, it proves the sort of every block-sum call (a permutation argument whose challenges are
drawn after the order is absorbed), evaluates every deferred claim on layer 1's statement columns, asserts the
head's `C_W` and `h_circ` ([head-binding.md](head-binding.md)) and the zero padding of the public input, and
computes the commitments of the head and of each sequence, which it publishes.

## The final layer

The final layer (`zk/recur/zkl.py`) proves the domains of layer 2's verifier circuit for one client and
publishes only the head's commitment and that client's sequence commitment. It differs from the other layers
where they reveal witness data:

- padding rows: every domain gets random rows that its constraints and lookups skip, gated by a selector, so
  a claim on a column is uniform in the extension field (paper, lemma on uniform evaluations);
- committed LogUp: lookups are grouped and each group commits its fraction sum, with one relation per group
  joining the constraints;
- one sumcheck over all domains at once, masked with Libra, so every round message is uniform given the
  claim;
- a hiding commitment (`zk/recur/zkpcs.py`, rate 1/8, salted leaves, masked columns).

A client checks its key's parameters against the soundness budget (`zkl.check_floor`) and verifies its proof
against its own sequence. Query counts and parameter binding: [commitment-unique-decoding.md](commitment-unique-decoding.md).

## Keys and per-shape preparation

The fixed columns of layer 1 depend only on the model and shape. `zk/recur/l1prep.py` captures them once per
shape (`ZK_L1PREP`) with a skeleton of the domains, and later proofs assemble their domains from the stored
fixed columns, their own witness and the recomputed statement data. The outer layers are prepared once per
shape (`ZK_OUTPREP`). Layer keys are kept per shape with the digest of the setup checks, and caches,
preparations and kept keys carry a code identity (`zk/recur/codeid.py`) and are refused under other code.
The setup checks that every key passes are in [setup-checks.md](setup-checks.md) and
[final-layer-kept-check.md](final-layer-kept-check.md).

## How the circuits are tied to the verifiers

- Cross-statement records: layer 1 recorded from main proofs of different statements, or of one statement
  with different salts, must be the same circuit (same operation DAG, assertions, Merkle checks and draws);
  `tests/test_rec_cross.py`, and at full scale the cross-record runs of the evaluation.
- Mutation and fault injection: every change to a message that the verifier rejects must fail an assertion
  or a Merkle root of the recorded circuit; the malicious-prover harness covers every class of check
  ([tests.md](tests.md)).
- Coverage: every absorbed message element is read by some check other than the sponge, or is a cap, a nonce
  or pinned ([assignment-pin.md](assignment-pin.md)).
