# Layer 1 pins the LogUp chunk assignment; absorbed-message coverage check

## Statement

Layer 1 proves `R_1(st) = { messages m : the recorded verifier circuit C_s of shape s is satisfied by the
witness built from m, with public input st }`. The paper's faithful-circuits assumption (H3) requires that a
satisfying assignment of `C_s` determines a main proof that the main verifier V accepts for `st`, with every
proof check of V a constraint of `C_s`.

The main proof sends, after the commitment of the unit `fin`, one byte message A: the LogUp chunk
assignment, as text lines `domain \t lookup \t chunk` (`llm._run`). V parses it, checks every chunk index in
`[0, n)`, derives `n` (the number of multiplicity units `mult0..mult{n-1}`) and the map from lookups to
chunks, and commits `n` units. When V is recorded, these Python values become part of the structure of
`C_s`. A therefore steers the circuit's structure. Faithfulness requires that every satisfying assignment of
`C_s` absorbs exactly the recorded assignment `A_s`; the pin below enforces this.

## Threat model

The prover of layers 1 and 2 is malicious and chooses every message of the main proof and every witness value
of layer 1. The circuit `C_s` and its verification key (its fixed units, which hold the public columns `pin`
and `pinv`) are made by the setup from an honest record of shape `s`. Layer 2's record pins layer 1's fixed
caps (`layer._pin_vk`), and the model and shape are fixed by `h_circ`, which layer 2 asserts
([head-binding.md](head-binding.md)). The client checks the final proof.

## Mechanism

### Pin

While V is recorded (the transcript is a `p2rec.P2RecTranscript`), `_run` registers the index `i_A` of the
assignment message in `tr.pinned_msgs`, with its recorded payload: the list `enc(A_s)[1:]` of absorbed
elements and its form. A byte message is absorbed in the word form (32-bit words, when `|A|` is a multiple of
4 and every little-endian word is below `p`) or in the half-word form (16-bit halves otherwise); the header
element `enc[0]` (`2|A|` for the word form, `2|A| + 1` for the half-word form) is a circuit constant.
`p2chip.Plan` carries pins of both kinds:

- words domain: rows of message `i_A` get `pin = 1` and `pinv` = the recorded word, with the constraint
  `pin * (v - pinv) = 0` (the same columns pin the commitment caps);
- limb domain: rows whose identifier is `(i_A, k)` get `pin = 1` and `pinv = enc(A_s)[1 + k]`, with the
  constraint `pin * (lo + 256 hi - pinv) = 0`.

`pin` and `pinv` are fixed columns of their domain: part of the verification key. The pinned rows of both
domains must cover every element of the pinned message (asserted at recording, so a wrong index or form cannot
silently pin nothing). The structure fingerprint hashes the half-word pins, and the record logs the SHA-256
of the assignment.

Layer 1 records the Poseidon2 main verifier; a BLAKE3 recording of the main verifier stops at the
assignment message. The main prover and the native verifier are unchanged: the pin acts only under the
recorder, and the main proof bytes do not depend on it.

### Coverage check

`p2chip.Plan` runs a fail-closed check on every Poseidon2 recording: layer 1's record of the main verifier
and layer 2's record of layer 1's verifier. A recording without the algebra reads or the absorbed set is
refused. The rule, per element: every element of every non-empty message is read by something other than
the transcript sponge (the algebra chip, a non-sponge permutation, a challenge draw, a decomposition, or a
root check). Sponge permutations are tagged in `p2rec.Perms`, including the forked sponge of the
proof-of-work check. Exempt are commitment caps (read by the Merkle root checks), proof-of-work nonces
(recorded explicitly in `verify_grind_bytes`) and pinned messages. Every absorbed byte message in the
half-word form must be pinned: its header fixes the form, but a witness could choose halves that the native
encoder would absorb as words, and its padding halves would otherwise be free.

A violation raises `ValueError("layer 1: message i absorbed but read by no check ...")` and the record
stops. The check turns the class of defect that the pin closes (a message whose content steers the structure
and is otherwise unread) into a recording error.

The check is a necessary condition for faithfulness only. An element read by the algebra chip may feed a node
that no assertion reaches (a cone-of-influence check would exclude this; it is not implemented), and a
message that is read by a check and also steers the structure in Python passes it. The verifier's byte
parses are the assignment (pinned), caps whose length the absorbed header fixes, and Merkle paths whose
length is checked.

Layer 2's statement check also asserts that the zero padding of layer 1's public input is zero
(`stmtmap._pad_zero`): the statement's elements are padded to a multiple of 4, and layer 2 publishes only
commitments of the head and of the sequences, so these elements would otherwise be free.

## Why the pin is correct

No wrap. In the limb domain, `lo` and `hi` are range-checked to `[0, 256)` by RANGE8 lookups, so
`lo + 256 hi` lies in `[0, 2^16)` as an integer; `pinv` lies in `[0, 2^16)`; both are below
`p = 2^31 - 2^24 + 1`, so the field equation `lo + 256 hi = pinv` is the integer equation. In the words
domain, `v` is a field element; the word form is used only when every word is below `p` (`p2rec.encode`),
and `pinv` is such a word, so `v = pinv` in `F_p` is equality of the word.

Injectivity. The header `enc[0]` is a circuit constant, so the form and the byte length `|A_s|` are fixed.
With every payload element pinned, the absorbed element sequence equals `enc(A_s)`, and `enc` is injective
for a fixed header (word form: the bytes are the little-endian words; half-word form: the bytes are the
halves, including the zero padding of the last word). Hence in every satisfying assignment of `C_s` the
absorbed assignment message has the bytes of `A_s`, V parses `A_s`, and V's range check passes (`A_s` is the
honest assignment, which passed it when recorded). Every later check of V uses the structure derived from
`A_s`, which is `C_s`'s structure.

Completeness. Pinning `A_s` requires that every honest proof of shape `s` sends `A_s`. The prover's
assignment (`logup.Chunks.take`) packs lookups greedily in code order with counts fixed by the shape (one
count per domain and lookup); it reads neither the statement nor the data, and the domain sizes of
mixture-of-experts layers depend on the shape only. `ZK_TILE_MERGE` changes the assignment together with the
domain structure. The assignment messages of main proofs of different statements are byte-identical at all
twelve measured configurations. A data-dependent assignment would be a completeness failure, caught by the
cross-statement record tests, and never a soundness failure.

## Soundness budget

No term changes. In the half-word form the limb domain gains one constraint and two fixed columns in its
fixed unit: a slightly larger key and two more opened claims of fixed columns, with no new challenge, round,
witness column, lookup or domain size. The word form reuses the words domain's pin columns. The budget's
domain-sumcheck rows are uniform bounds (degree at most 19; the zerocheck term `49/|F|` does not depend on
the degree), and the number of `gamma` challenges, `max(1, number of constraints)`, stays 1 when the limb
domain goes from 0 to 1 constraint. `pin` and `pinv` lie in layer 1's fixed units, which layer 2's record
pins, so nothing new needs absorbing.

## Tests

- `tests/test_assign_pin.py` (tiny dense and mixture-of-experts models): a cheating prover sends the
  assignment with its last byte changed and keeps a consistent transcript. The layer-1 witness of that proof,
  built from the structure recorded on an honest proof of another statement, fails a constraint of the pinned
  domain; the honest proof of the same statement passes. With the pin removed, the record stops at the
  coverage check. Control: with the pin and the coverage check both removed, the cheating proof satisfies
  layer 1.
- `tests/test_zk_stmt.py`: a layer-1 public input with nonzero padding is rejected in layer 2; without the
  padding check the coverage check stops layer 2's record; without both, the padding passes every layer
  (control).
- The malicious-prover harness ([tests.md](tests.md)) faults the assignment message among every other class of
  check.
- `tests/test_rec_cross.py`: layer 1 recorded from main proofs of different statements is the same circuit.
