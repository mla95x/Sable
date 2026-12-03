# Layer 2 binds the head's C_W and h_circ

## Statement

The main statement's head is

    hd = "Q|" ‖ len(pol) ‖ pol ‖ C_W ‖ h_circ ‖ T

where `pol` is the serving policy, `C_W` the weight commitment, `h_circ` the digest of the model and shape
(the circuit) and `T` the token count of the shape. The head is part of the main transcript's label. Layer 1
takes the label as public input, as 16-bit halves of its 32-bit words, and pins the weight and table caps of
the model it was recorded from, so that a satisfying layer-1 witness is a proof of inference by that model.
Layer 2 hashes the head's halves into the head commitment `gc(hd)`, which every client's final proof
publishes and which the client compares with the head it was given.

Property: under a final-layer key recorded from a statement with `(C_W*, h*)`, every accepting chain has a
label whose `C_W` and `h_circ` fields equal `C_W*` and `h*`. A client holding a head that names another
model or another circuit rejects.

## Mechanism

Layer 2's statement check (`zk/recur/stmtmap.py`, `StatementMap._head_pins`) asserts, for every 16-bit half
of the label that holds a byte of `C_W ‖ h_circ`, that the half equals its value in the statement layer 2
was recorded from. These values are constants of layer 2's circuit. They are therefore fixed by layer 2's
verification key and, through the pins of the outer layers' keys (`layer._pin_vk`), by the final layer's key.

- Location: the 64 bytes start at `s = len(PREFIX) + 2 + 4 + len(pol)`, read from the recorded statement; the
  halves covering `[s, s + 64)` are asserted. The check refuses a label that does not start with the
  Poseidon2 head marker `Q|` or that is shorter than its policy length says.
- When `s` is odd (the default policy gives `s = 159`) the first and the last asserted halves each hold one
  byte outside the region: the last byte of `pol` (the last byte of the server-prefix digest) and the first
  byte of `T`. `T` is fixed per key in any case. The key therefore also fixes one byte of the server-prefix
  digest, and a policy that differs from the recorded one only in that byte needs its own key. This affects
  completeness only.
- The main proof, its label and layer 1 are unaffected by the check; it consists of constraints in layer 2
  (and hence in the final layer, which proves layer 2's verifier).

## Why it is sound

Let K be a final-layer key recorded from a statement with `(C_W*, h*)`. The assertions are constraints of
layer 2, and the final layer proves layer 2's verifier under pinned keys, so every accepting chain under K
has a layer-1 public input whose label halves at those positions equal the recorded constants. The label's
`C_W` and `h_circ` are then `C_W*` and `h*`. With layer 1's weight pins (the caps of model `C_W*`), the head
the client checks through `gc(hd)` names the model whose weights are pinned. A client holding
`head(C_W')` with `C_W' != C_W*` rejects, because `gc(head(C_W'))` differs from the published value, which
is computed in the circuit from label halves that are now constants (collision resistance of the sponge
that computes `gc`).

The positions are computed from the recorded statement's policy length. A proof whose policy has another
length moves `C_W` within the label; the asserted halves then hold other bytes, which match the constants
only by coincidence on 64 bytes, 32 of which are a SHA-256 digest. Such proofs fail to complete and give the
prover nothing.

The check adds constraints only. It introduces no hash assumption and no soundness term.

## Tests

- `tests/test_head_bind.py`: layer 2 is recorded once from an honest proof A and filled with the layer-1
  proofs of an honest proof B (no failing assertion) and of a proof B' that uses the honest weights but
  whose label claims another `C_W` (layer 1 accepts B', since its weight pins hold; layer 2 rejects it).
- `tests/test_zk_stmt.py`: the statement kept private past layer 1, the per-client publication of the head
  and sequence commitments, and the rejection of a layer-1 proof bound to another statement.
