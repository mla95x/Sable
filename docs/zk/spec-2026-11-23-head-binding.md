# Spec and soundness review (2026-11-23): layer 2 binds the head's C_W and h_circ

Decision (user, 2026-11-23): close audit C10 by asserting the head's C_W and h_circ in layer 2.

## Defect

The statement head hd = "Q|" ‖ len(pol) ‖ pol ‖ C_W ‖ h_circ ‖ T is part of the main transcript's label, which layer 1 takes
as public input (its elements are 16-bit halves of the label's words). Layer 1 pins the weight and table caps (so the
circuit proves inference by the recorded model), but nothing compares the label's C_W or h_circ with them: the main
verifier's comparison is a SHA-256 in Python. Layer 2 hashes the head's halves into gc(hd) and publishes it. A main
proof by model A whose label claims C_W' passes every layer, and a client holding head(C_W') accepts it: the
model it was told about is not the model that ran. Only the key digest (if the client obtained it for model A) catches it.

## Change

Layer 2 (zk/recur/stmtmap.py check) asserts, for every 16-bit half of the label that holds a byte of C_W ‖ h_circ, that
the half equals its value in the statement layer 2 was recorded from. The values are constants of layer 2's circuit,
hence of its verification key, and through the outer pins (layer._pin_vk) of the final layer's key.

- Statement: unchanged (no change to the main proof, its label or layer 1).
- Location of the 64 bytes: s = len(PREFIX) + 2 + 4 + len(pol), read from the recorded statement; the halves covering
  [s, s + 64) are asserted. When s is odd (the default policy: s = 159) the first and last asserted halves also hold one
  byte outside the region: the last byte of pol (the last byte of the server-prefix digest hpre) and the first byte of
  T (the shape's token count, already fixed per key). The key therefore also fixes that one byte of hpre; a policy that
  differs only there needs another key (documented; no effect on soundness).
- Proof format: layer 2 and the final layer change (new constraints, new keys); main and layer-1 proofs unchanged.

## Soundness

Let K be a final-layer key recorded from a statement with (C_W*, h*). Every accepting chain under K has a layer-1 public
input whose label halves at those positions equal the recorded constants (the assertions are constraints of layer 2,
which the final layer proves under pinned keys). So the label's C_W and h_circ equal C_W* and h*; with the weight pins of
layer 1 (the caps of model C_W*), the head the client checks through gc(hd) names the model whose weights are pinned.
A client holding head(C_W') with C_W' != C_W* rejects: gc(head(C_W')) != the published gc, since the published value is
computed in-circuit from label halves that are now constants. No new hash assumption; the change only removes freedom.

Position: s is computed from the recorded statement's policy length. A proof whose policy has another length moves C_W
in the label; the asserted halves then hold other bytes, which equal the constants only by a coincidence on 64 bytes of
which 32 are a SHA-256 digest (h_circ): no completeness for other policies, and no soundness gain for the prover.

## Tests

- Forgery (tests/test_zk_stmt.py): a main proof with honest weights whose label carries another C_W: layer 2 fails
  (the audit's forge_head scenario), and passes for the honest label.
- Full regression suite; q12 re-records layer 2 and the final layer for every pair.
