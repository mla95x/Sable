# Final layer: the writer check once per key (2026-11-29)

## Problem
`zkl.setup` runs `writers.check` (the setup-time check of (H5), docs/spec-2026-11-29-k8-qwen.md) every time it is
called, and `scripts/outer_cached._zk` calls it once per client per proof: the final layer's key is not kept. q18
measured the check at 0.5 s per client per proof at Qwen3-32B 16K (11.2 M writer identifiers, 24 threads), against
about 0 s for the key itself (q17, no check). The layer-1 and layer-2 keys are kept per shape (outer_cached._setup, with
the check's digest), so their check is one-time. The final layer's is the only per-proof cost the check adds.

## Change
- `zkl.setup(doms, ..., checked=None)`. With `checked=None` (default; tests, zk_tiny, outer_gpucheck) nothing changes:
  the check runs first. With a dict `checked = {key_digest: writer-check digest}`, the key is made first; if
  `key_digest(vk)` is in `checked` the check is skipped (one `[writers]` log line says so); else the check runs and the
  digest is added. A refusal raises before the key is returned, as before.
- `scripts/outer_cached._zk` keeps `checked` next to the client's per-shape preparation (`<ZK_OUTPREP>/layer{k}.zk{q}.prep.writers`,
  pickle `{codeid, checked}`), refused under another code identity (`codeid.check`). Without ZK_OUTPREP there is no
  record and the check runs every time.

## Statement and threat model
Claim: a key whose digest is in a record made by this code is the key of a circuit that passed `writers.check`.
- What the check reads: per domain the column roles, sizes and names, the fixed columns' values, the constraints, the
  lookups (tag, tuple, numerator, dynamic flag), the statement spec (`status_of(spec)`: which statement columns are
  known on which rows) and the values of the statement columns the spec declares, which it takes from the domains. It
  never reads witness columns. The verifier takes those statement columns from the spec (an array's values; for a
  (rows, k) declaration the public input on rows and 0 elsewhere), so `writers._spec_agrees` refuses a domain whose
  declared column differs from that (review round 1, item 1): the values the check reads are then the key-bound ones.
- What `key_digest` binds: `ext`, `fcap` (the Merkle commitment of every fixed column), `hash`, `params` and `struct`
  (`structure(doms, spec)`: every column's name, kind, constant, shared flag and role; every constraint and lookup;
  the dynamic flags; the spec). That is everything the check reads, the fixed values through the commitment
  (collision resistance of the hash, the same assumption under which a client takes the digest as the whole verifier
  circuit: 2026-11-22 audit).
- So two circuits with one key digest give the check one input, up to a hash collision; with one code identity they
  give one result.
- Adversary: whoever makes the key is the party the check protects against mistakes of (an honest recorder with a bug);
  a malicious key maker could skip the check in any case. The record cannot make a refused circuit pass unless its key
  digest equals that of a checked circuit (a collision) or the record was written by other code (refused) or by hand
  (the same trust as the kept layer-1/2 keys, which carry only the check's digest).

No proof message, transcript, verifier step, key or soundness term changes; the proofs and keys must be byte-identical
to those of k8-qwen a418cd6, checked by hash.

## Tests
- tests/test_zkl_kept.py (GPU): an honest circuit is checked once and then served from the record (the check is not
  called, the key is equal); a forged circuit (a second live writer of one identifier) with the honest key's digest in
  the record is still checked and refused; control: with `key_digest` replaced by a constant (a record keyed too
  coarsely), the forgery is accepted, so the test detects that defect. CPU part: a record made under another code
  identity is refused; no preparation, no record.
- Byte identity: the k8-qwen byte check (results/k8-qwen/bytecheck.py) on this code; one real configuration run twice
  through outer_cached (first run: check, record written; second: record used, `[writers] ... not re-run`, final-layer
  setup back to about 0 s), layer-1/2 proof hashes equal to q16/q18 and client key digests equal between the two runs.

## Cost
Removes 0.5 s per client per proof at 16K (less at 4K); adds one dict lookup and, on the first proof of a shape and
client, one small pickle write.

## Review round 1 (fresh context, 2026-11-29): defect -> fix

| # | Defect | Severity | Fix |
|---|---|---|---|
| 1 | writers.check read declared statement columns from the domains, the verifier from the key-bound spec; a spec that repeats an identifier, with honest domain data, was accepted (pre-existing in k8-qwen, both paths, every layer with array or (rows, k) declarations; the honest pipeline builds the spec from the domains, so it agreed) | material | `writers._spec_agrees` in status_of refuses a mismatch (array: equal values; (rows, k): zero off the rows); tests/test_zkl_kept.py spec part, control on a418cd6 accepts the forgery |
| 2 | algsrc's zero off the public-input rows checked by `assert` (outer.fill) | minor | raises ValueError |
| 3 | a record from other code raised after record and build | minor | treated as empty (the check runs again, the record is rewritten), never trusted, also under ZK_ALLOW_STALE |
| 4 | no ZK_VKCHECK equivalent | minor | ZK_VKCHECK=1 ignores the record (the check runs again) |
| 5 | fixed .tmp name, no fsync, a torn record failed on load | minor | per-process temporary name, fsync, rename; an unreadable record is treated as empty |
| 6 | with checked={}, zkl's own asserts run before the check (another exception type than the default path) | minor | noted here; a refusal is still raised before the key is returned |
| 7 | tests only forged fixed columns | minor | spec forgeries (array both ways, (rows, k)), record save/reload, other-code, torn and ZK_VKCHECK cases |
| 8 | ZK_FANOUT_EXACT=1 can add a KEYBITS refusal that soundness does not need | none | noted; the default is off and q18 ran with it off |
| 9 | pickle load of the record | none | the same trust as the .prep and kept keys beside it |

Item 1 also bears on the (H5) evidence of q18 (k8-qwen a418cd6, without _spec_agrees): there the outer layers' and
the final layer's specs are `layer.statement_cols(doms)` of the same domains (outer.fill), with algsrc's rows outside
the public input asserted zero, so the check read the key-bound values; the validation runs of this branch confirm
it on a real configuration (no refusal on honest Qwen circuits).

## Validation (Qwen machine, 2026-11-29, 4e25361, code id d4bcc9f90765879e; results/zklkeep/)
- Byte check (results/k8-qwen/bytecheck.py): 14 HASH lines equal to a418cd6's (synthetic layers 1-3 keys and proofs,
  tiny Qwen layers 1-2, per-client final-layer key digests, verification).
- tests/test_zkl_kept.py: CPU, spec and GPU parts pass; the spec forgery's control on a418cd6 accepts it.
- Qwen3-30B-A3B 1x4K from the q16 main proof: record fingerprint e6124a5d2ab1ca42 and prep l1digest e1c6c70b109df8a0
  (both equal to q16); run a: layer1.proof c7044f819d562b9b, layer2.proof 0ef8dd9e0d5fbafd (q16 run 2), the final
  layer's check ran (8,215,860 writer identifiers) and wrote the record; run b: layer-1/2 keys kept, `[writers]
  final-layer key ab796a86383ed31c: ... not re-run`, final-layer setup 0 s (1 s in run a), the same proof hashes, the
  same client key digest ab796a86..., which q17 (no check) and q18 (a418cd6) also logged; final verify True in both;
  honest outer-layer and final-layer specs pass the spec-agreement guard.
- On the GLM machine two runs of the same byte check on 4e25361 failed at different places (a sumcheck and a GKR
  check) in a freshly built worktree while a418cd6 passed in its existing one; a fresh-worktree control of a418cd6 under
  the same environment was requested (GLM addendum 20). The change touches no proving code.
