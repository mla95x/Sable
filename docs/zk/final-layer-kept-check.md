# Final layer: the writer check once per key

## Mechanism

The final layer's setup (`zkl.setup`) runs the writer and read-count check of hypothesis (H5)
([setup-checks.md](setup-checks.md)) before it returns a key. The pipeline (`scripts/outer_cached._zk`)
makes a final-layer key for every client of every proof, so without a record the check would be a per-proof
cost. The layer-1 and layer-2 keys are kept per shape with the check's digest, so their check is a one-time
cost.

- `zkl.setup(doms, ..., checked=None)`. With `checked=None` (the default, used by the tests and the small
  pipelines) the check runs first. With a dictionary `checked = {key_digest: writer-check digest}`, the key
  is made first; if `key_digest(vk)` is in `checked` the check is skipped (a `[writers]` log line says so),
  otherwise the check runs and its digest is added. A refusal raises before the key is returned.
- `scripts/outer_cached._zk` keeps `checked` next to the client's per-shape preparation
  (`<ZK_OUTPREP>/layer{k}.zk{q}.prep.writers`, a pickle `{codeid, checked}`). A record written under another
  code identity is treated as empty: the check runs again and the record is rewritten. An unreadable record is
  treated as empty. The record is written to a per-process temporary file, synced and renamed.
  `ZK_VKCHECK=1` ignores the record. Without `ZK_OUTPREP` there is no record and the check runs every time.

The LogUp tuple bound and the layout checks of the final layer (`zkl.check_shape`) run on every setup,
including when the writer check is skipped.

## Statement and threat model

Claim: a key whose digest is in a record made by this code is the key of a circuit that passed
`writers.check`.

- What the check reads: per domain, the column roles, sizes and names, the fixed columns' values, the
  constraints, the lookups (tag, tuple, numerator, dynamic flag), the statement spec (which statement columns
  are known on which rows) and the values of the statement columns the spec declares. It never reads witness
  columns. The verifier takes the statement columns from the spec (an array's values; for a `(rows, k)`
  declaration, the public input on `rows` and 0 elsewhere), and `writers._spec_agrees` refuses a domain whose
  declared column differs from that, so the values the check reads are the key-bound ones.
- What `key_digest` binds: `ext`, `fcap` (the Merkle commitment of every fixed column), `hash`, `params` and
  `struct` (`structure(doms, spec)`: every column's name, kind, constant, shared flag and role; every
  constraint and lookup; the dynamic flags; the spec). This is everything the check reads, the fixed values
  through their commitment, under collision resistance of the hash. A client relies on the same assumption
  when it takes the digest as the whole verifier circuit.
- Two circuits with one key digest therefore give the check the same input, up to a hash collision, and with
  one code identity they give the same result.
- Adversary: the check protects against mistakes of an honest key maker (a bug in a recording); a malicious
  key maker could skip the check in any case. A record cannot make a refused circuit pass unless its key
  digest equals that of a checked circuit (a collision), or the record was written by other code (refused) or
  by hand (the same trust as the kept layer-1 and layer-2 keys, which carry only the check's digest).

No proof message, transcript, verifier step, key or soundness term depends on the record: proofs and keys are
byte-identical with and without it.

## Tests

- `tests/test_zkl_kept.py`, GPU part: an honest circuit is checked once and then served from the record (the
  check is not called and the key is equal); a forged circuit (a second live writer of one identifier) with
  the honest key's digest in the record is still checked and refused. Control: with `key_digest` replaced by
  a constant (a record keyed too coarsely), the forgery is accepted, so the test detects that defect.
- CPU part: a record made under another code identity is not trusted; no preparation means no record; save
  and reload, torn records and `ZK_VKCHECK`.
- Spec part: statement-spec forgeries (arrays in both directions, `(rows, k)` declarations) are refused by the
  spec-agreement guard.
- Byte identity on a real configuration (Qwen3-30B-A3B 1 x 4K, `results/zk-campaigns/validation/zklkeep/`):
  two runs through `outer_cached`, the first running the check and writing the record, the second using it;
  equal layer-1 and layer-2 proof hashes and equal client key digests, final verification true in both.
