# Soundness review (2026-11-24): the list size missing from the round-by-round budget; move to unique decoding

Status: decided (user, 2026-11-24, after the adversarial review below): the commitments of the main proof, layers 1-2
and the final layer are analysed in the unique-decoding regime, with more queries; grinding unchanged. Applies to
the Sable paper (Table 2, Thm 8.4, Lem 8.3) and zk-Sable. Found by the 2026-11-24 audit (M1).

## 1. The defect

Both PCS (`gpcs`: main proof, layers 1-2, Reed-Solomon at rate 1/2; `zkpcs`: final layer, Reed-Solomon at rate 1/8)
were analysed in the Johnson regime: the query term used agreement `sqrt(rho) + eta`, `eta = 0.01`
(153 and 51 queries). Within that radius a committed word can be close to up to `L = 1/(2 eta sqrt(rho))` codewords
(70.7 = 2^6.14 at rate 1/2, 141 = 2^7.14 at rate 1/8). The round-by-round analyses define the doomed set through "the
committed assignment", as if it were unique; a prover can keep candidates open through every round drawn after the
commitments and before the opening, so each such round's error carries the number of candidates.

## 2. Why grinding alone does not close it (adversarial review, 2026-11-24)

Bounding the number of candidates by `L` needs the opening to accept only combinations of one jointly close tuple of
codewords. The commitments mix column lengths (gpcs classes 2^5..2^23, entering BaseFold at different levels, two
folds per oracle) and, in the final layer, a separate instance for the Libra vector. Per-class lists give a factor up to
the product of the class lists (~2^117), which grinding cannot cover. The step that would give `L` is mutual correlated
agreement in the Johnson regime for this BaseFold variant, which we could not confirm is proved; Sable's Lem 8.3
relies on it implicitly. A joint-list lemma for one common agreement set (the Johnson bound of the interleaved code)
holds but does not carry the argument.

## 3. Decision: unique-decoding regime

In the unique-decoding regime (`delta < (1 - rho)/2`) a committed word has at most one codeword within `delta`, so
there is no list: the round-by-round analysis with "the committed assignment" holds as written once the query term
uses `1 - delta`. Correlated agreement and the BaseFold fold analysis in the unique-decoding regime are the
original analyses ([BCIKS20, unique-decoding theorems]; BaseFold's own soundness proof); no new lemma.

Queries for at least 103.3 bits with the 30-bit proof of work (per query `1 - delta = (1 + rho)/2`):

| PCS | rate | per query | queries (old) | query term | with 30-bit PoW |
|---|---|---|---|---|---|
| gpcs (main proof, layers 1-2) | 1/2 | 3/4 | 177 (153) | 2^-73.46 | 103.44 (Poseidon2 chunks, 29.98-bit PoW), 103.46 (BLAKE3) |
| zkpcs (final layer) | 1/8 | 9/16 | 89 (51) | 2^-73.88 | 103.88 |
| zkpcs (other rates, unused) | 1/4, 1/16 | 5/8, 17/32 | 109, 81 | | >= 103.3 |

Grinding stays 11 bits (main LogUp and gathers), 14 (layers, final layer): with no list factor the LogUp rows are
103.9 / 104.0 / 103.5 / 108.9 bits as before. Every other row is unchanged; the proximity rows use the
unique-decoding correlated-agreement bound (about `n/|Fo|` per combination, above 220 bits), to be written in the
papers with the exact theorem numbers.

Zero knowledge: the final layer's hypotheses `4 N_Q <= 2^{N_V}` and `2 N_Q <= 2^{L_d}` (hidden vectors; asserted in
zkpcs) must hold with `N_Q = 89`; the tests exercise them. The bound epsilon_zk does not depend on `N_Q`.

## 4. Changes (one batch, with the 2026-11-24 audit fixes)

1. `gpcs.QUERIES = 177`, `zkpcs.QUERIES = {2: 109, 3: 89, 4: 81}`; `zkl.check_floor` from `zkpcs.QUERIES`.
2. Transcript version `LLM-SUMCHECK-v6-O` -> `v7-O` (same length; the head layout that layer 2 parses is unchanged):
   the main proof's parameters (177 queries, 30-bit PoW, 11-bit lookup PoW, rate 1/2) are those of version 7 and are
   not configurable in production, so the version label binds them (rule 8).
3. Layers 1-2 (rule 8, audit K9 and review defect 9): `layer.label()` puts the layer's role and its parameters (version,
   rate, queries, PoW, CMIN..CMAX, NLOW, FLOG, CAPLOG, LogUp PoW, NBETA, MERGE, STACK) into the transcript label,
   which sets the sponge's initial state; the next layer's recorded verifier holds that state as a constant of its
   circuit. The fixed caps are absorbed as commitments and checked against the key (unchanged). A structure digest
   in the label (as zkl absorbs) is not added: the next layer pins the verifier's circuit and its key digest is
   published.
4. The final layer's LogUp PoW is its own constant `zkl.LOGUP_GRIND = 14` (was `layer.LOGUP_GRIND`).
5. Audit K1-K5 (code identity covers settings and .c files, array directories stamped first, register one D per
   base, kept fixed columns read-only).
6. K8 (writer ids; review defect 11): a setup-time check that (tag, id) is unique among writer rows whose numerator
   is not forced to zero (fixed or committed multiplicity, every domain of the tag), and that each exempted row's
   multiplicity is constrained to zero or gated by a selector; forgery tests for both kinds. [pending]

## 5. Adversarial review: defect -> fix

| # | Defect (review of the grinding draft) | Fix |
|---|---|---|
| 1 | Factor L needs mutual correlated agreement across mixed-length classes (unproved); per-class product ~2^117 | unique decoding (sec. 3) |
| 2 | Libra vector in its own zkpcs instance: L^2 on its rows | moot (no list) |
| 3 | Opening rounds over Fq also carry L | moot (no list) |
| 4 | Weight binding for closed weights is to a list | moot for unique decoding: a committed word has one codeword within delta; state the regime in the weight-binding paragraph |
| 5 | Johnson L loose; citation placeholder | moot |
| 6 | Lemma J is the interleaved-code Johnson bound | moot |
| 7 | Rounding and the interactive figures (83.4-87.8) | papers: recompute every row from exact values, round down; interactive errors stated without PoW |
| 8 | "foldable codes ... same Johnson bound"; citation numbers | both PCS are Reed-Solomon; cite the unique-decoding theorems |
| 9 | Label omits rate and other parameters; main proof absorbs none; label not bumped | sec. 4 items 2-3 |
| 10 | Grind-level tests flaky (old nonce passes new check w.p. 2^-3..2^-7); K9 control by message shape | tests/test_query_levels.py: query counts (deterministic), labels; old-count controls |
| 11 | K8 as written would refuse the cap-word padding; covers only committed multiplicities | sec. 4 item 6 |
| 12 | BLAKE3 PoW runs on the GPU; stale "14-bit" mentions | papers |

## 6. Tests

- tests/test_query_levels.py: the query terms reach 103.3 bits; the main verifier and the layer verifier reject a
  proof opened with the old count and accept it at the old count (control); labels bind parameters and layer;
  check_floor refuses keys below 89 queries, 30-bit PoW or 14-bit LogUp PoW.
- The full recursion suite (the final layer's zero-knowledge hypotheses with 89 queries).
- Cross-instance (rule 9): the full-scale cross-proof checks of q16 at every pair.

## 7. Effect

Proof sizes: the query part of every gpcs proof grows by 177/153 (+16%), of every final-layer proof by 89/51 (+75%);
layer 2's circuit verifies 177 queries of layer 1 (more cells), the final layer verifies 177 of layer 2. Measured in
q16. The Sable paper's main proofs change too (same code): its Table 2, Thm 8.4 and Lem 8.3 move to the
unique-decoding regime (the paper-v2 session's worktree; the user coordinates).
