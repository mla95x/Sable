# Commitments in the unique-decoding regime: query counts and parameter binding

## Statement

Two polynomial commitments are used, both BaseFold over Reed-Solomon codes on KoalaBear
(`p = 2^31 - 2^24 + 1`) with commitment challenges in the degree-8 extension `Fo`:

- `gpcs` (`zk/gpcs.py`): the main proof and recursion layers 1 and 2, rate 1/2;
- `zkpcs` (`zk/recur/zkpcs.py`): the zero-knowledge final layer, rate 1/8 (hiding).

Both are analysed in the unique-decoding regime: the proximity parameter satisfies `delta < (1 - rho)/2`,
so a committed word has at most one codeword within distance `delta`. The round-by-round analyses of the
main proof and of every layer refer to "the committed assignment"; in this regime it is unique and the
analyses need no list factor. Correlated agreement and the BaseFold fold analysis are used in their
unique-decoding form ([BCIKS20], unique-decoding theorems; BaseFold's own soundness proof).

## Query counts

Each query passes a word at distance at least `delta` from the code with probability at most
`1 - delta = (1 + rho)/2`. The counts below reach at least 103.3 bits together with the 30-bit proof of work
that precedes the queries.

| PCS | rate | per-query bound | queries | query term | with 30-bit PoW |
|---|---|---|---|---|---|
| gpcs (main proof, layers 1-2) | 1/2 | 3/4 | 177 | 2^-73.46 | 103.46 bits (BLAKE3); 103.44 bits (Poseidon2) |
| zkpcs (final layer) | 1/8 | 9/16 | 89 | 2^-73.88 | 103.88 bits |
| zkpcs (rates 1/4 and 1/16, unused) | 1/4, 1/16 | 5/8, 17/32 | 109, 81 | at most 2^-73.3 | at least 103.3 bits |

With Poseidon2 the 30-bit proof of work is checked on field elements and is worth 29.98 bits, hence the
0.02-bit difference. Constants: `gpcs.QUERIES = 177`, `gpcs.GRIND = 30`, `zkpcs.QUERIES = {2: 109, 3: 89,
4: 81}` indexed by `R` (rate `2^-R`, `R = 3` in use), `zkpcs.GRIND = 30`.

The proximity rows of the budget use the unique-decoding correlated-agreement bound, about `n/|Fo|` per
combination for codeword length `n`, which is far below `2^-200` at every size used. The paper gives each
row with its theorem.

LogUp grinding is separate from the commitment's proof of work: 11 bits in the main proof
(`llm.GRIND_LOOKUP`), 14 bits in layers 1 and 2 (`layer.LOGUP_GRIND`) and 14 bits in the final layer
(`zkl.LOGUP_GRIND`, a constant of its own). The LogUp rows and the setup checks that enforce their tuple
bounds are in [setup-checks.md](setup-checks.md).

## Zero knowledge with 89 queries

The final layer's hiding argument needs `4 N_Q <= 2^{N_V}` and `2 N_Q <= 2^{L_d}` for the hidden vectors,
with `N_Q = 89`; `zkpcs` asserts the bound on every hiding vector (`4 Q <= 2^Ld`). The zero-knowledge error
does not depend on `N_Q`.

## Binding the parameters into the transcripts

- Main proof: the transcript label starts with the version string `LLM-SUMCHECK-v7-O|`. The main proof's
  commitment parameters (177 queries, 30-bit proof of work, rate 1/2) and its 11-bit lookup proof of work
  are those of version 7 and are not configurable in production, so the version string binds them.
- Layers 1 and 2: `layer.label()` appends the layer's role and its parameters to the transcript label: label
  version, rate, queries, proof of work, the class range `CMIN..CMAX`, `NLOW`, `FLOG`, `CAPLOG`, LogUp
  grinding, `NBETA`, `MERGE` and `STACK`. The label sets the sponge's initial state, so every challenge
  depends on these values, and the next layer's recorded verifier holds that state as a constant of its
  circuit, which the published key fixes. The fixed caps are absorbed as commitments and compared with the
  key.
- Final layer: the key records its parameters, and a client's `zkl.check_floor` refuses a key with fewer
  than 89 queries at rate 1/8, less than a 30-bit proof of work or less than 14-bit LogUp grinding.

## Tests

- `tests/test_query_levels.py`: the query terms reach 103.3 bits; the main verifier and the layer verifier
  reject a proof opened with fewer queries and accept it when configured for that count (control); the labels
  bind the parameters and the layer role; `check_floor` refuses keys below 89 queries, a 30-bit proof of work
  or 14-bit LogUp grinding.
- `tests/test_zkpcs.py`, `tests/test_zkl.py`: the final layer, including its hiding hypotheses at 89 queries.
