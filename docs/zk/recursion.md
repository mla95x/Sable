# Recursive compression: design of layer 1

Status: the BLAKE3 compression gadget and its LogUp wiring (`zk/recur/b3dom.py`,
`tests/test_b3gadget.py`, `tests/test_b3wire.py`), the transcript recorder (`zk/recur/trx.py`) and
the transcript chip (`zk/recur/trxchip.py`, `tests/test_trxchip.py`), the Merkle chip
(`zk/recur/mrk.py`, `zk/recur/mrkchip.py`, `tests/test_mrkchip.py`) and the algebra recorder and chip
(`zk/recur/alg.py`, `zk/recur/algchip.py`, `tests/test_algchip.py`) are built.

## Goal and hash choice

Layer 1 proves that the main-proof verifier accepts. Layers 2 and up prove that the previous layer's
verifier accepts, until one small proof remains.

- The main proof is unchanged and uses BLAKE3: a sequential-mode transcript, and Merkle trees with
  single-chunk leaves and nodes. Layer 1 must therefore arithmetize BLAKE3, with the existing gadget
  (5,344 cells per compression).
- Layers 2 and up commit and hash with Poseidon2 over KoalaBear, so arithmetizing their own verifiers
  costs a few hundred cells per permutation instead of about 5,300. This adds Poseidon2's assumption
  for the outer layers only.
- Layer 1 is proved with the main proof's own stack: domains, chunked LogUp and GPCS. Every gadget is a
  domain, and the gadgets are joined by a LogUp memory.

## What layer 1 must compute (64-layer 1x4K main proof)

| Work | Count | Source |
|---|---|---|
| Transcript compressions | 1.72M (1.21M absorbing, 0.51M outputs) | sequential BLAKE3 over the message stream |
| Merkle and leaf compressions | 2.50M | query openings: leaves (64-column chunks), chaining, paths, mixed-height injections |
| F4 multiplications | 11.0M | sumcheck and GKR round checks, claims, closed-form public columns |
| F8 multiplications | 0.22M | commitment openings, BaseFold folds, queries |
| Challenges | 506K | rejection sampling of 31-bit words |

At about 5,300 cells per compression and tens of cells per extension operation, layer 1 has about
1.8e10 cells, roughly 6% of the main proof at the measured 1.3 us per compression.

## Architecture: chips joined by a memory

Layer 1 is a fixed set of domains ("chips"):

- **BLAKE3 chip**: G rows, input rows and output rows (built). Input rows take the chaining value,
  block words, counter, block length and flags.
- **Byte/word chip**: a field element `v < p` as 4 bytes (range lookups), so proof messages (field
  elements) can be absorbed as BLAKE3 words, and BLAKE3 output words become field values.
- **Challenge chip**: one row per draw of k field coordinates, from k + 8 output words. Each word
  gives a 31-bit value, an accept flag (`value < p`, from its bytes), and selectors that place the
  accepted values in order. Retry: see below.
- **F4/F8 chips**: a multiplication row has 2 x 4 (or 2 x 8) inputs and 4 (8) outputs, each output a
  degree-2 polynomial over Fp. This is native arithmetic, so wrap-freedom is automatic. Additions are
  linear and fold into the consumers' expressions.
- **Assertion rows**: equalities the verifier checks (a sumcheck round sum, a final claim, a Merkle
  root against a cap) become memory reads of one id by two consumers.
- **Memory**: every value has an id. Producers write `(tag, id, value...)` with multiplicity minus the
  number of reads, and consumers read it with multiplicity 1. This is the same LogUp memory as the
  BLAKE3 wiring.

The ids, op types and multiplicities depend only on the main circuit (model and shapes). They are
**fixed columns**, committed once per main-circuit shape like the main proof's fixed table units, and
they are layer 1's verification key. Values are the witness.

## The recorder

A run of the main verifier, instrumented at its primitives, emits the op list: each BLAKE3
compression, each F4/F8 product, each byte/word conversion, each challenge draw and each assertion,
with ids for their operands. The same run gives the fixed columns (structure) and the witness
(values).

The hybrid verifier (Python control flow plus the compiled core in `zk/cuda/vcore.cpp`) makes this
practical. Its arithmetic is concentrated in a few compiled routines (sumcheck, GKR, equality tables,
MLEs, program evaluation) plus scalar `fe.py` operations, and each routine can emit its ops.

## Decisions

1. **Challenge retry**: a draw squeezes a fixed k + 8 + ceil(k/16) words (`transcript.chal_words`)
   and keeps the first k below p, so every draw has the same shape. Fewer than k accepted words is at
   most about 2^-44 likely per draw; the verifier then rejects and the prover changes its 256-bit salt
   (part of the statement) and proves again, so layer 1 has no retry path. (The earlier k + 4 words
   with retries made the layout depend on the proof: a draw of 288 coordinates retried in one toy
   proof and not in another.)
2. **Fixed structure per shape**: layer 1's circuit is specific to a (model, shape) pair, as the main
   proof's fixed units already are.
3. **Segmentation**: layer 1 is split into segments of at most 2^30 cells, each a fixed circuit, with
   the memory spanning segments through boundary claims. This is deferred until the full op list
   exists.

## The transcript chip (milestone 1)

`trx.record` runs the main verifier with a logging transcript, and `trx.layout` turns the log into
the byte stream (each byte a constant, a message byte or a re-absorbed output byte), the
compressions and the draws. `trxchip` proves the transcript from that layout:

- **Compressions**: the absorbing blocks and the output blocks of every squeeze, one G/IN/OUT
  group each. IN rows read the chaining value from the previous absorbing compression's output words
  (or take the IV), take the counter, block length and flags as constants, and read block words byte
  by byte from the stream; padding bytes are zero. OUT rows write all 16 output words.
- **Stream** `(pos, byte)`: written once per position, with the number of compressions that read it,
  by four writers: public constants; message elements (4 bytes of a canonical value below p);
  byte messages; and relays, which read an output word and write its re-absorbed bytes.
- **Draws**: one row per output word a draw reads. The row splits the word into its top bit and a
  31-bit value, computes the accept flag `value < p` from the bytes, and chains a running count of
  accepted words through the memory. The first k accepted values are written as
  `(draw, m, value)` for the consumers.

The test proves the transcript of a short synthetic protocol (field and byte messages, base and
extension challenges, multi-block outputs) and checks that a changed message element and a wrong
challenge are rejected. `python -m scripts.trxcheck` checks the constraints and the memory balance on the
host for a real proof's whole transcript: the toy model's has 24,813 compressions and 8,000 draws.
A real prefix is too large for the test, because the first message alone (44.7 KB of bytes) needs
about 700 compressions, and G domains above 2^14 rows take NVRTC more than 15 minutes to compile.
Query positions and the proof-of-work checks are covered by the Merkle chip below.

## The Merkle chip (milestone 2)

During `trx.record`, `mrk.hooks` replaces the commitment's query checks (`gpcs.leaf_digest_host`,
`gpcs._check_path`, `gpcs._check_mixed`) with recording versions. Every one-shot BLAKE3 hash they
compute becomes an op: leaf chunks of up to 64 columns, chain steps (chunks and merged-set units),
path nodes, mixed-height injections. Each input word of an op has an origin: an element of a
recorded field message, a word of a byte message (path siblings), or an output word of an earlier
op. A root check compares an op with the cap entry `q >> shift` of a cap the transcript absorbed.

`mrkchip` proves the ops with the same G/IN/OUT rows as the transcript, in their own memories:

- **Path order**: a path node reads (current, sibling) or (sibling, current). Each block word reads
  one of two tuples, selected by the compression's query bit, which it reads from `(QBIT, qi, b)`.
- **Queries**: one row per query reads the low word of its 8 output bytes from the transcript chip,
  splits it into bits per byte, and writes the bits and the shifted values `q >> s` the checks use.
- **Caps**: every word of every cap used is read from the transcript stream (the cap's absorbed
  bytes) and written with a committed multiplicity, because how many root checks land on an
  entry depends on the queries. Root rows read the op's output word, `q >> shift` and the cap word.
- **Leaf elements**: canonical bytes of the recorded field values, the same gadget as the
  transcript's message elements.
- **Proof of work**: each grinding check is one more op, BLAKE3 of a transcript output digest (read
  from the transcript chip) and the 8-byte nonce (read from the stream like a cap word); its first 8
  output bytes as a little-endian integer must be below 2^(64 - bits), checked per byte by a range
  lookup of the byte times 2^(8 - allowed bits).

For the toy model's proof, the Merkle checks are 41,922 ops (52,326 compressions) and 2,907 root
checks. `python -m scripts.trxcheck` checks both chips on it on the host. The GPU test commits a small
synthetic commitment through `gpcs`'s own check routines: a plain tree with two-chunk leaves, and
a mixed-height tree with merged-unit leaves and an injected class. A changed leaf element and a
changed path sibling are both rejected.

## The algebra recorder and chip (milestone 3)

`alg.py` traces the verifier's field arithmetic during `trx.record`. `fe.fe(4)` and `fe.fe(8)` return
tuples that carry a node id, and every primitive (add, sub, neg, smul by a public scalar, mul, inv) is
an op. Comparisons of traced values (`==`, `!=`, and `np.array_equal` on extension arrays) become
assertions. Values enter as sources:

- **Messages and challenges**: `F.c` of a numpy view of a sent or recorded message, or of a challenge
  array, is traced to its elements by pointer arithmetic.
- **Array code**: the verifier's array routines (CPUOps, `field.Ext`, `index_add_`, a few helpers such
  as `gpcs._acc_leaves`, `llm.group_sum`, `llm.scatter_cols`, `fe.canon`) run unchanged; a shadow
  recomputes each result with traced ops and registers the result array with the nodes of its values.
  Views of a registered result resolve to its nodes; `np.array`, `np.concatenate` and similar copies,
  and `torch.Tensor.to`, carry the registration over. Values with no provenance are linked by value
  only to sources and registered results, never to internal temporaries.
- **Query positions**: BaseFold's query checks (`gpcs._fold_checks`) index by the query positions.
  During recording they run as `fold_checks_traced`: positions are tracked symbolically, window
  offsets select by query bits, and twiddles and domain points are products over the bits (both are
  multiplicative over the bits of the index), so the trace has the same shape for every proof.
- **Statement**: the token and target values enter as bits (public inputs). The vocabulary
  indicators (`mlepub.vocab_indicator`, now also used for the embedding check's token one-hot) run as
  `vocab_indicator_traced`, with no branch on the statement.

Two checks guard the recording. The audit counts every random-looking value that enters an op
without provenance, by call site. The structure comparison records two proofs and requires the same
op DAG, assertions, Merkle DAG and draws: two proofs of different statements, and two proofs of one
statement with different salts, differ only in public-input bytes of the transcript (the statement
hashes, the salt). A mutation test tampers message elements: every tamper the verifier rejects must
fail an assertion or a Merkle root of the recorded circuit, evaluated with re-derived challenges.

`algchip` proves the DAG: node values in a memory `(VAL, node, half, 4 limbs)`, one domain per op type
(linear, F4 and F8 products, base times F8, inverses, sources, assertions), message elements read from
the canonical-byte gadgets of the transcript and Merkle chips, challenge coordinates relayed from the
transcript chip, query bits from the Merkle chip's query rows, statement bits as public columns.

For the toy model: 1.81M algebra ops (292K F4 and 9.4K F8 products, 307K base-times-F8 products from
the leaf combinations), 2,403 assertions. `python -m scripts.trxcheck` checks all three chips on a saved
proof on the host; `tests/test_algchip.py` proves a small recorded protocol on the GPU.

## Milestones

1. **Transcript chip**: absorb blocks, chaining of compressions, output compressions, the byte/word
   chip and the challenge chip. Test: for a real proof, layer 1 recomputes every challenge from the
   messages.
2. **Merkle chip**: leaf hashing (chunks and chaining), paths and mixed-height injections against the
   caps. Test: every query opening of a real proof.
3. **F4/F8 chips and the recorder**: the algebra of the verifier. Test: a 1-layer main proof's full
   verifier as one layer-1 instance.
4. **Layer-1 prover** at 64 layers: cost and proof size against the estimate above.
5. **Poseidon2 commitment and transcript** for layers 2 and up, and the outer-layer loop.
6. **Zero knowledge** for the outer layers: hiding commitments and masked sumcheck and GKR messages.
