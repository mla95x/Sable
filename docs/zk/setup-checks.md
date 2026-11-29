# Setup- and verifier-time checks of the recursion circuits

The soundness argument of the recursion takes several properties of the recorded circuits as hypotheses.
The setup checks them before it makes a verification key, and the verifiers repeat the checks that are
cheap. A circuit that fails a check gets no key. None of the checks adds a constraint, a message or a
challenge: proofs and keys are the same functions of the circuit with or without them.

| check | property | where |
|---|---|---|
| writer and read-count check (`writers.check`) | hypothesis (H5) of the paper: one live writer per memory identifier, fewer than `p` reads per identifier, fewer than `p` lookups per table tag | `layer.setup`, `zkl.setup` |
| identifier no-wrap bounds | every identifier is the integer the recorder allocated | `algchip.APlan`, `p2chip.Plan`, at recording |
| LogUp tuple bound | the LogUp row of the budget: `D <= 2^33.48` (layers 1, 2), `D < 2^26` (final layer) | `layer.setup`, `layer.verify`, `zkl.setup`, `zkl.verify` |
| commitment layout GP1-GP4 | the properties of `gpcs` that commitment soundness relies on for mixed-length openings | `layer.setup`, `GPCS` prover and verifier, `zkl.check_shape` |

`p = 2^31 - 2^24 + 1` (KoalaBear) throughout; `Fq` is its degree-4 extension.

## 1. Hypothesis (H5): writers and read counts

### Statement

Each recursion layer (layer 1, layer 2 and the zero-knowledge final layer) checks one LogUp identity over all
its lookups. The paper's lemma on LogUp tuples (`lem:logup-tuple`) concludes, from that identity holding,
that every read of a memory identifier returns the value its writer wrote and that every table lookup is a
row of its table, under these hypotheses:

- (a) memories: tuples `(tag, id, v)`. Each `(tag, id)` is written by at most one row whose numerator is not
  forced to zero; the identifier of that row is a fixed column; its multiplicity may be fixed or committed;
  reads have numerators in `{0, 1}`; each identifier is read fewer than `p` times.
- (b) tables: fewer than `p` lookups with numerator 1 into fixed tables with arbitrary multiplicities, under
  tags that no memory uses.

(H5) states these for the recorded circuits of layers 1 and 2 and of the final layer.

### Threat model

A malicious prover knows the circuit and chooses every committed column, multiplicities included.

- Two live writers of one `(tag, id)` would let the prover split the identifier's reads between them, write
  the honest value in one and any value in the other: a read returns the second value, every constraint
  holds and the identity balances.
- `p` reads of one tuple contribute `p / (alpha - t) = 0`: `p` reads of a tuple nobody writes (or a read count
  that differs from the writer's multiplicity by a multiple of `p`) balance.
- `p` lookups of one tuple that is not a table row likewise vanish.

All three are refused at setup, before the verification key is computed.

### Where

`zk/recur/writers.py`, `check(doms, stmt)`, runs first in `layer.setup(doms, stmt=...)` (layer 1 and every
outer layer) and in `zkl.setup(doms, spec=...)` (the final layer, with `stmt = spec`). The final layer proves
the domains with its own padding rows, on which every lookup is gated by its selector (`zkl.ZDom.sel`, paper
`lem:padding`): its LogUp terms are those of `doms` with numerators multiplied by a selector that is 1 on the
original rows and 0 on the padding, so checking `doms` checks the final layer's identity.

### Definitions

- Known column: a fixed column (role "public", not a statement column), or a statement column on the rows
  where its declaration says it does not depend on the statement (section 1.3).
- Read: a lookup without a numerator (numerator 1), or one whose numerator is 0 or 1 on every row for every
  satisfying witness: known values in `{0, 1}`, or a polynomial in at most 8 committed columns that each carry
  a Boolean constraint `c (w - w^2) = 0` (or a statement column declared Boolean) whose values over their cube
  are in `{0, 1}`. The `dynamic` flag does not make a lookup a read.
- Writer: every other lookup with a numerator.
- Live writer row: a writer row whose numerator is not forced to zero. With known columns substituted, its
  numerator is a nonzero constant, or has a monomial in committed columns that no constraint forces to zero
  on that row. A constraint that reduces on the row to `c w^k` with `c != 0` forces `w = 0`; this is iterated
  to a fixed point over the constraints that reach the numerator's columns.
- Memory tag: a tag in `ID_ARITY`; its identifier is the first `ID_ARITY[tag]` components after the tag,
  which must be known on the writer's live rows (fixed columns, constants, or statement columns declared
  layout).
- Table tag: a tag in `TABLE_TAGS`; every writer's tuple must be known, and no dynamic lookup may read it.
  `TABLE_TAGS` and `ID_ARITY` are disjoint (asserted).
- A read's live rows: the rows where its numerator is not forced to zero, by the same forcing analysis over the
  domain's read numerators at once (for example, p2perm's `(VAL, aid, x)` read with numerator `bit`, which
  `(1 - hassel) bit = 0` forces to zero off the Merkle rows); every row for a read without a numerator.
- Range tables: every live writer row of tag 7 (8) is `(v, 0, ...)` with `v < 2^7` (`2^8`) (`TABLE_RANGE`).
  Without this, a fixed tuple written under a table tag with a numerator outside `{0, 1}` would become a table
  row. The BLAKE3 XOR tables (tags 32 to 34) are not content-checked; nothing in the Poseidon2 pipeline reads
  them.

### Refusals (`WriterError`)

1. a writer whose tag is not a known column; a written tag in neither `ID_ARITY` nor `TABLE_TAGS`;
2. a table writer with a committed component; a range-table row outside its range; a table tag read by a
   dynamic lookup; a dynamic read whose tag is not known (when any memory or table is written);
3. a memory writer whose identifier components are not known on every live row;
4. two live writer rows of a memory tag with equal identifiers, in any domains of the layer;
5. a read whose tag is not a known column on some live row (it could read any tag);
6. a memory tag with an identifier that may be read `p` or more times (section 1.2);
7. a table tag with `p` or more live read rows.

| hypothesis of the lemma | established by |
|---|---|
| one live writer per `(tag, id)`, over all domains | refusal 4, with live rows as defined |
| writer identifiers are fixed columns | refusal 3 |
| reads have numerators in `{0, 1}` | the read classification: a lookup not shown to be a read is a writer, so it needs a known, unique identifier or is refused |
| fewer than `p` reads per identifier | refusals 5 and 6 |
| (b) fewer than `p` numerator-1 lookups into a table, tables under their own tags | refusal 7; disjoint tag sets; refusal 2 |
| identifiers are the integers the recorder allocated | the no-wrap bounds (section 2) |

### 1.2 Read counts

A read's numerator is in `{0, 1}`, so an identifier of tag `t` is read at most once per live read row of tag
`t`, over every domain of the identity. Per tag `t`:

1. `R_t` = the number of live read rows of tag `t`. If `R_t < p` the tag passes, and the bound `R_t` is logged.
2. Otherwise, if `t` is a memory tag: the exact largest number of live read rows that name one known
   identifier, plus `U_t`, the live read rows of tag `t` whose identifier is not known on that row (each can
   name any identifier). Refused if that sum is at least `p`. Logged as exact.
3. Otherwise (a table tag, or a tag without declared arity): refused.

`ZK_FANOUT_EXACT=1` computes the exact count of step 2 for every memory tag (logging only). The writer side
needs no bound: a writer's multiplicity is a field element, and the lemma needs only the read count below `p`.
In addition, `algchip.APlan` asserts that every node half's read count, computed in int64 before reduction,
is below `p`.

Table tags: lookups without a numerator count on every row, padding rows included (a padding row of the limb
or decomposition domain looks up `(RANGE8, 0)` or `(RANGE, 0)` and `(RANGE, 1)`). Distinct tags give distinct
tuples, so a per-tag count below `p` suffices. The check refuses per tag and logs the total over all table
tags.

### 1.3 Statement columns

Statement columns (the domains `p2pub`, `algsel`, `trxpub`, and `algsrc`'s `sv0..sv3`) are unknown to the
check unless declared. The check fails closed without a declaration: the honest layer 1 is then refused,
because `p2pub`'s identifier and multiplicity columns are statement columns. Declarations, per (domain,
column), use the unsplit domain's name for a piece `name#i`:

- `writers.Support(rows, values)`: the statement fills `rows` (values in `values`: `None` for any, `(0, 1)`
  for Boolean); every other row holds the same value for every statement. `Support()` declares a layout
  column.
- an array (an outer layer's or the final layer's spec): known on every row, the same for every proof of the
  shape; the final key binds it through `zkl.structure()`. Arrays are refused for `algsel` and `algsrc`
  (`ARRAY_REFUSED`), whose columns are statement data in every layer that has them.
- `(rows, k)` (the spec's public-input map, `algchip.pub_map`): the statement fills `rows`.

`writers._spec_agrees` refuses a domain whose declared statement column differs from the key-bound spec
(array: equal values; `(rows, k)`: zero off the rows), so the values the check reads are those the verifier
uses.

Layer 1's declaration is `stmtmap.StatementMap.support()`:

| column | declaration | reason |
|---|---|---|
| p2pub v | Support(rows below the number of label elements read) | the label's elements |
| p2pub cid, mult | layout | compact identifiers and read counts from the plan |
| algsrc sv0..sv3 | Support(statement-bit rows of limb j, (0, 1)) | statement bits |
| algsel n, h, na, ra | layout | from the plan |
| algsel alpha | Support(sacc rows, (0, 1)) | the keep flags |
| algsel mult | Support(sacc rows) | reads and block ends |
| algsel nb | Support(sacc rows and pick rows) | operand nodes, from the statement's sort |
| algsel rb | Support(pick rows, (0, 1)) | a pick row reads when its block is non-empty |

The declaration is trusted and tested: `tests/test_k8_qwen.py` compares it with `StatementMap.columns()` over
random statements, and catches wrong declarations.

### 1.4 Kept keys

`scripts/outer_cached._setup` stores `(code id, key, writer-check digest)` for each kept layer key;
`layer.setup` clears `writers.LAST` before its check, `_setup` asserts that this setup's check set it, and a
kept key without a digest is refused. A layer-1 checkpoint (`layer1.pkl`) records the code identity and the
check's digest and is refused without them. The final layer's per-client keys are covered by
[final-layer-kept-check.md](final-layer-kept-check.md). `layer.setup(writer_check=False)` is a keyword used
only by three tests of the BLAKE3 layer-1 path, which the Poseidon2 pipeline does not use; no environment
setting skips the check.

## 2. Tags of the Poseidon2 pipeline and identifier no-wrap bounds

Every layer uses `p2chip` and `algchip`. Memory tags, with the no-wrap bound that keeps every identifier
component an integer below `p`:

| tag | memory | arity | writers (numerator) | identifier components | no-wrap bound (asserted in) |
|---|---|---|---|---|---|
| 90 | p2chip VAL | 1 | p2perm last segment `16 tid + j` (fixed); p2const, p2pub, p2elem, p2words, p2limb `cid` (fixed) | compact id: `16 t + j` for permutation outputs, `16 N + i` for other values | `16 * 2^n_perm < p` and `16 N + |other| < p` (p2chip.Plan) |
| 94 | p2chip MID | 2 | p2perm segments `k < S - 1`: `(tid, 16 k + j)` | `tid < 2^n_perm`; `16 k + j < 16 S` | `16 * 2^n_perm < p` (p2chip.Plan) |
| 93 | p2chip CAPW | 2 | p2words `(msg, j)`, committed multiplicity, forced to zero on padding by `(1 - live) cm = 0` | message index, word index | both below `p` for every message-element id (p2chip.Plan) |
| 83 | MVAL | 2 | p2elem `(msg, k)` (fixed) | as CAPW | as CAPW |
| 74 | CHAL | 2 | p2chal `(draw, m)` | draw index, coordinate | draws and coordinates per draw below `p` (p2chip.Plan) |
| 79 | QBIT | 2 | p2dec `(qi, b)` (fixed) | query index `qi < Q`, bit `b < 48` | `Q < p` (p2chip.Plan) |
| 92 | p2chip QSH | 2 | p2dec `(qi, s)` (fixed) | `qi`, shift `s < nbits` | as QBIT |
| 82 | algchip VAL | 2 | alglin, algmul4, algmul8, algbmul, alginv, algsrc `(n, h)` (fixed); algsel `(n, h)` (a statement column: layout off the sacc rows, zero on padding) | node index `n < N_alg`, half `h < 2` | `N_alg < p` (algchip.APlan, also when a plan is loaded into domains) |
| 84 | algchip CHALV | 2 | relay `(draw, m)` (fixed) | draw index, coordinate | as CHAL |

Table tags: 7 (RANGE, 7-bit) and 8 (RANGE8, 8-bit), written by p2table with committed multiplicities (rows
384 to 511 repeat `(7, 0)`, which lemma part (b) allows), and read without numerators by p2limb (two per 16-bit
limb) and p2dec (four per row).

Reads whose identifier is not known: p2root's `(CAPW, msg, 8 e + j)` with `e` committed (the entry the query
selects, pinned by its QSH read), counted in `U_93`.

The bounds are asserted where the identifiers are allocated, because the check sees the columns after
reduction mod `p`, where an aliased identifier is indistinguishable from an honest one. The assertions run
when the plans are built, for layer 1 (`layer1_cached record`) and for the outer and final layers
(`outer.build`); `algchip.domains` repeats the node bound when a plan's domains are built. Plans and
preparations loaded from a cache are covered because `codeid` binds every cache to the code that built it.
The assertions raise `ValueError`, so `python -O` keeps them.

Magnitudes at the largest Qwen shape (Qwen3-32B 1 x 16K: 6.4e8 algebra operations, 2.0e7 Poseidon2
permutations): `N_alg = 6.4e8 < p = 2.13e9` (margin 3.3x); `16 * 2^n_perm = 16 * 2^25 = 5.4e8 < p` (margin
4.0x). A recording at or above `p` nodes is refused.

## 3. LogUp tuple bound

### Statement

The budget charges each layer's single LogUp identity `2D/|Fq|` after a proof of work, where `D` bounds the
identity's distinct tuples. For layers 1 and 2 the bound is `D <= 2^33.48`: with 14-bit grinding the row is
`2D/|Fq| * (127*2^10 + 1)/p <= 2^-103.4`. For the final layer it is `D < 2^26`: with 14 bits the row is
110.9 bits.

### Constants and checks (`LogUpBoundError`)

| where | what |
|---|---|
| `zk/recur/layer.py` constants | `LOG2_FQ = 4 log2 p` (exact); `LOGUP_TARGET = 103.4`; `LOGUP_D_MAX = floor(2^33.48) = 11,980,756,866`. An import-time check confirms that the row at `LOGUP_D_MAX` with 14 bits is 103.47 bits, at least the target. |
| `layer.logup_terms` | `D` = the sum over domains of `len(lookups) * K * 2^n`, including table sides, dynamic lookups, padding rows and every split piece. Each slot is one term, so `D` bounds the identity's distinct tuples. |
| `layer.check_logup` | refuses `D > LOGUP_D_MAX`, or fewer bits than `LOGUP_TARGET` at the configured `LOGUP_GRIND` (bits = `log2|Fq| - 1 - log2 D + pow_bits(g)`, with `pow_bits(g) = -log2(ceil(p/2^g)/p)`); logs one `[logup]` line with `D` |
| `layer.setup` | runs `check_logup` first, on every setup |
| `layer.verify` | runs `check_logup` on the verifier's domains before reading any message (integer Python outside the recorded trace) |
| `scripts/outer_cached._setup` | runs `layer.check_shape` before it reuses a kept layer key |
| `zk/recur/zkl.py` (`LOGUP_D_BOUND = 2^26`, `LOGUP_TARGET = 110.9`, `logup_slots`, `check_shape`) | `D` = the sum of `len(lookups) * 2^n` over the domains in zero-knowledge form (extended sizes, so padding is counted); refuses `D >= 2^26` or fewer than 110.9 bits; runs in `zkl.setup` on every setup and in `zkl.verify` before any message |

No wrap: `D` is an exact Python integer; `log2` is applied to `max(D, 1)`; `pow_bits` uses the exact count of
elements whose `g` low bits are zero, `ceil(p/2^g) = 127*2^(24-g) + 1`. At `D = 2^33.48` the row is 103.475
bits; at `2^26 - 1` with 14 bits it is 110.95 bits.

## 4. Commitment layout GP1-GP4 (`gpcs.GPCSError`)

Commitment soundness for mixed-length openings (the paper's `lem:pcs-ud` and its appendix on mixed lengths)
relies on four properties of `zk/gpcs.py`:

- GP1: per-class coefficients `alpha` are drawn after commitment and values; per-unit weights `kappa` are drawn
  after every unit is opened, all before the first fold.
- GP2: the class words and the claim `V` are fixed when BaseFold starts; every class enters at `L_c <= L_f`
  (`c >= 5`).
- GP3: at an oracle level the verifier compares before adding; at `L_f` it adds, then compares with
  `Enc(M_f)`.
- GP4: oracles sit at the even levels below `L_f`, `M_f` comes after the last, and `L_f >= 2` in every layer.

| property | check | where |
|---|---|---|
| GP4 (`L_f >= 2`), GP2 (`c >= FLOG`, so `L_c <= L_f`) | `gpcs.check_layout(classes)` | `layer.setup` over every unit of the proof; `GPCS.finish`, prover and verifier, before any message; `zkl.check_shape` for `zkpcs` (main opening and Libra opening) |
| GP1 | an opening needs its set's caps sent, happens once per unit and before `finish`; a second commit of a sent set is refused; a segment is closed once, after its units are opened; `finish` needs every unit opened and every segment closed; one weight per opened class | `GPCS.commit`, `commit_caps`, `open`, `segment`, `finish` |
| GP2 (fixed when BaseFold starts) | a flag set at the start of `finish`: a later commit, opening, segment or second `finish` is refused | `GPCS._not_final` |
| GP2-GP4 plan | `check_fold_plan`: `FL = NV - FLOG >= 2`; oracles at exactly the even levels below `FL`; each class entered once at `NV - c` in `[start, FL]`; `len(chal) == FL` and one oracle per level | `GPCS._basefold`, `gpcs._fold_checks`, `zkpcs.PCS._basefold` (defensive: the plan is computed by the same formulas) |
| GP3 | code order in `_fold_checks` (compare before inject), with the runtime precondition that no oracle sits at `L_f` and every class has entered by `L_f` | `_fold_checks` |

Every check reads only Python integers, sets and dictionary keys (shapes, lookup counts, unit names, classes),
raises before the transcript is touched at its call site and reads no device value.

## 5. Why proofs and keys are unchanged by the checks

The checks read domain structure and column data and either raise or return; they write nothing to any domain,
transcript or key, and they do not reorder any transcript call. The recorded verifier (layer 2 tracing
`layer.verify`) sees no new field operation, since `check_logup` is integer Python. The no-wrap assertions
refuse recordings and change no plan value. `StatementMap.support()` is not called on the proof path.

## 6. Tests

| test | what |
|---|---|
| `tests/test_k8_qwen.py` | forgeries with a balancing witness (two live writers, unread identifiers, wrong range-table rows, statement-column declarations), each refused by `writers.check` and by `layer.setup` / `zkl.setup` before the key; kept-key and checkpoint cases; the layer-1 declaration against random statements |
| `tests/test_fanout.py` | read-count paths with the limit lowered (`p` reads of one identifier, spread reads, unknown identifiers, tagless and mixed-tag reads, a table tag looked up `p` times); random instances whose bounds and exact counts equal direct counts |
| `tests/test_k8_wfast.py` | the parallel check against the sequential reference (`writers_ref.py`) on random instances |
| `tests/test_setup_asserts.py` | LogUp bound: refusals just above `LOGUP_D_MAX` and acceptance at it, refusal of 13-bit grinding, the final layer's bound at `2^26`, the kept-key path, and both verifiers refusing before reading a message; GP1-GP4: small layers, wrong classes, corrupted fold plans, and verifier-side misuse (open before commit, second open, finish with an unopened unit, commit or open after finish, second commit, a segment closed twice) |
| `tests/test_zkl_kept.py` | the final layer's kept check and the spec-agreement guard |

Controls run the forgeries against code without the checks and confirm that each forgery is accepted there.
The writer and read-count check ran at all twelve measured configurations, with layer-1 and layer-2 proofs
byte-identical to those made without it (`results/zk-campaigns/q18/`).
