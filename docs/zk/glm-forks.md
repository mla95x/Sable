# GLM-5.3-Flash proofs: forked transcripts, parameters and engineering details

This note accompanies the zk-Sable paper (`paper-zk/sablezk.tex`). The paper keeps the forked-transcript
lemma (Appendix F, `lem:forks`) with its proof and the protocol description that the proof needs, and the
soundness parameters that the GLM bound uses (Section 11, "What changes"). This note holds the remaining
parameters and engineering details, moved from the paper's appendix on forked transcripts.

## Forked main transcript

- The main proof runs on eight processes, one per GPU, each of which commits and proves a contiguous range
  of layers.
- After the statement, a layout message lists the proof's parameters, which the verifier compares with its
  own.
- Rank 0 absorbs all caps in a fixed order, merges the LogUp multiplicities, checks a 12-bit proof of work
  and draws the LogUp challenges `(Z, beta)`.
- Every work unit then proves on its own fork of the transcript. The forks are `fin` (the head), `L_i`
  (layer `i`), `M_i` (the mixing group that layers `i` and `i + 1` share), `emb` (the embedding) and `tab`
  (the LogUp table side): 93 forks in all. A fork's sponge starts from the main state after `(Z, beta)` and
  the fork's label, and first absorbs the final states of the forks whose claims it opens.
- The main transcript then absorbs every fork's final state in a fixed order and runs the opening; the
  verifier is the one-GPU verifier.

## Layer 1

- Layer 1 is recorded by 16 workers in segments that a merge joins by position.
- It is proved on eight ranks, each on its own transcript fork after `(Z, beta)`, with one opening for all
  ranks; its label names the rank count.

## Lock-step alternative and its cost

The standard alternative to forks is a lock-step transcript, in which every active fork sends its message in
each global round and one transcript absorbs them in a fixed order. From the counted rounds (167,709 and
327,261) and a measured 326 microseconds per round, its prove phase would take at least about 1.8 times the
forked one at 1 x 4K and 1.5 times at the larger shapes, and it changes the proof format.

## Other parameters of the GLM proofs

- The commitments are those of the paper's Section 8 (unique-decoding regime, 177 queries at rate 1/2 and
  89 at rate 1/8, each after a 30-bit proof of work).
- A LogUp chunk of the main proof holds up to `2^31 - 2^25` lookups against a table of `2^27` rows
  (`D <= 2^31.07`), after the 12-bit proof of work.
- The verifier bounds each dynamic LogUp set (expert slots and top-k pools) by `2^31.5` lookups, every
  sumcheck's degree by `2^10` and its variables by 48.
- Layer 1 has `1.18 x 10^9` and `2.29 x 10^9` algebra operations and up to `1.7 x 10^11` cells, so the
  recursive layers grind 16 bits before their LogUp challenges; the setup of every layer counts `D` and
  refuses `D > 2^35.505`, and the verifier repeats the count.
- In the composition, the final layer (layer 4) is covered by the final layer's knowledge-soundness theorem
  (`thm:zkl-ks`).
- Layer 1 pins every absorbed element of the two byte messages the verifier reads into its structure, the
  LogUp chunk assignment and the layout message, so the faithful-circuit assumption (`ass:faithful`) holds
  for them; both are functions of what the key fixes.
- Every recursive layer's setup runs the check of hypothesis (H5) (paper, Section 8, "Checking (H5) at
  setup"). At 16K the largest read count of one identifier in layer 1 is 49.0% of `p` (the setup checks an
  upper bound, 92.2% of `p`).
- As for Qwen, the bound takes as given that the statement map's declaration describes its columns and that
  the verifier's domains of layers 1 to 3 have the prover's structure, which their keys do not bind (the
  final layer's key does).
