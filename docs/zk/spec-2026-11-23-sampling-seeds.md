# Design sketch and soundness review (2026-11-23): per-sequence sampling seeds for per-client proofs

Status: design only. User decision 2026-11-23: the per-client proofs cover greedy decoding (theta = 0) for this
revision; this note is the extension path the paper names. Nothing here is implemented.

## Why sampling is excluded today

The main statement derives one sampling seed for the whole batch (Sable Def. 3.4): r = H(seed | n_c | C_W | H(x) | policy)
with H(x) over all B prompts, and the per-token uniforms u = prf_u(r) by SHA-256. Two consequences:

1. A client cannot recompute r: it does not know the other prompts. It cannot tell whether its tokens were sampled with
   the promised randomness.
2. Layer 1 cannot prove the derivation: u has no source in the recorded verifier (no traced SHA-256), so a record would
   hold the recorded proof's u as constants (audit 2026-11-23, F2; the record now refuses theta > 0).

## Proposal

Per sequence b:

- The client sends a fresh nonce n_b (32 bytes) with its request.
- seed_b = P2(SEED_TAG | C_W | h_circ | policy | pc_b | n_b), where pc_b is the Poseidon2 sponge of sequence b's prompt
  tokens (the first S - ngen + 1 of x_b) and P2 the capacity-8 Poseidon2 sponge of the transcript.
- u_{b,t} = P2(PRF_TAG | seed_b | t) for the t-th generated token, mapped to the sampling gadget's uniform by the
  existing conversion (mdl.prf_u's output format).
- sqc_b = P2(SEQ_TAG | x_b | y_b | n_b): the sequence commitment also binds the nonce.

The main statement carries (n_b) for every sequence in place of the batch n_c; the main verifier recomputes seed_b and
u_{b,t} natively with Poseidon2 (cheap: B (1 + ngen) sponge calls).

## In the recursion

- Layer 1: the recorded verifier computes seed_b and u_{b,t} with the transcript's Poseidon2 sponge on statement sources
  (pc_b from the token arrays, n_b from the label), so u has provenance: its derivation is permutation rows of the
  Poseidon2 chip, and the sampling gadget's comparison of u with the cumulative distribution is an assertion between
  traced values. The record's cross-proof fingerprint check must hold across two main proofs with different nonces.
- Layer 2: n_b enters the in-circuit sqc_b like the tokens (statement data, private past layer 1).
- Final layer and client: unchanged in form; the client recomputes sqc_b with its own nonce.

## Soundness review

Claim: if the client's nonce n_b is uniform and unknown to the server before the request, the server cannot choose u_b.

- u_b is a function of (C_W, h_circ, policy, prompt_b, n_b), all fixed by the client's request and the published model;
  the server supplies none of its inputs, so there is nothing to grind (unlike a seed that mixes server-chosen values).
- Binding: the client checks sqc_b, which binds n_b and its tokens (collision resistance of the capacity-8 sponge,
  Q^2 2^-247); layer 2 recomputes sqc_b from the statement in-circuit, and layer 1 derives u_b from the same statement,
  so the u the main proof used is the u of the client's nonce (faithful circuits, ass:faithful).
- Distribution: modeling the permutation as ideal, u_{b,t} are independent uniform (sponge indifferentiability on the
  prefix-free encoding with distinct tags), so the sampled y_b is distributed as honest sampling with that randomness.
- Other sequences: seed_b does not depend on them, so batching leaves each client's guarantee unchanged; the batch
  independence lemma extends to sampling with per-sequence seeds.
- Privacy: n_b is inside sqc_b, which is not hiding (as today); a client that forwards its proof reveals nothing new.
- What it does not give: protection against a server that refuses or delays a request, or that reruns sampling with
  the same nonce and returns a chosen one of several outputs (the output is a deterministic function of the nonce, so
  re-running gives the same y: no choice exists).

## Costs and changes

- Main proof statement and verifier change (new main proofs, records and preparations for every shape): batch with the
  next protocol change.
- Prover cost: B (1 + ngen) sponge evaluations per proof in the main proof (negligible), the same number of recorded
  permutations in layer 1 (about 70 per sequence at ngen = 16).
- Evaluation: theta > 0 runs at every shape, and the cross-proof check with two nonces.
