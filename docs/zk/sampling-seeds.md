# Sampling and the per-client proofs

## Scope

The per-client proofs cover greedy decoding (temperature `theta = 0`). Recording layer 1 from a main proof
with `theta > 0` is refused (`scripts/layer1_cached.py`: "layer 1 records greedy proofs only"). The main
proof itself supports sampling, as in Sable.

## Why sampling is outside the per-client proofs

The main statement derives one sampling seed for the whole batch (Sable, Definition 3.4):

    r = H(seed | n_c | C_W | H(x) | policy)

where `H(x)` covers all B prompts, and the per-token uniforms are `u = prf_u(r)`, computed with SHA-256.
Two consequences follow.

1. A client cannot recompute `r`, because it does not know the other prompts, so it cannot tell whether its
   tokens were sampled with the promised randomness.
2. Layer 1 cannot prove the derivation: `u` is computed outside the transcript, and the recorded verifier
   traces no SHA-256. A record would hold the recorded proof's `u` as constants, which would make the
   layer-1 circuit specific to one proof. The refusal above prevents this.

## Extension

A per-sequence seed derived inside the recursion from a client nonce, with the per-token uniforms computed by
the transcript's Poseidon2 sponge, removes both obstacles; the paper names this extension. It changes
the main statement and the main verifier and is not implemented in this release.
