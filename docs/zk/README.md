# zk-Sable design notes

Specifications of the recursion and its soundness-relevant checks, as implemented in this release. They
accompany the zk-Sable paper, which gives the protocol, the soundness budget and the proofs.

| note | contents |
|---|---|
| [recursion-overview.md](recursion-overview.md) | the layers (main proof, layer 1, layer 2, zero-knowledge final layer), their hashes and public inputs, how layer 1's chips are recorded from the main verifier, the private statement, keys and per-shape preparation |
| [commitment-unique-decoding.md](commitment-unique-decoding.md) | both commitments in the unique-decoding regime: query counts, proofs of work, and how the parameters are bound into the transcripts |
| [head-binding.md](head-binding.md) | layer 2 asserts the head's `C_W` and `h_circ`, so a client's head names the model whose weights layer 1 pins |
| [assignment-pin.md](assignment-pin.md) | layer 1 pins the LogUp chunk assignment; the coverage check on absorbed messages |
| [setup-checks.md](setup-checks.md) | checks at setup and in the verifiers: one live writer and fewer than `p` reads per identifier (hypothesis H5), identifier no-wrap bounds, the LogUp tuple bound, the commitment layout properties GP1-GP4 |
| [final-layer-kept-check.md](final-layer-kept-check.md) | the final layer's writer check run once per key, with a record keyed by the key digest |
| [sampling-seeds.md](sampling-seeds.md) | why the per-client proofs cover greedy decoding |
| [tests.md](tests.md) | tests of the recorded circuits (faithful circuits): the pin, the coverage check, the malicious-prover harness, cross-statement records, and what they leave open |
| [glm-forks.md](glm-forks.md) | GLM-5.3-Flash proofs: forked transcripts, parameters and engineering details |

The measurement logs behind the paper's numbers are in [`results/zk-campaigns/`](../../results/zk-campaigns/).
