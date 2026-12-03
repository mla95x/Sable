# Setup checks of the released code at all twelve configurations

For each of the twelve Qwen configurations (three models; 1x4K, 2x4K, 4x4K and 1x16K tokens), the layer-1 record, the
layer-1 preparation (which makes the layer-1 verification key and runs the setup checks of the LogUp allocation
hypotheses) and one pipeline run (layer 1, layer 2 and the per-client final layer, which run the same checks at their
setups) were made from the main proofs of the measurement campaign (q16). Six configurations ran on the one-GPU machine
and six on the eight-GPU machine.

Each run compares the structure fingerprint of the record, the layer-1 transcript digest and the layer-1 and layer-2
proof hashes with those of q16, and refuses on a difference; every comparison was equal and every check passed.

- progress: the per-step log (record, prep, run; the `[writers]` lines with the check's counts and time; hash comparisons)
- glm/progress: the same for the six configurations of the eight-GPU machine
- h5_summary.txt: per configuration, the writer identifiers, the largest read bound (as a share of p), table lookups,
  check times and proof hashes, made by bin/h5_summary.py
- bin/: the job scripts
