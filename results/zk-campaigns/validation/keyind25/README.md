# Key independence at Qwen2.5-32B 1x4K (released code)

With the release tree (Qwen code id ce356e458ac148f2): layer 1, layer 2 and the final layer recorded, prepared and run
from the WikiText-2 main proof (W) and, separately, from a main proof on uniformly random tokens (R), then a cross run
that proves W with the keys and preparations recorded from R. Results (progress): both records have structure
fingerprint 5e1389fe2a2b2b51; the layer-1 and outer key files are byte-identical (vk_*.txt) and the client's key digest
is the same (75e9645d05de5bb2...) for W, R and the cross run; the cross run's layer-1 and layer-2 proofs equal the
measured ones (c233331bf0a5785e..., 0128d16c55be320c...); every final proof verified. With the key-independence runs at
Qwen3-30B-A3B 1x4K (../keyind) and Qwen3-32B 4x4K (../release) this covers one configuration per model.

b3tests.log: the BLAKE3-transcript tests (tests/test_layer1_host, tests/test_query_levels and their GLM copies), which
need ZK_HASH=blake3, all pass (12 checks).
