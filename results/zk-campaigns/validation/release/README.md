# Release-code validation runs

With the released Qwen recursion code: Qwen3-32B 1x16K (record, preparation and run: structure fingerprint, layer-1
digest and layer-1/2 proof hashes equal to the measured runs; the LogUp slot count D of every setup logged, layer 1
2^33.477 against the bound 2^33.48), and the key-independence test at Qwen3-32B 4x4K (records, preparations and runs
from a WikiText-2 and a random-token main proof, a cross run of the WikiText-2 proof with the random-token keys and
preparations; equal key files, equal key digests for all four clients, cross-run proofs equal to the measured runs, all
verified). progress is the step log; run.sh the driver; vk_*.txt the key-file hashes.
