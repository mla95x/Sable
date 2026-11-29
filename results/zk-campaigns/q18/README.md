# q18: (H5) setup checks at every Qwen pair (2026-11-29)

User decision 2026-11-29 (option 1): port GLM's setup-time checks (K8 writer uniqueness, read counts and table lookups
below p) to the Qwen pipeline (branch k8-qwen, worktree /home/moonmath/Sable-k8; spec docs/spec-2026-11-29-k8-qwen.md)
and run them at all 12 measured pairs. Per pair: record (layer 1), prep (makes the layer-1 key: the checks run and log
"[writers]"), run_a (records layers 2 and the final layer, makes their keys with the checks, one pipeline run, every
client verified); the layer-1 digest and the layer-1/layer-2 proof hashes must equal q16 run 2 (byte identity), else
the job fails and the pair's data are kept. Scheduler: q17's (bin/sched.py) without timed runs or accuracy jobs; pairs
in order with Qwen3-32B 16K first (the check's memory risk, spec section 8); hold_gpu in sched.conf while q17's
accuracy jobs or the k8-qwen GPU tests use the GPU. Summary: h5_summary.txt (grep of the progress lines).
