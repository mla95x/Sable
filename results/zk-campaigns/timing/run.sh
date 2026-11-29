#!/bin/bash
# 2026-11-28 (plan item b): re-run the two main-proof timing outliers of q16 with per-proof system statistics
# (bench_e2e BENCH_SYS=1): q25 2x4K (run 1 181.1 s vs 172.2 / 172.0) and a3b 16K (run 2 ~6% slower, host peak 125 GiB).
W=/home/moonmath/zkbench/timing; FO=/home/moonmath/zkbench/fo
until grep -q "== done" /home/moonmath/zkbench/wreuse/progress 2>/dev/null; do sleep 60; done
cd /home/moonmath/Sable-recfast   # bench_e2e with BENCH_SYS is committed there (74ab90a); nothing is committed by this run
echo "$(date '+%F %T') start, code $(git rev-parse --short HEAD), $(git status --porcelain zk scripts | wc -l) uncommitted" >> $W/progress
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/home/moonmath/.cache/huggingface/hub SABLE_DATA=/home/moonmath/.cache/huggingface TMPDIR=$W/tmp ZK_HASH=poseidon2
mkdir -p $W/tmp $W/logs
for spec in "q25 2 4096" "a3b 1 16384"; do
  set -- $spec
  case $1 in
    q25) export SABLE_ARCH=Qwen/Qwen2.5-32B-Instruct SABLE_FO_MODEL=$FO/llm_sumcheck_qwen32b_FO.pt;;
    a3b) export SABLE_ARCH=Qwen/Qwen3-30B-A3B SABLE_FO_MODEL=$FO/sable_qwen3_30b_a3b_FO_qks.pt;;
  esac
  t=$1_$2x$3
  /usr/bin/time -v env ZK_GRAPH=1 BENCH_SYS=1 BENCH_OUT=$W/bench.jsonl python -m scripts.bench_e2e $2 $3 wiki:0:3 > $W/logs/$t.log 2>&1
  echo "$(date '+%F %T') $t exit $?" >> $W/progress
done
echo "== done $(date '+%F %T')" >> $W/progress
