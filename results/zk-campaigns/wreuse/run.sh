#!/bin/bash
# 2026-11-28: decode reuse (scripts/bench_e2e.py BENCH_DECODE_CACHE) at 1x4K of each model: proof bytes with and without
# reuse. Per model: (1) Poseidon2, fresh decode (writes the cache), saved: must equal q16's main proof chains/<t>.proof;
# (2) BLAKE3 reusing the cached decode, saved; (3) BLAKE3 with a fresh decode, saved: (2) and (3) byte-identical.
W=/home/moonmath/zkbench/wreuse; FO=/home/moonmath/zkbench/fo; Q=/home/moonmath/zkbench/q16
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/home/moonmath/.cache/huggingface/hub SABLE_DATA=/home/moonmath/.cache/huggingface TMPDIR=$W/tmp
mkdir -p $W/tmp $W/logs; cd /home/moonmath/Sable-gpubuild
h() { sha256sum < $1 | cut -c1-16; }
for m in q25 a3b q3; do
  case $m in
    q25) export SABLE_ARCH=Qwen/Qwen2.5-32B-Instruct SABLE_FO_MODEL=$FO/llm_sumcheck_qwen32b_FO.pt;;
    a3b) export SABLE_ARCH=Qwen/Qwen3-30B-A3B SABLE_FO_MODEL=$FO/sable_qwen3_30b_a3b_FO_qks.pt;;
    q3)  export SABLE_ARCH=Qwen/Qwen3-32B SABLE_FO_MODEL=$FO/sable_qwen3_32b_FO_qks.pt;;
  esac
  g=1; t=${m}_1x4096; D=$W/dec_$m; rm -rf $D
  ZK_HASH=poseidon2 ZK_GRAPH=$g BENCH_OUT=$W/bench.jsonl BENCH_SAVE=$W/${t}_p2 BENCH_DECODE_CACHE=$D python -m scripts.bench_e2e 1 4096 wiki:0:0:verify > $W/logs/${t}_p2.log 2>&1 || { echo "$t p2 FAILED" >> $W/progress; continue; }
  ZK_HASH=blake3 ZK_GRAPH=$g BENCH_OUT=$W/bench.jsonl BENCH_SAVE=$W/${t}_b3reuse BENCH_DECODE_CACHE=$D python -m scripts.bench_e2e 1 4096 wiki:0:0:verify > $W/logs/${t}_b3reuse.log 2>&1 || { echo "$t b3 reuse FAILED" >> $W/progress; continue; }
  ZK_HASH=blake3 ZK_GRAPH=$g BENCH_OUT=$W/bench.jsonl BENCH_SAVE=$W/${t}_b3fresh python -m scripts.bench_e2e 1 4096 wiki:0:0:verify > $W/logs/${t}_b3fresh.log 2>&1 || { echo "$t b3 fresh FAILED" >> $W/progress; continue; }
  r=$(grep -c "decode reused" $W/logs/${t}_b3reuse.log)
  echo "$(date '+%F %T') $t p2 $(h $W/${t}_p2.proof) q16 $(h $Q/chains/$t.proof) | b3 reuse $(h $W/${t}_b3reuse.proof) (reused: $r) fresh $(h $W/${t}_b3fresh.proof) | decode $(grep -h 'decode [0-9]*s' $W/logs/${t}_p2.log | awk '{print $NF}')" >> $W/progress
done
echo "== done $(date '+%F %T')" >> $W/progress
