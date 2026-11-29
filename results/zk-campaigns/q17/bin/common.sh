#!/bin/bash
# q17 shared environment and helpers (sourced by job.sh). Environment as zkbench/q16/queue.sh.
Q=/home/moonmath/zkbench/q17; E=$Q/e2e; L=$Q/logs; GB=/home/moonmath/Sable-gpubuild
F=/home/moonmath/zkbench/q16/chains; FO=/home/moonmath/zkbench/fo; Q16=/home/moonmath/zkbench/q16
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/home/moonmath/.cache/huggingface/hub SABLE_DATA=/home/moonmath/.cache/huggingface
export ZK_HASH=poseidon2 TMPDIR=$Q/tmp
mkdir -p $TMPDIR $L $E/cache $E/prep $E/outprep $E/store $E/runs $E/logs $E/traces
cd $GB

prog() { echo "$(date '+%F %T') $*" >> $Q/progress; }
model() {
  case $1 in
    q25) export SABLE_ARCH=Qwen/Qwen2.5-32B-Instruct SABLE_FO_MODEL=$FO/llm_sumcheck_qwen32b_FO.pt;;
    q3)  export SABLE_ARCH=Qwen/Qwen3-32B SABLE_FO_MODEL=$FO/sable_qwen3_32b_FO_qks.pt;;
    a3b) export SABLE_ARCH=Qwen/Qwen3-30B-A3B SABLE_FO_MODEL=$FO/sable_qwen3_30b_a3b_FO_qks.pt;;
    *) echo "unknown model $1"; exit 9;;
  esac
}
codeid() { python -c "from zk.recur import codeid; print(codeid.code_id())" 2>/dev/null; }
# the code identity at the campaign's first job (zk/ + the two pipeline scripts + ZK_* settings): every job checks it
check_code() {
  local c; c=$(codeid)
  [ -f $Q/CODEID ] || echo "$c $(git rev-parse --short HEAD)" > $Q/CODEID
  if [ "$c" != "$(awk '{print $1}' $Q/CODEID)" ]; then
    prog "CODE CHANGED: code id $c, campaign started with $(cat $Q/CODEID); job $JOB not run"; exit 2
  fi
}

memguard() {   # memguard PID LOG: kills the process tree if MemAvailable < 12 GiB (as q16's guard)
  local pid=$1 log=$2 a
  while kill -0 $pid 2>/dev/null; do
    a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$a" -lt 12 ]; then echo "GUARD: MemAvailable ${a} GiB, killing $pid $(date +%H:%M)" >> "$log"; pkill -P $pid; kill $pid; fi
    sleep 20
  done
}
plain() {      # plain LOG CMD...: /usr/bin/time -v, output to LOG, memory guard
  local log=$1; shift
  /usr/bin/time -v "$@" > "$log" 2>&1 &
  local pid=$!
  memguard $pid "$log" &
  local gp=$!
  wait $pid; local r=$?
  kill $gp 2>/dev/null; wait $gp 2>/dev/null
  return $r
}
traced() {     # traced BASE CMD...: BASE.log (the program's output, unchanged), BASE.ts.log (each line with its arrival
               # time), BASE.sample.tsv (1 s process-tree and system sampler), BASE.gpu.csv (nvidia-smi every 1 s)
  local b=$1; shift
  rm -f $b.log $b.ts.log $b.sample.tsv $b.gpu.csv
  /usr/bin/time -v "$@" > $b.log 2>&1 &
  local pid=$!
  tail -n +1 -F --pid=$pid $b.log 2>/dev/null | /usr/bin/python3 -u $Q/bin/tsfilter.py $b.ts.log &
  local tp=$!
  /usr/bin/python3 $Q/bin/sampler.py $pid $b.sample.tsv &
  local sp=$!
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 1000 \
    > $b.gpu.csv 2>/dev/null &
  local np=$!
  memguard $pid $b.log &
  local gp=$!
  wait $pid; local r=$?
  kill $np $gp 2>/dev/null
  wait $tp $sp 2>/dev/null
  return $r
}
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
