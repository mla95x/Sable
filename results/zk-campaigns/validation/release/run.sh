#!/bin/bash
# Takeover of the GLM machine's release-commit runs (addendum 25), resumable across reboots (done markers in $T/done/).
# GPU lane: a3b FP8 GSM8K -> 16K prep -> 16K run -> q3 FP8 GSM8K -> 4x4K preps, runs, cross run.
# CPU lane: 16K record (now) -> after the 16K run: 4x4K records W and R in parallel.
# Host memory: 16K record 162 GiB with the FP8 job (~3 GiB); 16K prep 165 and run ~185 alone; the two 4x4K records
# (93 GiB each) only with an FP8 job on the GPU; 4x4K preps (94) and runs one at a time.
T=<home>/zkbench/takeover; L=$T/progress; mkdir -p $T/done $T/logs $T/tmp
export PATH=<home>/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ZK_HASH=poseidon2 TMPDIR=$T/tmp
G=<home>/Sable-k8b; Q17=<home>/zkbench/q17
F16=<home>/zkbench/q16/chains/q3_1x16384; FW=<home>/zkbench/q16/chains/q3_4x4096; FR=<home>/zkbench/q16/main/q3_4x4096_rand
p() { echo "$(date '+%F %T') $*" >> $L; }
done_() { [ -e $T/done/$1 ]; }
mark() { touch $T/done/$1; }
# step NAME LOG CMD...: run once; on success mark; on failure log and return 1
step() { local n=$1 log=$2; shift 2; done_ $n && return 0; p "$n start"
  ( cd $G && /usr/bin/time -v "$@" ) > $T/logs/$log 2>&1; local rc=$?
  grep -h "\[logup\]\|LogUpBoundError\|GPCSError" $T/logs/$log | cut -c1-220 | sed "s/^/$n: /" | while read -r l; do p "$l"; done
  if grep -q "LogUpBoundError" $T/logs/$log; then p "$n: STOP: LogUpBoundError (bound not changed; waiting for the user)"; touch $T/STOP; return 1; fi
  p "$n exit $rc, wall $(grep 'Elapsed (wall' $T/logs/$log | awk '{print $NF}'), peak RSS $(grep 'Maximum resident' $T/logs/$log | awk '{printf "%.0f GiB", $NF/1048576}')"
  [ $rc = 0 ] && mark $n; return $rc; }
fp8() { local j=$1 tag=$2; done_ $j && return 0; grep -q "p2 $tag: RESULT" $Q17/progress && { mark $j; return 0; }
  local a=$(( $(ls $Q17/logs/$j.*.log 2>/dev/null | wc -l) + 1 )); p "$j start (attempt $a)"
  Q17_ATTEMPT=$a bash $Q17/bin/job.sh $j; local rc=$?; p "$j exit $rc"; [ $rc = 0 ] && mark $j; return $rc; }
cache() { for f in "$@"; do [ -f $f ] && dd if=$f of=/dev/null bs=64M status=none; done; }
codeok() { local c; c=$(cd $G && python -c "from zk.recur import codeid; print(codeid.code_id())" 2>/dev/null); [ "$c" = 20c722213957a306 ] || { p "STOP: code id $c, expected 20c722213957a306"; touch $T/STOP; exit 3; }; }
[ -e $T/STOP ] && { p "STOP present: not running"; exit 0; }
p "== start (boot or restart) commit $(git -C $G rev-parse --short HEAD)"; codeok

cpu_lane() {
  step r16_record r16_record.log python -m scripts.layer1_cached record $F16 $T/r16_cache.pkl || exit 1
  p "r16 record fingerprint $(grep -h 'structure fingerprint' $T/logs/r16_record.log | awk '{print $NF}') (expected 33b006060f8c0f33)"
  until done_ r16_run || [ -e $T/STOP ]; do sleep 60; done; [ -e $T/STOP ] && exit 1
  ( step kW_record kW_record.log python -m scripts.layer1_cached record $FW $T/kW_cache.pkl ) &
  ( step kR_record kR_record.log python -m scripts.layer1_cached record $FR $T/kR_cache.pkl ) &
  wait
  for k in kW kR; do p "$k record fingerprint $(grep -h 'structure fingerprint' $T/logs/${k}_record.log | awk '{print $NF}') (expected 1aa1b96dfb7d4d43)"; done
}
gpu_lane() {
  fp8 p2_a3b_gsm8k_fp8 "a3b gsm8k fp8" || exit 1
  until done_ r16_record || [ -e $T/STOP ]; do sleep 60; done; [ -e $T/STOP ] && exit 1
  cache $T/r16_cache.pkl $T/r16_cache.pkl.bufs
  step r16_prep r16_prep.log env ZK_L1GPU=1 ZK_L1PREP=$T/r16_prep python -m scripts.layer1_cached prove $F16 $T/r16_cache.pkl $T/r16_store || exit 1
  p "r16 l1digest $(grep -h 'layer-1 transcript sha256' $T/logs/r16_prep.log | tail -1 | awk '{print substr($NF,1,16)}') (expected 8b3a03b2909c8370)"; rm -rf $T/r16_store
  cache $T/r16_cache.pkl $T/r16_cache.pkl.bufs
  step r16_run r16_run.log env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$T/r16_prep ZK_OUTPREP=$T/r16_outprep ZK_L1STORE=$T/r16_store python -m scripts.outer_cached $F16 $T/r16_cache.pkl $T/runs/r16 3 zk || exit 1
  p "r16 layer1.proof $(sha256sum $T/runs/r16/layer1.proof | cut -c1-16) layer2.proof $(sha256sum $T/runs/r16/layer2.proof | cut -c1-16) (expected 1f1f52fb675eb00d, 206cb9463cb443fa); $(grep -h 'final verify' $T/logs/r16_run.log | head -1 | cut -c1-120)"
  rm -rf $T/r16_store $T/r16_outprep $T/r16_prep; rm -f $T/r16_cache.pkl.bufs   # free disk (the 16K data are large)
  fp8 p2_q3_gsm8k_fp8 "q3 gsm8k fp8" || exit 1
  until { done_ kW_record && done_ kR_record; } || [ -e $T/STOP ]; do sleep 60; done; [ -e $T/STOP ] && exit 1
  vkhash() { for d in prep outprep; do (cd $T/$1_$d && find . -name vk.pkl -exec sha256sum {} \; | sort -k2) > $T/vk_$1_$d.txt; done; }
  # random-token side first; its record cache is deleted after its run (disk: peak about 240 GB)
  c=$T/kR_cache.pkl; cache $c $c.bufs
  step kR_prep kR_prep.log env ZK_L1GPU=1 ZK_L1PREP=$T/kR_prep python -m scripts.layer1_cached prove $FR $c $T/kR_store || exit 1; rm -rf $T/kR_store
  step kR_run kR_run.log env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$T/kR_prep ZK_OUTPREP=$T/kR_outprep ZK_L1STORE=$T/kR_store python -m scripts.outer_cached $FR $c $T/runs/kR 3 zk || exit 1; rm -rf $T/kR_store
  vkhash kR; rm -f $T/kR_cache.pkl.bufs
  c=$T/kW_cache.pkl; cache $c $c.bufs
  step kW_prep kW_prep.log env ZK_L1GPU=1 ZK_L1PREP=$T/kW_prep python -m scripts.layer1_cached prove $FW $c $T/kW_store || exit 1; rm -rf $T/kW_store
  step kW_run kW_run.log env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$T/kW_prep ZK_OUTPREP=$T/kW_outprep ZK_L1STORE=$T/kW_store python -m scripts.outer_cached $FW $c $T/runs/kW 3 zk || exit 1; rm -rf $T/kW_store
  vkhash kW; rm -rf $T/kW_prep $T/kW_outprep
  step kX_run kX_run.log env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$T/kR_prep ZK_OUTPREP=$T/kR_outprep ZK_L1STORE=$T/kX_store python -m scripts.outer_cached $FW $T/kW_cache.pkl $T/runs/kX 3 zk || exit 1
  rm -rf $T/kX_store
  p "cross layer1.proof $(sha256sum $T/runs/kX/layer1.proof | cut -c1-16) layer2.proof $(sha256sum $T/runs/kX/layer2.proof | cut -c1-16) (expected 887cb44e2d8aecdf, 5ca631b80482b79e); verified $(grep -c 'final verify, client .*: True' $T/logs/kX_run.log)/4"
  for q in 0 1 2 3; do p "client $q key digest W $(cat $T/runs/kW/keys.zk$q.digest 2>/dev/null | cut -c1-16) R $(cat $T/runs/kR/keys.zk$q.digest 2>/dev/null | cut -c1-16) X $(cat $T/runs/kX/keys.zk$q.digest 2>/dev/null | cut -c1-16)"; done
  for d in prep outprep; do diff -q $T/vk_kW_$d.txt $T/vk_kR_$d.txt > /dev/null && p "4x4K $d key files EQUAL ($(wc -l < $T/vk_kW_$d.txt))" || p "4x4K $d key files DIFFER"; done
  mark keyind4
}
cpu_lane & cl=$!
gpu_lane & gl=$!
wait $gl; g=$?; wait $cl
done_ keyind4 && { p "== takeover DONE"; exit 0; }
p "== takeover stopped (gpu lane rc $g)"; exit 1
