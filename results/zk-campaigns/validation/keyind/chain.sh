#!/bin/bash
# overnight GPU chain (user-approved 2026-11-29): wait for q17's PG-19 jobs and the random-token record, then
# (1) key-independence test (reviewers R10/R11) with the release code k8-zklkeep, (2) simulated FP8 accuracy for Qwen3
set -u
W=/home/moonmath/zkbench/keyind; L=$W/progress
p() { echo "$(date '+%F %T') $*" >> $L; }
until grep -q "p1x_summary exit\|== DONE" /home/moonmath/zkbench/q17/progress && grep -q "record rand rc=" $L; do sleep 60; done
p "chain start (PG-19 done, rand record done)"
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ZK_HASH=poseidon2 TMPDIR=$W/tmp
cd /home/moonmath/Sable-k8b
K=/home/moonmath/zkbench/zklkeep; R=/home/moonmath/zkbench/q16/main/a3b_1x4096_rand; F=/home/moonmath/zkbench/q16/chains/a3b_1x4096
if grep -q "record rand rc=0" $L; then
  for f in $W/cache_rand.pkl $W/cache_rand.pkl.bufs; do cat $f > /dev/null; done
  /usr/bin/time -v env ZK_L1GPU=1 ZK_L1PREP=$W/prep_rand python -m scripts.layer1_cached prove $R $W/cache_rand.pkl $W/store > $W/logs/prep_rand.log 2>&1; p "prep rand rc=$?"; rm -rf $W/store
  /usr/bin/time -v env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$W/prep_rand ZK_OUTPREP=$W/outprep_rand ZK_L1STORE=$W/store python -m scripts.outer_cached $R $W/cache_rand.pkl $W/runs/rand 3 zk > $W/logs/run_rand.log 2>&1; p "run rand (outer layers recorded from the random-token proof) rc=$?"; rm -rf $W/store
  p "rand: client key digest $(cat $W/runs/rand/keys.zk0.digest 2>/dev/null) (WikiText-recorded: ab796a86383ed31cd64b130c893dbf0e28e961112b7e880ef280f3a3690549c5)"
  grep -h "final verify" $W/logs/run_rand.log | head -2 | while read -r l; do p "rand: $l"; done
  /usr/bin/time -v env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$W/prep_rand ZK_OUTPREP=$W/outprep_rand ZK_L1STORE=$W/store python -m scripts.outer_cached $F $K/cache_a3b_1x4096.pkl $W/runs/cross 3 zk > $W/logs/run_cross.log 2>&1; p "cross (WikiText proof with the keys and preparations recorded from the random-token proof) rc=$?"; rm -rf $W/store
  for f in layer1.proof layer2.proof; do p "cross $f sha256 $(sha256sum $W/runs/cross/$f | cut -c1-16) (q16: layer1 c7044f819d562b9b, layer2 0ef8dd9e0d5fbafd)"; done
  p "cross: client key digest $(cat $W/runs/cross/keys.zk0.digest 2>/dev/null)"
  grep -h "final verify" $W/logs/run_cross.log | head -2 | while read -r l; do p "cross: $l"; done
  (cd $K/prep && find . -name "vk.pkl" -exec sha256sum {} \;) | sort -k2 > $W/vk_wiki_l1.txt
  (cd $W/prep_rand && find . -name "vk.pkl" -exec sha256sum {} \;) | sort -k2 > $W/vk_rand_l1.txt
  (cd $K/outprep && find . -name "vk.pkl" -exec sha256sum {} \;) | sort -k2 > $W/vk_wiki_out.txt
  (cd $W/outprep_rand && find . -name "vk.pkl" -exec sha256sum {} \;) | sort -k2 > $W/vk_rand_out.txt
  diff $W/vk_wiki_l1.txt $W/vk_rand_l1.txt > /dev/null && p "layer-1 key files EQUAL ($(wc -l < $W/vk_wiki_l1.txt))" || p "layer-1 key files DIFFER"
  diff $W/vk_wiki_out.txt $W/vk_rand_out.txt > /dev/null && p "outer key files EQUAL ($(wc -l < $W/vk_wiki_out.txt))" || p "outer key files DIFFER"
else
  p "SKIP key-independence GPU steps: the random-token record failed (see logs/record_rand.log)"
fi
p "== keyind done; FP8 jobs start"
for j in p2_q3_wiki_fp8 p2_a3b_wiki_fp8 p2_a3b_mmlu_fp8 p2_q3_mmlu_fp8 p2_a3b_gsm8k_fp8 p2_q3_gsm8k_fp8; do
  p "$j start"; bash /home/moonmath/zkbench/q17/bin/job.sh $j; p "$j exit $?"
done
p "== chain DONE"
