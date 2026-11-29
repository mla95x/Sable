#!/bin/bash
# resume of run.sh after the session restart: the two real runs (a, b) from the existing preparation
set -u
W=/home/moonmath/zkbench/zklkeep; L=$W/progress
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ZK_HASH=poseidon2 TMPDIR=$W/tmp
cd /home/moonmath/Sable-k8b
p() { echo "$(date '+%F %T') $*" >> $L; }
F=/home/moonmath/zkbench/q16/chains/a3b_1x4096; C=$W/cache_a3b_1x4096.pkl; PR=$W/prep; OP=$W/outprep; ST=$W/store
p "resume after session restart: runs a and b"
rm -rf $OP $W/runs $ST
for f in $C $C.bufs; do cat $f > /dev/null; done; find $PR -type f -print0 | xargs -0 -r -P 8 -n 32 cat > /dev/null
for r in a b; do
  /usr/bin/time -v env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$PR ZK_OUTPREP=$OP ZK_L1STORE=$ST python -m scripts.outer_cached $F $C $W/runs/$r 3 zk > $W/logs/run_$r.log 2>&1; p "run $r rc=$?"
  for f in layer1.proof layer2.proof; do p "run $r $f sha256 $(sha256sum $W/runs/$r/$f | cut -c1-16)"; done
  p "run $r zk key digest $(cat $W/runs/$r/keys.zk0.digest)"
  grep -h "\[writers\] final-layer\|\[writers\] 2[0-9] domains\|zero knowledge, client 0): setup\|final verify\|layer [12]: setup" $W/logs/run_$r.log | cut -c1-200 | while read -r l; do p "run $r: $l"; done
  p "run $r wall $(grep 'Elapsed (wall' $W/logs/run_$r.log | awk '{print $NF}')"
  rm -rf $ST
done
ls -la $OP/*.writers >> $L 2>&1
p "== DONE (expected layer1 c7044f819d562b9b, layer2 0ef8dd9e0d5fbafd; run b 'not re-run' and setup 0s; key digests equal)"
