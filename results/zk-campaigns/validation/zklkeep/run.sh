#!/bin/bash
# k8-zklkeep (4e25361) validation on the Qwen machine (GLM addendum 16, run here while GLM is silent)
set -u
W=/home/moonmath/zkbench/zklkeep; L=$W/progress; S=/tmp/claude-1001/-home-tomer/6458927e-daa2-4810-a11c-d7aae3b61f7c/scratchpad
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ZK_HASH=poseidon2 TMPDIR=$W/tmp
mkdir -p $W/tmp $W/logs; cd /home/moonmath/Sable-k8b
p() { echo "$(date '+%F %T') $*" >> $L; }
p "start: commit $(git rev-parse --short HEAD), code id $(python -c 'from zk.recur import codeid; print(codeid.code_id())' 2>/dev/null)"
F=/home/moonmath/zkbench/q16/chains/a3b_1x4096; C=$W/cache_a3b_1x4096.pkl; PR=$W/prep; OP=$W/outprep; ST=$W/store
# record (CPU) in parallel with the byte check (GPU)
( /usr/bin/time -v python -m scripts.layer1_cached record $F $C > $W/logs/record.log 2>&1; echo "record rc=$?" >> $L ) &
rp=$!
/usr/bin/time -v python $S/bytecheck.py hash $S/gpu/ab.pkl > $W/logs/bytecheck.log 2>&1; p "bytecheck rc=$?"
if diff <(grep ^HASH $S/gpu/hash_new.log) <(grep ^HASH $W/logs/bytecheck.log) > $W/logs/bytecheck.diff; then p "bytecheck: 14 HASH lines EQUAL to a418cd6"; else p "bytecheck: HASHES DIFFER (see logs/bytecheck.diff)"; exit 1; fi
python -m tests.test_zkl_kept gpu > $W/logs/test_zkl_kept_gpu.log 2>&1; p "test_zkl_kept gpu rc=$?"
wait $rp
fp=$(grep -h "structure fingerprint" $W/logs/record.log | awk '{print $NF}'); p "record fingerprint $fp (q16 e6124a5d2ab1ca42)"
[ "$fp" = e6124a5d2ab1ca42 ] || { p "STOP: fingerprint differs"; exit 1; }
for f in $C $C.bufs; do cat $f > /dev/null; done
/usr/bin/time -v env ZK_L1GPU=1 ZK_L1PREP=$PR python -m scripts.layer1_cached prove $F $C $ST > $W/logs/prep.log 2>&1; p "prep rc=$?"
d=$(grep -h "layer-1 transcript sha256" $W/logs/prep.log | tail -1 | awk '{print $NF}'); p "prep l1digest ${d:0:16} (q16 e1c6c70b109df8a0)"
[ "${d:0:16}" = e1c6c70b109df8a0 ] || { p "STOP: l1digest differs"; exit 1; }
rm -rf $ST
for r in a b; do
  /usr/bin/time -v env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$PR ZK_OUTPREP=$OP ZK_L1STORE=$ST python -m scripts.outer_cached $F $C $W/runs/$r 3 zk > $W/logs/run_$r.log 2>&1; p "run $r rc=$?"
  for f in layer1.proof layer2.proof; do p "run $r $f sha256 $(sha256sum $W/runs/$r/$f | cut -c1-16)"; done
  p "run $r zk key digest $(cat $W/runs/$r/keys.zk0.digest)"
  grep -h "\[writers\] final-layer\|zero knowledge, client 0): setup\|final verify" $W/logs/run_$r.log | cut -c1-200 | while read -r l; do p "run $r: $l"; done
  p "run $r wall $(grep 'Elapsed (wall' $W/logs/run_$r.log | awk '{print $NF}')"
  rm -rf $ST
done
ls -la $OP/*.writers >> $L 2>&1
p "== DONE (expected layer1 c7044f819d562b9b, layer2 0ef8dd9e0d5fbafd; run b 'not re-run' and setup 0s; key digests equal)"
