#!/bin/bash
# key-independence test (reviewer R10/R11): record layer 1 from the random-token main proof with the release code
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 ZK_HASH=poseidon2 TMPDIR=/home/moonmath/zkbench/keyind/tmp
W=/home/moonmath/zkbench/keyind; mkdir -p $W/tmp $W/logs; cd /home/moonmath/Sable-k8b
echo "$(date '+%F %T') record rand start: commit $(git rev-parse --short HEAD)" >> $W/progress
/usr/bin/time -v python -m scripts.layer1_cached record /home/moonmath/zkbench/q16/main/a3b_1x4096_rand $W/cache_rand.pkl > $W/logs/record_rand.log 2>&1; rc=$?
echo "$(date '+%F %T') record rand rc=$rc fingerprint $(grep -h 'structure fingerprint' $W/logs/record_rand.log | awk '{print $NF}') (WikiText e6124a5d2ab1ca42)" >> $W/progress
