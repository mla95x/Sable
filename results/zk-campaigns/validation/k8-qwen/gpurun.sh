#!/bin/bash
# GPU phase: byte identity (old 6518d47 vs new k8-qwen), then the GPU test suite on the new tree (failures re-run on old)
S=/tmp/claude-1001/-home-tomer/6458927e-daa2-4810-a11c-d7aae3b61f7c/scratchpad
G=$S/gpu; mkdir -p $G/suite_new $G/suite_old
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 ZK_HASH=poseidon2
[ -e /home/moonmath/zkbench/q17/ACTIVE ] && { echo "campaign active"; exit 3; }
cd /tmp/k8-new && [ -f $G/ab.pkl ] || python $S/bytecheck.py make $G/ab.pkl > $G/make.log 2>&1 || { echo make failed; exit 1; }
cd /tmp/k8-old && python $S/bytecheck.py hash $G/ab.pkl > $G/hash_old.log 2>&1; echo "old rc=$?" >> $G/progress
cd /tmp/k8-new && python $S/bytecheck.py hash $G/ab.pkl > $G/hash_new.log 2>&1; echo "new rc=$?" >> $G/progress
diff <(grep ^HASH $G/hash_old.log) <(grep ^HASH $G/hash_new.log) > $G/hash.diff && echo "HASHES EQUAL" >> $G/progress || echo "HASHES DIFFER" >> $G/progress
cd /tmp/k8-new
for m in $(ls tests/test_*.py | sed 's#/#.#; s#\.py$##'); do
  timeout 3600 python $S/runtests.py $m > $G/suite_new/$m.log 2>&1; echo "$m rc=$?" >> $G/suite_new/done.txt
done
cd /tmp/k8-old
for f in $G/suite_new/*.log; do
  m=$(basename $f .log)
  grep -q ": FAIL\|import ERROR" $f || continue
  [ -f tests/${m#tests.}.py ] || continue
  timeout 3600 python $S/runtests.py $m > $G/suite_old/$m.log 2>&1; echo "$m rc=$?" >> $G/suite_old/done.txt
done
echo ALLDONE >> $G/progress
