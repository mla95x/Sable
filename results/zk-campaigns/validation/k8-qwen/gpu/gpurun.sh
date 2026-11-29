#!/bin/bash
# GPU phase: byte identity (old 6518d47 vs new k8-qwen), then the GPU test suite on the new tree (failures re-run on old)
S=/tmp/claude-1001/-home-tomer/6458927e-daa2-4810-a11c-d7aae3b61f7c/scratchpad
G=$S/gpu; mkdir -p $G/suite_new $G/suite_old
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 ZK_HASH=poseidon2
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy"; exit 3; }
PHASE=${1:-all}
exec 9>$G/lock; flock 9                  # one instance at a time (two waiters may start it)
if [ "$PHASE" != suite ] && grep -q "^HASHES" $G/progress 2>/dev/null; then
  echo "byte identity already done:"; grep "^HASHES" $G/progress
  [ "$PHASE" = bytes ] && exit 0
  PHASE=suite
fi
if [ "$PHASE" = suite ] && grep -q "^SUITE STARTED" $G/progress 2>/dev/null; then echo "suite already run or running"; exit 0; fi
if [ "$PHASE" != suite ]; then
cd /tmp/k8-new && { [ -f $G/ab.pkl ] || python $S/bytecheck.py make $G/ab.pkl > $G/make.log 2>&1 || { echo make failed; exit 1; }; }
cd /tmp/k8-old && python $S/bytecheck.py hash $G/ab.pkl > $G/hash_old.log 2>&1; echo "old rc=$?" >> $G/progress
cd /tmp/k8-new && python $S/bytecheck.py hash $G/ab.pkl > $G/hash_new.log 2>&1; echo "new rc=$?" >> $G/progress
diff <(grep ^HASH $G/hash_old.log) <(grep ^HASH $G/hash_new.log) > $G/hash.diff && echo "HASHES EQUAL" >> $G/progress || echo "HASHES DIFFER" >> $G/progress
[ "$PHASE" = bytes ] && exit 0
fi
cd /tmp/k8-new
echo "SUITE STARTED $(date -u)" >> $G/progress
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
