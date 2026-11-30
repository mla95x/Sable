#!/bin/bash
# Key independence for Qwen2.5-32B at 1x4K with the released code (user request 2026-11-30): record, prepare and run all
# layers from the WikiText-2 main proof (W) and from the random-token main proof (R); compare key files and client key
# digests; prove W with R's keys and preparations (cross run; must equal the measured layer-1/2 proofs). Then rerun the
# BLAKE3-transcript tests with ZK_HASH=blake3. Resumable across reboots (done markers); GPU steps wait for zk-final's
# FP8 GSM8K job and hold zkbench/acc/RUNNING while they run.
T=<home>/zkbench/keyind25; L=$T/progress; mkdir -p $T/done $T/logs $T/tmp $T/runs
export PATH=<home>/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ZK_HASH=poseidon2 TMPDIR=$T/tmp
G=<home>/Sable-release; FW=<home>/zkbench/q16/chains/q25_1x4096; FR=<home>/zkbench/q16/main/q25_1x4096_rand
RUN=<home>/zkbench/acc/RUNNING
p() { echo "$(date '+%F %T') $*" >> $L; }
done_() { [ -e $T/done/$1 ]; }
mark() { touch $T/done/$1; }
step() { local n=$1 log=$2; shift 2; done_ $n && return 0; p "$n start"
  ( cd $G && /usr/bin/time -v "$@" ) > $T/logs/$log 2>&1; local rc=$?
  grep -h "LogUpBoundError\|GPCSError" $T/logs/$log | cut -c1-220 | sed "s/^/$n: /" | while read -r l; do p "$l"; done
  p "$n exit $rc, wall $(grep 'Elapsed (wall' $T/logs/$log | awk '{print $NF}'), peak RSS $(grep 'Maximum resident' $T/logs/$log | awk '{printf "%.0f GiB", $NF/1048576}')"
  [ $rc = 0 ] && mark $n; return $rc; }
disk() { local f=$(df -BG --output=avail <home> | tail -1 | tr -dc 0-9); [ $f -ge $1 ] || { p "STOP: $f GiB free, need $1"; touch $T/STOP; exit 3; }; }
[ -e $T/STOP ] && { p "STOP present: not running"; exit 0; }
c=$(cd $G && python -c "from zk.recur import codeid; print(codeid.code_id())" 2>/dev/null)
p "== start (boot or restart) tree $(git -C $G rev-parse --short HEAD), Qwen code id $c"
[ "$c" = ce356e458ac148f2 ] || { p "STOP: code id $c, expected ce356e458ac148f2"; touch $T/STOP; exit 3; }
# CPU: both records in parallel (59 GiB each)
disk 70
( step recW recW.log python -m scripts.layer1_cached record $FW $T/cacheW.pkl ) & ( step recR recR.log python -m scripts.layer1_cached record $FR $T/cacheR.pkl ) & wait
done_ recW && done_ recR || { p "record failed"; exit 1; }
for k in W R; do p "$k record fingerprint $(grep -h 'structure fingerprint' $T/logs/rec$k.log | tail -1 | awk '{print $NF}') (expected 5e1389fe2a2b2b51)"; done
# GPU: wait for zk-final's FP8 GSM8K job, then hold the accuracy-run flag
until grep -q "p2_q3_gsm8k_fp8 exit 0" <home>/zkbench/final/progress && ! pgrep -f "scripts\.acc " > /dev/null; do sleep 60; done
echo "keyind25 (zk paper session, key independence Qwen2.5-32B 1x4K)" > $RUN; trap 'grep -q keyind25 $RUN 2>/dev/null && rm -f $RUN' EXIT
vkhash() { for d in prep outprep; do (cd $T/$1_$d && find . -name vk.pkl -exec sha256sum {} \;) | sort -k2 > $T/vk_$1_$d.txt; done; }
for k in R W; do
  F=$FR; [ $k = W ] && F=$FW
  disk 40
  step prep$k prep$k.log env ZK_L1GPU=1 ZK_L1PREP=$T/${k}_prep python -m scripts.layer1_cached prove $F $T/cache$k.pkl $T/store || exit 1; rm -rf $T/store
  p "$k l1digest $(grep -h 'layer-1 transcript sha256' $T/logs/prep$k.log | tail -1 | awk '{print substr($NF,1,16)}') (W expected d4bdf4427f626f74)"
  step run$k run$k.log env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$T/${k}_prep ZK_OUTPREP=$T/${k}_outprep ZK_L1STORE=$T/store python -m scripts.outer_cached $F $T/cache$k.pkl $T/runs/$k 3 zk || exit 1; rm -rf $T/store
  p "$k run layer1.proof $(sha256sum $T/runs/$k/layer1.proof | cut -c1-16) layer2.proof $(sha256sum $T/runs/$k/layer2.proof | cut -c1-16); $(grep -h 'final verify' $T/logs/run$k.log | head -1 | cut -c1-100)"
  done_ vk$k || { vkhash $k && mark vk$k; }
  [ $k = R ] && rm -f $T/cacheR.pkl $T/cacheR.pkl.bufs
done
rm -rf $T/W_prep $T/W_outprep
step cross cross.log env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$T/R_prep ZK_OUTPREP=$T/R_outprep ZK_L1STORE=$T/store python -m scripts.outer_cached $FW $T/cacheW.pkl $T/runs/X 3 zk || exit 1; rm -rf $T/store
p "cross layer1.proof $(sha256sum $T/runs/X/layer1.proof | cut -c1-16) layer2.proof $(sha256sum $T/runs/X/layer2.proof | cut -c1-16) (measured c233331bf0a5785e, 0128d16c55be320c); $(grep -h 'final verify' $T/logs/cross.log | head -1 | cut -c1-100)"
p "client 0 key digest W $(cat $T/runs/W/keys.zk0.digest 2>/dev/null | cut -c1-16) R $(cat $T/runs/R/keys.zk0.digest 2>/dev/null | cut -c1-16) X $(cat $T/runs/X/keys.zk0.digest 2>/dev/null | cut -c1-16)"
for d in prep outprep; do diff -q $T/vk_W_$d.txt $T/vk_R_$d.txt > /dev/null && p "$d key files EQUAL ($(wc -l < $T/vk_W_$d.txt))" || p "$d key files DIFFER"; done
mark keyind
# BLAKE3-transcript tests (they fail under ZK_HASH=poseidon2 by design)
if ! done_ b3tests; then (cd $G && env ZK_HASH=blake3 timeout 2400 python <home>/zkbench/final/runtests.py tests.glm.test_layer1_host tests.glm.test_query_levels tests.test_layer1_host tests.test_query_levels) > $T/logs/b3tests.log 2>&1
  p "BLAKE3 tests: $(grep SUMMARY $T/logs/b3tests.log)"; mark b3tests; fi
rm -f $T/cacheW.pkl $T/cacheW.pkl.bufs
p "== keyind25 DONE"
