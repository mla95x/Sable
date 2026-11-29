#!/bin/bash
# q16 (2026-11-25): the batched re-run after the 2026-11-24 audit and the list-size correction (user decisions
# 2026-11-24): commitments in the unique-decoding regime (177 queries at rate 1/2, 89 at rate 1/8), transcript v7,
# parameter-bound layer labels, the audit's code-identity fixes. Everything on this machine with one F_O per model
# (zkbench/fo, hashes in the progress file):
#   M: main proofs per pair: Poseidon2 on WikiText-2 (warm-up + 3 timed, the first verified and saved for the
#      recursion), Poseidon2 on random tokens (saved: the cross-proof), BLAKE3 on WikiText-2 (warm-up + 3 timed,
#      verified); pairs: the nine of the paper and 2x4K of each model (scaling in B); probes of 8x4K (main proof only).
#   R: per pair as q12: record; second record from the random-token proof (q25 1x4K, a3b 1x4K, a3b 16K): equal
#      fingerprint; host reference (not q3 16K); GPU prep; cross-proof (the random-token proof on the circuit recorded
#      from the WikiText proof: must verify); runs a and b with ZK_L1RESIDENT=1; a = b, prep = host digests, every
#      final proof verifies.
# Resumable (state markers; zk-queue10.service at boot while ACTIVE exists). Code: Sable-gpubuild (frozen while running).
set -u
Q=/home/moonmath/zkbench/q16; ST=$Q/state; F=/home/moonmath/zkbench/q16/chains; FO=/home/moonmath/zkbench/fo
exec 9>$Q/lock; flock -n 9 || { echo "already running"; exit 0; }
[ -f $Q/ACTIVE ] || { echo "not active"; exit 0; }
touch $ST
while [ -f /home/moonmath/zkbench/q15/ACTIVE ] || ! grep -q "^== DONE" /home/moonmath/zkbench/acc/progress 2>/dev/null; do sleep 60; done
[ -f $Q/MERGED ] || { echo "$(date '+%F %T') waiting: the code of the batch is not merged into Sable-gpubuild (touch $Q/MERGED after merging)" >> $Q/progress; exit 0; }
/home/moonmath/zkbench/watchdog/start.sh >/dev/null
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/home/moonmath/.cache/huggingface/hub SABLE_DATA=/home/moonmath/.cache/huggingface
export ZK_HASH=poseidon2 TMPDIR=$Q/tmp; mkdir -p $TMPDIR $Q/logs $Q/out
cd /home/moonmath/Sable-gpubuild
echo "== start $(date '+%F %T') boot $(uptime -s) commit $(git rev-parse --short HEAD), $(git status --porcelain zk scripts | wc -l) uncommitted in zk/ scripts/" >> $Q/progress
guard() {   # guard LOG CMD...: kills the step if MemAvailable < 12 GiB
  local log=$1; shift
  /usr/bin/time -v "$@" > "$log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$a" -lt 12 ]; then echo "GUARD: MemAvailable ${a} GiB, killing $pid $(date +%H:%M)" >> "$log"; pkill -P $pid; kill $pid; fi
    sleep 20
  done
  wait $pid
}
done_() { grep -q "^$1 $2 0$" $ST; }
step() {    # step PAIR NAME CMD...
  local t=$1 n=$2; shift 2
  done_ $t $n && return 0
  echo "$(date '+%F %T') $t $n start" >> $Q/progress     # closes gpu_ok.sh for GPU steps
  case $n in record|record_rand) ;; *)                   # GPU step: wait for running harness GPU jobs (2026-11-25)
    while pgrep -f 'tests[.]test_faults' >/dev/null; do sleep 30; done
    echo "$(date '+%F %T') $t $n gpu free" >> $Q/progress;; esac
  guard $Q/logs/${t}_$n.log "$@"; local r=$?
  echo "$t $n $r" >> $ST
  echo "$(date '+%F %T') $t $n exit $r" >> $Q/progress
  return $r
}
model() {
  case $1 in
    q25) export SABLE_ARCH=Qwen/Qwen2.5-32B-Instruct SABLE_FO_MODEL=$FO/llm_sumcheck_qwen32b_FO.pt;;
    q3)  export SABLE_ARCH=Qwen/Qwen3-32B SABLE_FO_MODEL=$FO/sable_qwen3_32b_FO_qks.pt;;
    a3b) export SABLE_ARCH=Qwen/Qwen3-30B-A3B SABLE_FO_MODEL=$FO/sable_qwen3_30b_a3b_FO_qks.pt;;
  esac
}
h() { sha256sum < $1 2>/dev/null | cut -c1-16; }
digest() { grep -h "layer-1 transcript sha256" $1 2>/dev/null | tail -1 | awk '{print $NF}'; }
pair() {    # pair MODEL B S
  local m=$1 b=$2 t=$1_$2x$3; local p=$F/$t c=$Q/cache/cache_$t.pkl pr=$Q/prep/$t op=$Q/outprep/$t
  done_ $t all && return 0
  model $m; mkdir -p $Q/cache $Q/prep
  if ! done_ $t record; then
    rm -f $c $c.bufs; step $t record env ZK_WD_SILENT=10800 python -m scripts.layer1_cached record $p $c || return 1
  fi
  echo "$(date '+%F %T') $t structure fingerprint $(grep -h "structure fingerprint" $Q/logs/${t}_record.log | awk '{print $NF}')" >> $Q/progress
  if [ -f $Q/main/${t}_rand.proof ] && case " q25_1x4096 a3b_1x4096 " in *" $t "*) true;; *) false;; esac; then    # second record: same structure
    step $t record_rand env ZK_WD_SILENT=10800 python -m scripts.layer1_cached record $Q/main/${t}_rand $Q/cache/rand_$t.pkl || return 1
    rm -f $Q/cache/rand_$t.pkl $Q/cache/rand_$t.pkl.bufs
    local f1=$(grep -h "structure fingerprint" $Q/logs/${t}_record.log | awk '{print $NF}') f2=$(grep -h "structure fingerprint" $Q/logs/${t}_record_rand.log | awk '{print $NF}')
    echo "$(date '+%F %T') $t structure fingerprint wiki=$f1 rand=$f2" >> $Q/progress
    { [ -n "$f1" ] && [ "$f1" = "$f2" ]; } || { echo "$(date '+%F %T') $t FINGERPRINT MISMATCH, stopping" >> $Q/progress; return 2; }
  fi
  # no host-built reference for q3 1x16K (as in q6, user decision 2026-11-12): its host build peaks at the machine's
  # 214 GiB and its column store did not fit the disk (2026-11-22 23:57, "No space left on device")
  local nohost=0; [ $t = q3_1x16384 ] && nohost=1
  case " q25_1x4096 a3b_1x4096 q3_1x4096 " in *" $t "*) ;; *) nohost=1;; esac   # 2026-11-27 (user): host reference at 1x4K only
  rm -rf $Q/store; [ $nohost = 1 ] || step $t host python -m scripts.layer1_cached prove $p $c $Q/store || return 1
  rm -rf $Q/store
  done_ $t prep || rm -rf $pr
  step $t prep env ZK_L1GPU=1 ZK_L1PREP=$pr python -m scripts.layer1_cached prove $p $c $Q/store || return 1
  if [ -f $Q/main/${t}_rand.proof ]; then
    rm -rf $Q/store
    step $t cross env ZK_L1GPU=1 ZK_L1PREP=$pr python -m scripts.layer1_cached prove $Q/main/${t}_rand $c $Q/store || return 1
    grep -q "layer-1 verify .*: True" $Q/logs/${t}_cross.log || { echo "$(date '+%F %T') $t CROSS-PROOF CHECK FAILED, stopping" >> $Q/progress; return 2; }
    echo "$(date '+%F %T') $t cross-proof: $(grep -h 'recorded statement' $Q/logs/${t}_cross.log) $(grep -h 'layer-1 verify' $Q/logs/${t}_cross.log)" >> $Q/progress
  fi
  for r in a b; do
    rm -rf $Q/store
    done_ $t run_$r || { rm -rf $Q/out/${t}_$r; [ $r = a ] && rm -rf $op; }
    step $t run_$r env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$pr ZK_OUTPREP=$op ZK_L1STORE=$Q/store \
      python -m scripts.outer_cached $p $c $Q/out/${t}_$r 3 zk || return 1
  done
  rm -rf $Q/store
  local ok=1 dh=$(digest $Q/logs/${t}_host.log) dp=$(digest $Q/logs/${t}_prep.log)
  local line="$t l1digest host=$dh prep=$dp"
  [ $nohost = 1 ] && line="$line (no host reference)"
  { [ -n "$dp" ] && { [ $nohost = 1 ] || [ "$dh" = "$dp" ]; }; } || ok=0
  for f in layer1.proof layer2.proof; do
    local ra=$(h $Q/out/${t}_a/$f) rb=$(h $Q/out/${t}_b/$f)
    line="$line $f a=$ra b=$rb"
    { [ -n "$ra" ] && [ "$ra" = "$rb" ]; } || ok=0
  done
  for r in a b; do
    local v=$(grep -c "final verify, client .*: True" $Q/logs/${t}_run_$r.log)
    line="$line verified_$r=$v/$b"; [ "$v" = "$b" ] || ok=0
  done
  { [ $nohost = 1 ] || grep -q "layer-1 verify .*: True" $Q/logs/${t}_host.log; } && grep -q "layer-1 verify .*: True" $Q/logs/${t}_prep.log || ok=0
  echo "$(date '+%F %T') $line" >> $Q/progress
  [ $ok = 1 ] || { echo "$(date '+%F %T') $t CHECK FAILED, stopping" >> $Q/progress; return 2; }
  du -sh $c.bufs $pr $op >> $Q/progress 2>/dev/null
  rm -rf $op $pr; rm -f $c.bufs
  echo "$t all 0" >> $ST
}

mains() {
  for pr_ in "q25 1 4096" "a3b 1 4096" "q3 1 4096" "q25 2 4096" "a3b 2 4096" "q3 2 4096" "a3b 4 4096" "a3b 1 16384" \
             "q3 4 4096" "q25 4 4096" "q25 1 16384" "q3 1 16384"; do
    set -- $pr_; local m=$1 bb=$2 s=$3 t=$1_$2x$3
    model $m; local g=1; { [ "$m $bb" = "q3 4" ] || [ "$m $s" = "q3 16384" ]; } && g=0
    step $t main_p2 env ZK_WD_SILENT=1800 ZK_HASH=poseidon2 ZK_GRAPH=$g BENCH_OUT=$Q/main/bench_p2.jsonl BENCH_SAVE=$F/$t \
      python -m scripts.bench_e2e $bb $s wiki:0:3:verify || return 1
    step $t main_rand env ZK_WD_SILENT=1800 ZK_HASH=poseidon2 ZK_GRAPH=$g BENCH_OUT=$Q/main/bench_rand.jsonl BENCH_SAVE=$Q/main/${t}_rand \
      python -m scripts.bench_e2e $bb $s rand:0:0:verify || return 1
    step $t main_b3 env ZK_WD_SILENT=1800 ZK_HASH=blake3 ZK_GRAPH=$g BENCH_OUT=$Q/main/bench_b3.jsonl \
      python -m scripts.bench_e2e $bb $s wiki:0:3:verify || return 1
  done
  for m in q25 q3 a3b; do                 # B = 8 at 4K: does the main proof fit the GPU? (failure expected, recorded)
    grep -q "^${m}_8x4096 probe8 " $ST && continue
    model $m; step ${m}_8x4096 probe8 env ZK_HASH=poseidon2 ZK_GRAPH=0 BENCH_OUT=$Q/main/bench_probe8.jsonl \
      python -m scripts.bench_e2e 8 4096 rand:0:0
    echo "$(date '+%F %T') ${m}_8x4096 probe: $(grep -hE 'OutOfMemory|out of memory|CUDA error' $Q/logs/${m}_8x4096_probe8.log | head -1)" >> $Q/progress
  done
  return 0
}

mkdir -p $Q/main $F
fohash() {   # sha256 prefix of an F_O file, cached by (size, mtime): an unchanged file is not read again (2026-11-27)
  local k="$(stat -c '%s %Y' $1)"; local c=$Q/fo.sha.$(basename $1)
  if [ -f $c ] && [ "$(head -1 $c)" = "$k" ]; then tail -1 $c; else
    local v=$(sha256sum $1 | cut -c1-16); printf '%s\n%s\n' "$k" "$v" > $c; echo $v; fi
}
echo "$(date '+%F %T') fo $(for f in $FO/*.pt; do echo -n "$(basename $f)=$(fohash $f) "; done)" >> $Q/progress
mains || { echo "$(date '+%F %T') main proofs failed, stopping" >> $Q/progress; exit 2; }
# 2026-11-27 (user decision): records of several pairs run in parallel (CPU, single-threaded), in batches; the GPU
# steps of a batch then run one pair at a time with no record running, so prep and run times are measured alone.
# Record wall times under contention are not used in the paper (q16's sequential record times are, labeled).
# Admission: projected record peaks (q16 RSS + 10%) within MEMCAP and confirmed by MemAvailable; a batch is the longest
# run of pairs whose caches (+ transient random-token caches) plus the largest prep/outprep/store of the batch fit the
# free disk with 40 GiB to spare.
MEMCAP=185
declare -A RMEM=([q25_1x4096]=65 [a3b_1x4096]=53 [q3_1x4096]=70 [q25_2x4096]=72 [a3b_2x4096]=58 [q3_2x4096]=86
                 [a3b_4x4096]=64 [a3b_1x16384]=96 [q3_4x4096]=122 [q25_4x4096]=104 [q25_1x16384]=178)
declare -A RDISK=([q25_1x4096]=60 [a3b_1x4096]=40 [q3_1x4096]=36 [q25_2x4096]=37 [a3b_2x4096]=25 [q3_2x4096]=45
                  [a3b_4x4096]=32 [a3b_1x16384]=50 [q3_4x4096]=64 [q25_4x4096]=54 [q25_1x16384]=90)
declare -A GDISK=([q25_1x4096]=50 [a3b_1x4096]=40 [q3_1x4096]=60 [q25_2x4096]=60 [a3b_2x4096]=45 [q3_2x4096]=75
                  [a3b_4x4096]=60 [a3b_1x16384]=90 [q3_4x4096]=115 [q25_4x4096]=100 [q25_1x16384]=145)
RAND=" q25_1x4096 a3b_1x4096 "
rec_job() {   # rec_job PAIR KIND(record|record_rand): one record, in a subshell
  local t=$1 k=$2; local m=${t%%_*} p=$F/$t c=$Q/cache/cache_$t.pkl
  model $m
  if [ $k = record ]; then rm -f $c $c.bufs; step $t record env ZK_WD_SILENT=10800 python -m scripts.layer1_cached record $p $c
  else step $t record_rand env ZK_WD_SILENT=10800 python -m scripts.layer1_cached record $Q/main/${t}_rand $Q/cache/rand_$t.pkl; fi
}
records() {   # records PAIR...: every missing record of these pairs, in parallel under the memory cap
  local jobs=() t
  for t in "$@"; do
    done_ $t record || jobs+=("$t record")
    case "$RAND" in *" $t "*) [ -f $Q/main/${t}_rand.proof ] && ! done_ $t record_rand && jobs+=("$t record_rand");; esac
  done
  declare -A run=()
  local used=0 j pid fail=0
  for j in "${jobs[@]}"; do
    set -- $j; local need=${RMEM[$1]}
    while :; do
      used=0; for pid in "${!run[@]}"; do if kill -0 $pid 2>/dev/null; then used=$((used + ${run[$pid]})); else
        wait $pid || fail=1; unset "run[$pid]"; fi; done
      local av=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
      { [ $((used + need)) -le $MEMCAP ] && { [ $used = 0 ] || [ $av -ge $((need + 15)) ]; }; } && break
      sleep 20
    done
    [ $fail = 0 ] || break
    rec_job $1 $2 & run[$!]=$need
  done
  for pid in "${!run[@]}"; do wait $pid || fail=1; done
  return $fail
}
gpu_pair() {   # gpu_pair MODEL B S: the steps of pair() after its records (records() made them)
  pair "$@"
}
# a3b 16K in the first batch: its record (key blocks) runs the coverage check on a 16K shape within the first hour
PAIRS=("q25 1 4096" "a3b 1 4096" "q3 1 4096" "a3b 1 16384" "q25 2 4096" "a3b 2 4096" "q3 2 4096" "a3b 4 4096"
       "q3 4 4096" "q25 4 4096" "q25 1 16384")
N=${#PAIRS[@]}; i=0
while [ $i -lt $N ]; do
  fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); sumc=0; maxg=0; j=$i
  while [ $j -lt $N ]; do
    set -- ${PAIRS[$j]}; t=$1_$2x$3
    if done_ $t all; then j=$((j + 1)); continue; fi
    c=${RDISK[$t]}; g=${GDISK[$t]}; ng=$(( g > maxg ? g : maxg ))
    [ $j -gt $i ] && [ $((sumc + c + ng + 40)) -gt $fr ] && break
    sumc=$((sumc + c)); maxg=$ng; j=$((j + 1))
  done
  batch=(); for ((k = i; k < j; k++)); do set -- ${PAIRS[$k]}; done_ $1_$2x$3 all || batch+=("$1_$2x$3"); done
  if [ ${#batch[@]} -gt 0 ]; then
    echo "$(date '+%F %T') batch: records of ${batch[*]} in parallel (free ${fr} GiB, caches ~${sumc}, largest prep ~${maxg}); code $(git rev-parse --short HEAD)" >> $Q/progress
    records "${batch[@]}" || { echo "$(date '+%F %T') batch records failed, stopping" >> $Q/progress; exit 2; }
  fi
  for ((k = i; k < j; k++)); do
    fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    [ "$fr" -ge 60 ] || { echo "$(date '+%F %T') only ${fr} GiB free before pair ${PAIRS[$k]}, stopping" >> $Q/progress; exit 2; }
    echo "$(date '+%F %T') pair ${PAIRS[$k]} code $(git rev-parse --short HEAD), $(git status --porcelain zk scripts | wc -l) uncommitted" >> $Q/progress
    gpu_pair ${PAIRS[$k]}; r=$?
    [ $r = 0 ] || { echo "$(date '+%F %T') pair ${PAIRS[$k]} failed (rc $r), stopping" >> $Q/progress; exit 2; }
  done
  i=$j
done
# Qwen3-32B 16K last and alone, after the memory work (branch mem) is merged into Sable-gpubuild
if ! grep -q "^q3_1x16384 all 0" $ST; then
  until [ -f $Q/MEM_MERGED ]; do
    grep -q "waiting for MEM_MERGED" <(tail -1 $Q/progress) || echo "$(date '+%F %T') q3_1x16384 waiting for MEM_MERGED" >> $Q/progress
    sleep 60; done
  fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  [ "$fr" -ge 100 ] || { echo "$(date '+%F %T') only ${fr} GiB free before pair q3 1 16384, stopping" >> $Q/progress; exit 2; }
  echo "$(date '+%F %T') pair q3 1 16384 code $(git rev-parse --short HEAD), $(git status --porcelain zk scripts | wc -l) uncommitted" >> $Q/progress
  pair q3 1 16384 || { echo "$(date '+%F %T') pair q3 1 16384 failed, stopping" >> $Q/progress; exit 2; }
fi
echo "== DONE $(date '+%F %T')" >> $Q/progress
rm -f $Q/ACTIVE
