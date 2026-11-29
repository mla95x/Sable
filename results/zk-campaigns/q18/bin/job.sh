#!/bin/bash
# q18 job dispatcher (copy of q17's: rec, prep, runa and h5_summary only): job.sh NAME (started by q17/bin/sched.py; each job resumable from its last completed unit).
#   rec_<pair> prep_<pair> runa_<pair> timed_<pair>   Part 3 (pair = q25_1x4096 ...)
#   p1_<model>_<fo|bf16>                              Part 1 (4K and 16K WikiText-2 windows; fo also the proof check)
#   p1x_<model>_<fo|bf16>                             Part 1 extension: PG-19 test, 16K windows (Q17_PG19_NWIN)
#   p2_<model>_<wiki|mmlu|gsm8k>_<fo|bf16>            Part 2 (scripts/acc.py)
#   p1_summary p1x_summary p2_summary e2e_summary
set -u
JOB=$1
source /home/moonmath/zkbench/q18/bin/common.sh
check_code
A=${Q17_ATTEMPT:-1}

# ------------------------------------------------------------------ Part 3
q16_line() { awk '/== start 2026-11-27 11:08:01/{f=1} f' $Q16/progress | grep " $1 l1digest " | tail -1; }
q16_ref() {   # q16_ref PAIR FIELD(prep|layer1.proof|layer2.proof): run 2's 16-hex prefix
  local l; l=$(q16_line $1)
  case $2 in
    prep) echo "$l" | grep -o "prep=[0-9a-f]*" | cut -d= -f2;;
    *) echo "$l" | sed "s/.*$2 a=\([0-9a-f]*\) b=\([0-9a-f]*\).*/\2/";;
  esac
}
q16_fp() { grep " $1 structure fingerprint [0-9a-f]*$" $Q16/progress | tail -1 | awk '{print $NF}'; }
pairvars() {
  t=$1; m=${t%%_*}; local bs=${t#*_}; B=${bs%%x*}; S=${bs#*x}
  p=$F/$t; c=$E/cache/cache_$t.pkl; pr=$E/prep/$t; op=$E/outprep/$t; store=$E/store/$t
  model $m
}
runcmd() {    # runcmd RUN: sets RUNCMD to the pipeline command of q16 pair() (scripts.outer_cached ... 3 zk)
  RUNCMD=(env ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=$pr ZK_OUTPREP=$op ZK_L1STORE=$store
          python -m scripts.outer_cached $p $c $E/runs/${t}_$1 3 zk)
}
post_run() {  # post_run RUN: hashes (full sha256), verification count, step table; then delete the run's large files
  local r=$1 o=$E/runs/${t}_$1 b=$E/traces/${t}_run_$1 f v
  for f in layer1.proof layer2.proof $(cd $o 2>/dev/null && ls layer3.*.proof 2>/dev/null); do
    echo -e "$t\t$r\t$f\t$(sha $o/$f)\t$(stat -c %s $o/$f 2>/dev/null)" >> $E/hashes.tsv
  done
  v=$(grep -c "final verify, client .*: True" $b.log)
  echo -e "$t\t$r\tverified\t$v/$B" >> $E/hashes.tsv
  /usr/bin/python3 $Q/bin/e2e_parse.py $E >> $L/e2e_parse.log 2>&1
  du -sh $o >> $E/disk.log 2>/dev/null
  find $o -type f -size +64M -delete
  [ "$v" = "$B" ]
}
hash_of() { awk -F'\t' -v t=$1 -v r=$2 -v f=$3 '$1==t && $2==r && $3==f {h=$4} END {print h}' $E/hashes.tsv 2>/dev/null; }
mark() { echo "$*" >> $E/state; }
marked() { grep -qx "$*" $E/state 2>/dev/null; }

job_rec() {
  pairvars $1
  rm -f $c $c.bufs
  plain $E/logs/${t}_record.log env ZK_WD_SILENT=10800 python -m scripts.layer1_cached record $p $c || return 1
  local fp ref; fp=$(grep -h "structure fingerprint" $E/logs/${t}_record.log | awk '{print $NF}'); ref=$(q16_fp $t)
  prog "$t record: structure fingerprint $fp (q16 $ref: $([ "$fp" = "$ref" ] && echo equal || echo DIFFERENT)), $(grep -h 'Maximum resident' $E/logs/${t}_record.log | awk '{printf "peak RSS %.0f GiB", $NF/1048576}'), cache $(du -sh $c.bufs | cut -f1)"
}
job_prep() {
  pairvars $1
  rm -rf $pr $store
  traced $E/traces/${t}_prep env ZK_L1GPU=1 ZK_L1PREP=$pr python -m scripts.layer1_cached prove $p $c $store || return 1
  rm -rf $store
  local d ref; d=$(grep -h "layer-1 transcript sha256" $E/traces/${t}_prep.log | tail -1 | awk '{print $NF}'); ref=$(q16_ref $t prep)
  grep -q "layer-1 verify .*: True" $E/traces/${t}_prep.log || { prog "$t prep: LAYER-1 VERIFY FAILED"; return 2; }
  prog "$t prep: l1digest $d (q16 run 2 $ref: $([ "${d:0:16}" = "$ref" ] && echo equal || echo DIFFERENT)), $(grep -h 'Maximum resident' $E/traces/${t}_prep.log | awk '{printf "peak RSS %.0f GiB", $NF/1048576}'), prep $(du -sh $pr | cut -f1)"
  grep -h "\[writers\]\|writers.check\|WriterError\|setup (" $E/traces/${t}_prep.log | cut -c1-600 | sed "s/^/$t prep: /" | while read -r l; do prog "$l"; done
  [ "${d:0:16}" = "$ref" ] || { prog "$t prep: CHECK FAILED (layer-1 digest differs from q16)"; return 2; }
}
job_runa() {
  pairvars $1
  rm -rf $store $op $E/runs/${t}_a
  runcmd a; traced $E/traces/${t}_run_a "${RUNCMD[@]}" || return 1
  rm -rf $store
  post_run a || { prog "$t run_a: not every final proof verified"; return 2; }
  prog "$t run_a: layer1 $(hash_of $t a layer1.proof | cut -c1-16) layer2 $(hash_of $t a layer2.proof | cut -c1-16) verified $B/$B, outprep $(du -sh $op | cut -f1)"
  grep -h "\[writers\]\|writers.check\|WriterError\|setup (" $E/traces/${t}_run_a.log | cut -c1-600 | sed "s/^/$t run_a: /" | while read -r l; do prog "$l"; done
  local ok=1 line="$t hashes" f x ref
  for f in layer1.proof layer2.proof; do
    ref=$(q16_ref $t $f); x=$(hash_of $t a $f | cut -c1-16); line="$line $f q16=$ref a=$x"
    [ -n "$x" ] && [ "$x" = "$ref" ] || ok=0
  done
  prog "$line $([ $ok = 1 ] && echo '(equal to q16 run 2)' || echo 'MISMATCH')"
  [ $ok = 1 ] || { prog "$t CHECK FAILED: pair data kept for inspection"; return 2; }
  echo -e "$(date '+%F %T')\t$t\tcache $(du -sh $c.bufs | cut -f1)\tprep $(du -sh $pr | cut -f1)\toutprep $(du -sh $op | cut -f1)" >> $E/disk.log
  rm -rf $pr $op $store; rm -f $c $c.bufs
  prog "$t done: cache, prep, outprep deleted (df $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GiB)"
}
prefetch() {  # the pair's record cache, then its layer-1 and outer preparations, sequentially into the page cache
  local t0 f; t0=$(date +%s)
  for f in $c $c.bufs; do cat $f > /dev/null; done
  local t1; t1=$(date +%s)
  find $pr $op -type f -print0 | xargs -0 -P 8 -n 32 cat > /dev/null    # 8 streams (one stream: ~210 MB/s)
  prog "$t prefetch: cache $(du -sh $c.bufs | cut -f1) in $((t1 - t0))s, prep+outprep $(du -shc $pr $op | tail -1 | cut -f1) in $(( $(date +%s) - t1 ))s"
}
job_timed() {
  pairvars $1
  local mem; mem=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  prog "$t timed runs: alone on the machine (MemAvailable $mem GiB, load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr -d ' '))"
  prefetch
  local r
  for r in b c d; do
    marked "$t run_$r 0" && continue
    rm -rf $store $E/runs/${t}_$r
    runcmd $r; traced $E/traces/${t}_run_$r "${RUNCMD[@]}" || return 1
    rm -rf $store
    post_run $r || { prog "$t run_$r: not every final proof verified"; return 2; }
    mark "$t run_$r 0"
    prog "$t run_$r: $(/usr/bin/python3 $Q/bin/e2e_parse.py $E --line $t $r)"
  done
  local ok=1 line="$t hashes" f x ref
  for f in layer1.proof layer2.proof; do
    ref=$(q16_ref $t $f); line="$line $f q16=$ref"
    for r in a b c d; do
      x=$(hash_of $t $r $f | cut -c1-16); line="$line $r=$x"
      [ -n "$x" ] && [ "$x" = "$ref" ] || ok=0
    done
  done
  for f in $(awk -F'\t' -v t=$t '$1==t && $2=="b" && $3 ~ /^layer3/ {print $3}' $E/hashes.tsv | sort -u); do
    local nd=0; for r in a b c d; do [ "$(hash_of $t $r $f)" = "$(hash_of $t b $f)" ] || nd=$((nd + 1)); done
    line="$line $f: $((4 - nd))/4 runs equal to b (zero-knowledge layer, fresh randomness per proof: equal hashes not expected)"
  done
  prog "$line $([ $ok = 1 ] && echo '(all equal to q16 run 2)' || echo 'MISMATCH')"
  [ $ok = 1 ] || { prog "$t CHECK FAILED: pair data kept for inspection"; return 2; }
  echo -e "$(date '+%F %T')\t$t\tcache $(du -sh $c.bufs | cut -f1)\tprep $(du -sh $pr | cut -f1)\toutprep $(du -sh $op | cut -f1)" >> $E/disk.log
  rm -rf $pr $op $store; rm -f $c $c.bufs
  prog "$t done: cache, prep, outprep deleted (df $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GiB)"
}

# ------------------------------------------------------------------ Part 1
p1env() { export PYTHONPATH=$GB:$Q ZK_WD_SILENT=3600; }
job_p1() {    # job_p1 MODEL VARIANT
  local m=$1 v=$2 out=$Q/ppl/$1/$2 jobs="wiki:4096 wiki:16384"
  model $m; p1env; mkdir -p $out
  if [ $v = fo ] && ! grep -q " True$" $out/proofcheck.txt 2>/dev/null; then jobs="check:$F/${m}_1x4096.pkl,$F/${m}_1x16384.pkl $jobs"; fi
  plain $L/p1_${m}_$v.$A.log python -m q17scripts.ppl_long $v $out $jobs || return $?
  grep -h "RESULT\|proofcheck" $L/p1_${m}_$v.$A.log | sed "s/^/p1 $m $v: /" | while read -r l; do prog "$l"; done
}
job_p1x() {
  local m=$1 v=$2 out=$Q/ppl/$1/$2
  model $m; p1env
  plain $L/p1x_${m}_$v.$A.log python -m q17scripts.ppl_long $v $out pg19:16384:${Q17_PG19_NWIN:-32} || return $?
  grep -h "RESULT" $L/p1x_${m}_$v.$A.log | sed "s/^/p1x $m $v: /" | while read -r l; do prog "$l"; done
}

# ------------------------------------------------------------------ Part 2
job_p2() {    # job_p2 MODEL TASK VARIANT: scripts/acc.py as zkbench/acc (Qwen2.5) with ACC_GEN=1024 (Qwen3, paper)
  local m=$1 task=$2 v=$3 out=$Q/acc/$1 ck
  model $m; mkdir -p $out
  local envs=(ACC_OUT=$out ACC_DETAIL=1 ZK_WD_SILENT=3600)
  case $task in
    wiki) envs+=(ACC_MAXTOK=0);;
    mmlu) ck=$out/ckpt_${v}_mmlu.json
          if [ -f $ck ]; then   # a stop during json.dump leaves a broken checkpoint: fall back to the last good copy
            if python -c "import json,sys; json.load(open(sys.argv[1]))" $ck 2>/dev/null; then cp $ck $ck.good
            else prog "p2 $m mmlu $v: broken checkpoint, restored $ck.good"; cp $ck.good $ck; fi
          fi
          if [ $v = fo ] || grep -q "OutOfMemory\|out of memory" $L/p2_${m}_mmlu_$v.*.log 2>/dev/null; then envs+=(ACC_S2=3e7); fi;;
    gsm8k) envs+=(ACC_GEN=1024);;
  esac
  prog "p2 $m $task $v: settings ${envs[*]}"
  plain $L/p2_${m}_${task}_$v.$A.log env "${envs[@]}" python -m scripts.acc $v $task || return $?
  grep -h "^RESULT" $L/p2_${m}_${task}_$v.$A.log | cut -c1-400 | sed "s/^/p2 $m $task $v: /" | while read -r l; do prog "$l"; done
}

case $JOB in
  rec_*) job_rec ${JOB#rec_};;
  prep_*) job_prep ${JOB#prep_};;
  runa_*) job_runa ${JOB#runa_};;
  timed_*) job_timed ${JOB#timed_};;
  p1_summary) PYTHONPATH=$GB:$Q python -m q17scripts.ppl_summary $Q/ppl $Q/ppl/summary.json > $Q/ppl/summary.txt 2>&1 && cat $Q/ppl/summary.txt >> $L/summaries.log;;
  p1x_summary) PYTHONPATH=$GB:$Q python -m q17scripts.ppl_summary $Q/ppl $Q/ppl/summary_pg19.json > $Q/ppl/summary_pg19.txt 2>&1;;
  p1_*|p1x_*) set -- ${JOB//_/ }; if [ $1 = p1 ]; then job_p1 $2 $3; else job_p1x $2 $3; fi;;
  p2_summary) PYTHONPATH=$GB:$Q python -m q17scripts.acc_se $Q/acc > $Q/acc/summary.txt 2>&1;;
  p2_*) set -- ${JOB//_/ }; job_p2 $2 $3 $4;;
  e2e_summary) /usr/bin/python3 $Q/bin/e2e_parse.py $E > $E/summary.txt 2>&1;;
  h5_summary) grep -E "writers|WriterError|hashes|setup \\(" $Q/progress > $Q/h5_summary.txt;;
  *) echo "unknown job $JOB"; exit 9;;
esac
r=$?
exit $r
