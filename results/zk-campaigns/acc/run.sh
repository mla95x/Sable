#!/bin/bash
# Accuracy of the Qwen2.5-32B F_O that the zk paper proves (zkbench/fo/llm_sumcheck_qwen32b_FO.pt, sha256 837c0afa...),
# which differs from the file of the Sable paper's accuracy table (bd435af8..., first machine). The two Qwen3 F_O files
# equal the first machine's (fo_sha256.txt), so their accuracy is the Sable paper's. Same programs and sets as
# Sable-prover/results/rev2026-10 (WikiText-2 full split, 145 windows) and results/acc_* (MMLU 14,042, GSM8K 1,319).
set -u
A=/home/moonmath/zkbench/acc
cd /home/moonmath/Sable-gpubuild
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/home/moonmath/.cache/huggingface/hub SABLE_DATA=/home/moonmath/.cache/huggingface
export SABLE_ARCH=Qwen/Qwen2.5-32B-Instruct SABLE_FO_MODEL=/home/moonmath/zkbench/fo/llm_sumcheck_qwen32b_FO.pt
echo "== start $(date '+%F %T') commit $(git rev-parse --short HEAD) fo $(sha256sum $SABLE_FO_MODEL | cut -c1-16)" >> $A/progress
st() { grep -q "^$1 0$" $A/state 2>/dev/null; }
run() { local n=$1; shift; st $n && return 0; echo "$(date '+%F %T') $n start" >> $A/progress
  /usr/bin/time -v "$@" > $A/$n.log 2>&1; local r=$?; echo "$n $r" >> $A/state; echo "$(date '+%F %T') $n exit $r" >> $A/progress; return $r; }
touch $A/state $A/RUNNING
while pgrep -f 'tests[.]test_faults' >/dev/null; do sleep 30; done      # a harness GPU job (2026-11-25 conflict)
run wiki_fo   python -m scripts.acc_attribution $A/wiki fo
run wiki_bf16 python -m scripts.acc_attribution $A/wiki bf16
run mmlu_fo   env ACC_OUT=$A python -m scripts.acc fo mmlu
run gsm8k_fo  env ACC_OUT=$A python -m scripts.acc fo gsm8k
for n in wiki_fo wiki_bf16 mmlu_fo gsm8k_fo; do st $n || { echo "$(date '+%F %T') not done: $n" >> $A/progress; exit 1; }; done
echo "== DONE $(date '+%F %T')" >> $A/progress
rm -f $A/RUNNING
