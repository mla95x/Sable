#!/bin/bash
# realcheck.sh PAIR MODEL: record PAIR's layer 1 with the k8-qwen snapshot (/tmp/k8-new), then realcheck.py
S=/tmp/claude-1001/-home-tomer/6458927e-daa2-4810-a11c-d7aae3b61f7c/scratchpad
t=$1
export PATH=/home/moonmath/venvs/sable-zk/bin:$PATH PYTHONPATH=. PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export HF_HUB_CACHE=/home/moonmath/.cache/huggingface/hub SABLE_DATA=/home/moonmath/.cache/huggingface ZK_HASH=poseidon2
FO=/home/moonmath/zkbench/fo
case $2 in
  q25) export SABLE_ARCH=Qwen/Qwen2.5-32B-Instruct SABLE_FO_MODEL=$FO/llm_sumcheck_qwen32b_FO.pt;;
  q3)  export SABLE_ARCH=Qwen/Qwen3-32B SABLE_FO_MODEL=$FO/sable_qwen3_32b_FO_qks.pt;;
  a3b) export SABLE_ARCH=Qwen/Qwen3-30B-A3B SABLE_FO_MODEL=$FO/sable_qwen3_30b_a3b_FO_qks.pt;;
esac
mkdir -p $S/real
cd /tmp/k8-new
c=$S/real/cache_$t.pkl
if [ ! -f $c.done ]; then
  /usr/bin/time -v nice -n 5 python -m scripts.layer1_cached record /home/moonmath/zkbench/q16/chains/$t $c > $S/real/${t}_record.log 2>&1 && touch $c.done || exit 1
fi
/usr/bin/time -v nice -n 5 python $S/realcheck.py /home/moonmath/zkbench/q16/chains/$t $c > $S/real/${t}_check.log 2>&1
