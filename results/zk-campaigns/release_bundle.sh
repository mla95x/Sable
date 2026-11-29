#!/bin/bash
# Copy the campaign logs, step records, queue scripts and table-extraction scripts the zk-Sable paper's numbers come from
# into the repository (results/zk-campaigns/), for the code-and-logs release (paper: Availability). Small files only
# (no proofs, caches or model files). Run at release time, after q17. Usage: release_bundle.sh REPO
set -e
R=${1:?repo}; D=$R/results/zk-campaigns; Z=/home/moonmath/zkbench
mkdir -p $D
cp_tree() { local src=$1 dst=$2; shift 2; mkdir -p $dst; (cd $src && find . -type f "$@" -size -50M -print0 | cpio -0pdm --quiet $dst); }
cp_tree $Z/q16 $D/q16 \( -path ./logs/\* -o -path ./logs-run1-20261126/\* -o -path ./paper/\* -o -name progress -o -name queue.sh -o -name disk.log -o -name '*.jsonl' -o -name state \)
for d in wreuse timing handover.log acc; do
  if [ -d $Z/$d ]; then cp_tree $Z/$d $D/$d \( -name '*.log' -o -name '*.json' -o -name '*.jsonl' -o -name progress -o -name '*.sh' -o -name '*.npz' \); else cp $Z/$d $D/ 2>/dev/null || true; fi
done
[ -d $Z/q17 ] && cp_tree $Z/q17 $D/q17 \( -path ./bin/\* -o -path ./q17scripts/\* -o -path ./paper/\* -o -name README.md -o -name progress -o -name '*.json' -o -name '*.tsv' -o -name '*.log' -o -name '*.out' -o -name run.sh -o -name sched.conf \)
cp $Z/release_bundle.sh $D/
du -sh $D; find $D -type f | wc -l
