#!/bin/bash
# q17 supervisor entry (systemd user unit zk-queue11; resumes at boot while q17/ACTIVE exists).
# Waits for zkbench/timing to finish, makes sure the watchdog runs, then runs the scheduler (bin/sched.py), which
# starts the jobs (bin/job.sh) under the user's scheduling rules of 2026-11-28. See README.md.
Q=/home/moonmath/zkbench/q17
exec 9>$Q/lock; flock -n 9 || { echo "already running"; exit 0; }
[ -f $Q/ACTIVE ] || { echo "not active"; exit 0; }
until grep -q "== done" /home/moonmath/zkbench/timing/progress 2>/dev/null; do sleep 60; done
/home/moonmath/zkbench/watchdog/start.sh >/dev/null
cd /home/moonmath/Sable-gpubuild
echo "== start $(date '+%F %T') boot $(uptime -s) commit $(git rev-parse --short HEAD), $(git status --porcelain zk scripts | wc -l) uncommitted in zk/ scripts/" >> $Q/progress
/usr/bin/python3 -u $Q/bin/sched.py &
sp=$!
trap 'kill -TERM $sp; wait $sp; exit 143' TERM INT
wait $sp
r=$?
[ $r = 0 ] && rm -f $Q/ACTIVE
exit $r
