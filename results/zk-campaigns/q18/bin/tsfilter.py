#!/usr/bin/python3 -u
"""Timestamp filter: each input line is written to OUT prefixed with the wall-clock time of its arrival (epoch seconds,
3 decimals) and a space.  Fed by `tail -n +1 -F --pid=PID LOG` so the program's own output goes to LOG unchanged."""
import sys
import time
out = open(sys.argv[1], "ab", buffering=0)
for line in iter(sys.stdin.buffer.readline, b""):
    out.write(b"%.3f " % time.time() + line)
