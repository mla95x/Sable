# GLM recursion ablations, 1 x 4K, glm53-zk 96944ee (one request per process)

| Process | Offset | Request (s) | Structure load (s) | L1 build (s) | L1 prove (s) | L2 build (s) | L2 prove (s) | L3 build+prove (s) | Poseidon2 permutation evaluation, first layer build (s) |
|---|---|---|---|---|---|---|---|---|---|
| warm | 20480 | 1785 | 165 | 771 | 53 | 17 | 7 | 3.9 | 1.6 |
| noprepram | 4096 | 324 | 108 | 106 | 57 | 13 | 7 | 5.7 | 1.6 |
| noprepram | 20480 | 281 | 97 | 78 | 57 | 13 | 7 | 2.7 | 1.6 |
| nop2ord | 4096 | 324 | 91 | 124 | 55 | 17 | 7 | 5.9 | 11.3 |
| nop2ord | 20480 | 314 | 97 | 101 | 56 | 20 | 7 | 3.9 | 11.2 |
| warmctl | 20480 | 1609 | 102 | 783 | 60 | 16 | 7 | 2.9 | 1.6 |
| ctl | 4096 | 314 | 95 | 109 | 51 | 16 | 7 | 5.8 | 1.6 |
| ctl | 20480 | 286 | 99 | 80 | 55 | 16 | 7 | 2.9 | 1.6 |
