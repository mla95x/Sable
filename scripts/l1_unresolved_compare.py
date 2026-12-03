"""The random-looking constants a segmented layer-1 recording left unlinked (scripts/glm_layer1_seg.py merge writes
CACHE.unresolved.json), compared between two recordings of one shape made from different main proofs: a genuine
constant of the verifier is the same in both, a value of the recorded proof that lost its link to the message or
challenge it came from differs (e.g. a value linked by value instead of by position).

Also every constant with its count (CACHE.consts.json, small values included) when both recordings have it.

  python -m scripts.l1_unresolved_compare A.cache B.cache      exit 1 if the recordings' constants differ"""
import json
import os
import sys


def load(path):
    p = path if path.endswith(".json") else path + ".unresolved.json"
    return {tuple(v): n for v, n in json.load(open(p))}


def main(a, b):
    A, B = load(a), load(b)
    only_a, only_b = set(A) - set(B), set(B) - set(A)
    diff_n = [v for v in set(A) & set(B) if A[v] != B[v]]
    print(f"{a}: {sum(A.values()):,} constants ({len(A):,} values); {b}: {sum(B.values()):,} ({len(B):,} values)")
    print(f"only in the first: {len(only_a)} values, only in the second: {len(only_b)}, different counts: {len(diff_n)}")
    for v in sorted(only_a)[:5]:
        print("  first only:", v, A[v])
    for v in sorted(only_b)[:5]:
        print("  second only:", v, B[v])
    ok = not only_a and not only_b and not diff_n
    ca, cb = (x[:-len(".unresolved.json")] if x.endswith(".unresolved.json") else x for x in (a, b))
    if os.path.exists(ca + ".consts.json") and os.path.exists(cb + ".consts.json"):
        # every constant with its count, small values too (e.g. a plain copy's zero kept as a constant)
        CA, CB = ({tuple(v): n for v, n in json.load(open(c + ".consts.json"))} for c in (ca, cb))
        dif = sorted(v for v in set(CA) | set(CB) if CA.get(v, 0) != CB.get(v, 0))
        print(f"all constants: {sum(CA.values()):,} / {sum(CB.values()):,} ({len(CA):,} / {len(CB):,} distinct (D, value)),"
              f" {len(dif)} with different counts")
        for v in dif[:8]:
            print("  (D, value)", v, CA.get(v, 0), CB.get(v, 0))
        ok = ok and not dif
    else:
        print("all constants: not compared (no .consts.json)")
    print("the same constants: genuine" if ok else "DIFFERENT: values of the recorded proofs left as constants")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
