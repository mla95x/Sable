"""The native verifier's check of the LogUp chunk-assignment message (zk/logup.py parse_assign, check_assign; called
by glmproof.py and llm.py): chunk indices must be exactly 0..n-1 with every chunk used, and the message must be the
canonical encoding of the assignment.  A verifier that bounds the indices by the number of lookups only accepts an
inflated chunk count (an unused chunk, a multiplicity column no lookup reads), a gap, and other spellings of the same
assignment (a repeated lookup line, "01" for 1).  CPU:

  python -m tests.test_assign_check            # this tree: the forgeries are refused
  PYTHONPATH=<a tree without check_assign> python tests/test_assign_check.py    # control: accepted"""
import os
import sys

sys.path.insert(0, os.environ.get("PYTHONPATH", "").split(":")[0] or os.getcwd())


def base_verifier(b):
    """The verifier's lines without check_assign (parse_assign and the lookup-count bound), but for the return."""
    from zk import logup
    assign = logup.parse_assign(b)
    chunks = list(assign.values())
    if chunks and (min(chunks) < 0 or max(chunks) >= len(chunks)):
        raise ValueError("lookup chunk assignment: chunk index out of range")
    return 1 + max(chunks, default=-1)


def verifier(b):
    from zk import logup
    return logup.check_assign(logup.parse_assign(b))


def main():
    from zk import logup
    fixed = hasattr(logup, "check_assign")
    ch = logup.Chunks.__new__(logup.Chunks)          # the prover's encoding (no device state needed)
    ch.assign = {("L0.attn", 0): 0, ("L0.attn", 3): 0, ("L1.mlp", 1): 1, ("fin", 2): 1}
    honest = ch.assign_bytes()
    old = ("\n".join(f"{d}\t{l}\t{c}" for (d, l), c in ch.assign.items())).encode()
    assert honest == old, "the prover's assignment bytes changed"
    v = verifier if fixed else base_verifier
    assert v(honest) == 2 and base_verifier(honest) == 2
    print(f"{'fixed' if fixed else 'CONTROL (the code before the pin)'}: honest assignment accepted, 2 chunks")
    forged = {
        "inflated chunk count (chunk 1 unused, nchk 3)": b"L0.attn\t0\t0\nL0.attn\t3\t0\nL1.mlp\t1\t2\nfin\t2\t2",
        "chunk 0 unused": b"L0.attn\t0\t1\nL0.attn\t3\t1\nL1.mlp\t1\t2\nfin\t2\t2",
        "integer spelled 01": b"L0.attn\t0\t0\nL0.attn\t03\t0\nL1.mlp\t1\t1\nfin\t2\t1",
        "a lookup line repeated": honest + b"\nfin\t2\t1",
    }
    for name, b in forged.items():
        try:
            n = v(b)
            res = f"accepted (nchk {n})"
            ok = not fixed
        except ValueError as e:
            res = f"refused: {e}"
            ok = fixed
        print(f"  {name}: {res}")
        assert ok, name
    print("fixed: every forgery refused by the native verifier" if fixed else
          "CONTROL: the code before the pin accepts every forgery")


def test_assign_check():
    main()


if __name__ == "__main__":
    main()
