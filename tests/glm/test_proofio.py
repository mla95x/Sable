"""The proof byte format (zk/proofio.py): a round trip keeps every message (shapes, canonical values,
byte messages), and malformed input (truncated, trailing bytes, a value >= p, a wrong tag or magic, an
oversized shape) raises ValueError."""
import struct
import numpy as np
from zk import proofio
from zk.field import P


def main():
    rng = np.random.default_rng(0)
    msgs = [rng.integers(0, P, (3, 4)), b"\x00\x01cap bytes", rng.integers(0, P, 7), np.zeros((2, 0), np.int64),
            rng.integers(-5, 5, (2, 2, 2)), b""]
    out = proofio.loads(proofio.dumps(msgs))
    assert len(out) == len(msgs)
    for a, b in zip(msgs, out):
        if isinstance(a, bytes):
            assert a == b
        else:
            assert b.shape == np.shape(a) and np.array_equal(b, np.asarray(a) % P)
    print("round trip: ok")
    good = proofio.dumps(msgs)
    bad = {
        "truncated": good[:-3],
        "trailing bytes": good + b"\x00",
        "magic": b"X" + good[1:],
        "tag": good[:12] + b"\x07" + good[13:],
        "value >= p": proofio.MAGIC + struct.pack("<IBBQ", 1, 1, 1, 1) + struct.pack("<I", P),
        "oversized shape": proofio.MAGIC + struct.pack("<IBBQ", 1, 1, 1, 1 << 60),
    }
    for name, b in bad.items():
        try:
            proofio.loads(b)
        except ValueError:
            print(f"{name}: rejected")
            continue
        raise AssertionError(f"{name}: accepted")

    # proofs with forks (dump_proof / load_proof)
    pf = {"msgs": msgs[:2], "forks": {b"L0": {"msgs": msgs[2:], "forks": {}},
                                      b"M0": {"msgs": [], "forks": {b"x": {"msgs": msgs[:1], "forks": {}}}}}}

    def same(x, y):
        assert len(x["msgs"]) == len(y["msgs"]) and list(x["forks"]) == list(y["forks"])
        for a, b in zip(x["msgs"], y["msgs"]):
            assert a == b if isinstance(a, bytes) else (b.shape == np.shape(a) and np.array_equal(b, np.asarray(a) % P))
        for k in x["forks"]:
            same(x["forks"][k], y["forks"][k])
    good = proofio.dump_proof(pf)
    same(pf, proofio.load_proof(good))
    print("fork round trip: ok")
    deep = {"msgs": [], "forks": {}}
    for _ in range(proofio.MAX_DEPTH + 1):
        deep = {"msgs": [], "forks": {b"f": deep}}
    rep = proofio.MAGIC2 + struct.pack("<II", 0, 2) + (struct.pack("<I", 1) + b"a" + struct.pack("<II", 0, 0)) * 2
    bad = {"fork truncated": good[:-2], "fork trailing": good + b"\x00", "flat magic": proofio.MAGIC + good[8:],
           "too deep": proofio.dump_proof(deep), "repeated label": rep}
    for name, b in bad.items():
        try:
            proofio.load_proof(b)
        except ValueError:
            print(f"{name}: rejected")
            continue
        raise AssertionError(f"{name}: accepted")


def test_proofio():
    main()


if __name__ == "__main__":
    main()
