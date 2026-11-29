"""The prover's proof-of-work rule (devtr.p2_grind, circuit=True) skips nonces that squeeze the element
p - 1: the verifier accepts it (its low 24 bits are 0), but a recursive layer cannot decompose it, since
the decomposition bounds the high part by 126 (zk/recur/p2chip.py).  Run with ZK_HASH=poseidon2."""
import numpy as np
from zk.field import P
from zk import devtr
from zk.b3s import P2Sponge


def squeezed(sp, nonce, k):
    c = sp.copy()
    c.absorb(int(nonce).to_bytes(8, "little"))
    return c.challenge(k)


def main(states=1500, bits=24):
    hit = 0
    for s in range(states):
        sp = P2Sponge(b"grind-test-%d" % s)
        old = devtr.p2_grind(sp.st, bits, circuit=False)
        new = devtr.p2_grind(sp.st, bits)
        assert sp.grind_ok(old, bits) and sp.grind_ok(new, bits)          # the verifier accepts both
        e = int(squeezed(sp, new, 1)[0])
        assert e % (1 << bits) == 0 and e != P - 1
        if old != new:
            assert new > old and int(squeezed(sp, old, 1)[0]) == P - 1    # only p - 1 is skipped
            hit += 1
        if hit >= 3:
            break
    assert hit >= 1, "no state whose first nonce squeezes p - 1 (expected 1 in 128)"
    # a 30-bit proof of work: 24 bits of one element and 6 of the next
    sp = P2Sponge(b"grind-test-30")
    n = devtr.p2_grind(sp.st, 30)
    e = squeezed(sp, n, 2)
    assert sp.grind_ok(n, 30) and e[0] % (1 << 24) == 0 and e[1] % 64 == 0 and P - 1 not in e.tolist()
    print(f"grind: ok ({hit} skipped nonces in {s + 1} states)")


if __name__ == "__main__":
    main()
