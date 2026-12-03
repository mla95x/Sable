"""The Poseidon2 transcript (ZK_HASH=poseidon2: zk/cuda/p2s.cuh, fixed per process, so the checks run
in a subprocess): the library's permutation equals zk/poseidon2.py, the message encoding separates
field words from other bytes and lengths, challenges are field elements, the GPU proof of work
passes the host check, and the device transcript (DevTr, fused sumcheck rounds) equals the host one."""
import os
import subprocess
import sys


def _checks():
    import numpy as np
    from zk import b3s, poseidon2 as P2
    from zk.field import P
    from zk.mhash import TR_P2
    from zk.transcript import Transcript
    assert TR_P2
    x = np.random.default_rng(0).integers(0, P, (50, 16))
    assert np.array_equal(b3s.p2_permute(x), P2.permute(x))

    def state(*msgs):
        t = Transcript(b"enc", 4)
        for m in msgs:
            t.absorb(m)
        return t.h.copy().challenge(4).tolist()
    w = np.array([5, 7], dtype="<u4").tobytes()
    variants = [state(w), state(w[:4], w[4:]), state(w + b"\0"), state(w[:7]), state(b""),
                state(np.array([P], dtype="<u4").tobytes()), state(np.array([P - 1], dtype="<u4").tobytes())]
    assert len({tuple(v) for v in variants}) == len(variants)
    t = Transcript(b"chal", 4)
    c = t.challenge(16)
    assert c.shape == (4, 16) and c.min() >= 0 and c.max() < P
    q = t.challenge_bits(20, 100)
    assert q.min() >= 0 and q.max() < 1 << 20
    for bits in (0, 6, 14):
        t.grind_bytes(bits)
    v = Transcript(b"chal", 4, msgs=t.msgs)
    v.challenge(16), v.challenge_bits(20, 100)
    assert all(v.verify_grind_bytes(b) for b in (0, 6, 14))
    bad = list(t.msgs)
    bad[-1] = (int.from_bytes(bad[-1], "little") + 1).to_bytes(8, "little")
    v = Transcript(b"chal", 4, msgs=bad)
    v.challenge(16), v.challenge_bits(20, 100)
    assert not all(v.verify_grind_bytes(b) for b in (0, 6, 14))
    from tests.test_devtr import test_device_transcript
    test_device_transcript()


def test_p2_transcript():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_p2_transcript()
        print("Poseidon2 transcript: encoding, challenges, grinding, device = host")
