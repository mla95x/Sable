"""Recorded equality checks bind the traced value (2026-11-21 audit, S1): a verifier check written with a plain copy,
tuple(int(x) for x in v) != F.c(fin), recorded the assertion (fin, fin) and left v unconstrained; the recorder now
refuses it, and comparing the traced value records (v, fin).  CPU only; runs with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np

D = 4


def _record(mode):
    from zk.fe import fe
    from zk.field import P
    from zk import transcript as T
    from zk.recur import trx
    vn = []

    def protocol(tr, rng=None):
        F = fe(4)
        tr.absorb(b"recorded equality")
        x = F.c(tr.send(None if rng is None else rng.integers(0, P, 4)))
        c = F.c(tr.challenge())
        v = F.mul(x, c)
        vn.append(getattr(v, "n", None))
        fin = F.c(tr.send(None if rng is None else np.array(v)))
        bad = (tuple(int(z) for z in v) != fin) if mode == "plain" else (v != fin)
        if bad:
            raise ValueError("mismatch")

    tr = T.Transcript(b"receq", D)
    protocol(tr, np.random.default_rng(1))
    vn.clear()
    rt = trx.record(lambda: protocol(T.Transcript(b"receq", D, msgs=tr.msgs)))
    return rt.alg.asserts, vn[-1]


def _record_vocab():
    """mle_pub of the traced vocabulary indicator (zk/glmproof.py "one-hot of targets"): 4 blocks of 4, targets in
    blocks 0 and 2 only.  The plain copy mle_pub made (% P) resolved the empty blocks' zeros to constants, so the
    recorded check held only for proofs whose targets left the same blocks empty (2026-11-22)."""
    from zk.fe import fe
    from zk import transcript as T, mlepub
    from zk.llm import mle_pub
    from zk.field import fred
    from zk.recur import trx
    ys, cb, Kv = [1, 9], 2, 4

    def protocol(tr, honest=None):
        F = fe(4)
        tr.absorb(b"vocab")
        pt = np.stack([np.array(F.c(tr.challenge())) for _ in range(cb + 1)], axis=1)
        exp = mle_pub(None, lambda: mlepub.vocab_indicator(pt, ys, cb, Kv, "eq"), None)
        got = tr.send(None if honest is None else exp.T.copy()).T
        if not np.array_equal(fred(exp), fred(np.asarray(got))):
            raise ValueError("one-hot of targets")

    tr = T.Transcript(b"vocab", D)
    protocol(tr, honest=True)
    rt = trx.record(lambda: protocol(T.Transcript(b"vocab", D, msgs=tr.msgs)), statement={"y": ys})
    return rt.alg


def _checks():
    g = _record_vocab()
    consts = [a for a in g.asserts if any(g.ops[n][0] == "const" for n in a)]
    assert len(g.asserts) >= 4 and not consts, (g.asserts, consts)
    print("vocabulary indicator: every block bound to a traced node", g.asserts)
    asserts, v = _record("traced")
    assert any(v in a for a in asserts) and all(a != b for a, b in asserts), asserts
    print("traced comparison: v bound", asserts)
    try:
        _record("plain")
    except RuntimeError as e:
        print("plain copy: refused by the recorder:", str(e)[:60])
    else:
        raise AssertionError("a plain-copy comparison was recorded (it binds nothing)")


def test_rec_eq():
    env = dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_rec_eq()
