"""Pinned byte messages in layer 1 (docs/zk/assignment-pin.md): a verifier that parses two byte messages in Python
(a limb-mode one like the GLM layout and the LogUp assignment, n % 4 != 0, and a word-mode one, n % 4 == 0) calls
p2rec.pin_bytes after reading each; the recorded p2chip domains (host_check) must hold on the honest proof and fail at
the pinned rows (p2limb / p2words) on forged proofs whose prover sent changed bytes (re-signed: the native transcript
absorbs the changed bytes, so every later challenge and message is consistent with them).  Forgeries: one changed byte
of each message, a message 4 bytes longer, one 1 byte shorter (limb mode), one 1 byte shorter from word mode (the mode
changes).  Control (ZK_PIN_CONTROL=1 or a tree without pin_bytes): the one-byte forgeries pass every
constraint and balance every memory (the bug).  Also: pin_bytes refuses bytes it did not just read, the plan refuses a
pin that does not cover its message, and segrec.merge_pins keeps fork pins and refuses conflicts.  CPU, runs in a
subprocess with ZK_HASH=poseidon2:

  CUDA_VISIBLE_DEVICES= python -m tests.test_pin_bytes"""
import os
import subprocess
import sys
import numpy as np

LIMB = b"emb\t0\t0\nmlp\t1\t1\nattn\t2\t0"          # 24 bytes: made limb mode below (n % 4 != 0)
LIMB = LIMB + b"\n"                                   # 25 bytes
WORD = b"layout|{\"queries\": 64, \"g\": 19} "        # 32 bytes: n % 4 == 0 (asserted)


def protocol(tr, msgs=None, rng=None):
    """Prover (msgs: the two byte messages it sends) or verifier (msgs None)."""
    from zk.field import P
    from zk.recur_glm import p2rec
    pin = getattr(p2rec, "pin_bytes", None) if os.environ.get("ZK_PIN_CONTROL") != "1" else None
    prover = rng is not None
    tr.absorb(b"pin|")
    tr.send(rng.integers(0, P, 5) if prover else None)
    a = tr.challenge()
    out = []
    for k in range(2):
        b = tr.send_bytes(msgs[k] if prover else None)
        if not prover:
            if pin is not None:
                pin(tr, b)
            out.append(len(bytes(b).split(b"\t")))      # Python structure from the bytes (as parse_assign)
    c = tr.challenge(2)
    tr.send(rng.integers(0, P, (3, 4)) if prover else None)
    d = tr.challenge_base(3)
    return a, c, d, out


def _domains(plan, msgs, draws):
    from zk.recur_glm import p2chip as PC, trxchip as X
    from zk import domain as dm
    W = PC.witness(plan, msgs)
    doms = PC.domains(plan, W)
    # stand-in for the algebra chip: it reads every challenge with the value the proof was made with (draws: the
    # native challenges of the proof's own transcript; a forged proof is re-signed, so they are consistent with it)
    rows = [(di, m, v) for di, vals in enumerate(draws) for m, v in enumerate(vals)]
    d = dm.Domain("chalread", max(2, (len(rows) - 1).bit_length()), 1)
    A = np.zeros((1 << d.n, 3), dtype=np.int64)
    act = np.zeros(1 << d.n, dtype=np.int64)
    A[:len(rows)], act[:len(rows)] = rows, 1
    pub = X._pub(d, True)
    d.lookup(PC.CHAL_TAG, pub("d", A[:, 0]), pub("m", A[:, 1]), pub("v", A[:, 2]), num=pub("a", act), dynamic=True)
    return doms + [d], W


def _native_draws(msgs_pair, seed):
    """The prover's proof (its messages) and its native challenges, one list per draw (challenge_base calls)."""
    from zk.transcript import Transcript
    draws = []
    o = Transcript.challenge_base

    def cb(self, k=1):
        out = o(self, k)
        draws.append([int(x) for x in np.asarray(out).reshape(-1)])
        return out
    Transcript.challenge_base = cb
    try:
        tr = Transcript(b"pin-test", 4)
        protocol(tr, msgs_pair, np.random.default_rng(seed))
    finally:
        Transcript.challenge_base = o
    return tr.msgs, draws


def _checks():
    from zk import transcript as T
    from zk.recur_glm import trx, p2chip as PC, trxchip as X, p2rec as R
    control = os.environ.get("ZK_PIN_CONTROL") == "1" or not hasattr(R, "pin_bytes")
    assert len(WORD) % 4 == 0 and len(LIMB) % 4 != 0
    assert R.encode(LIMB)[0] == 2 * len(LIMB) + 1 and R.encode(WORD)[0] == 2 * len(WORD)
    honest, hdraws = _native_draws((LIMB, WORD), 5)
    rt = trx.record(lambda: protocol(T.Transcript(b"pin-test", 4, msgs=honest)))
    plan = PC.Plan(rt, coverage_check=False)   # synthetic: two field messages nothing reads, no algebra chip
    X.HOST[0] = True
    print(f"{'CONTROL (no pins)' if control else 'pinned'}: {plan.N} permutations, pinned messages "
          f"{sorted(plan.pinned)}")
    fails, unb = X.host_check(_domains(plan, honest, hdraws)[0])
    assert not fails and not unb, (fails[:5], list(unb.items())[:5])
    print("honest: every constraint holds, every memory balances")

    def flip(b, i):
        b = bytearray(b)
        b[i] ^= 1
        return bytes(b)
    cases = [("limb msg, one byte", (flip(LIMB, 20), WORD), True),
             ("word msg, one byte", (LIMB, flip(WORD, 9)), True),
             ("limb msg, 4 bytes longer", (LIMB + b"\tx\t1", WORD), False),
             ("limb msg, 1 byte shorter", (LIMB[:-1], WORD), False),
             ("word msg, 1 byte shorter (mode changes)", (LIMB, WORD[:-1]), False)]
    for name, pair, same_len in cases:
        forged, fdraws = _native_draws(pair, 5)
        protocol(T.Transcript(b"pin-test", 4, msgs=forged))       # the native verifier itself accepts it
        doms, W = _domains(plan, forged, fdraws)
        fails, unb = X.host_check(doms)
        where = sorted({f[0] for f in fails})
        print(f"forged ({name}): {len(fails)} failing constraints {where}, {len(unb)} unbalanced tuples")
        if control:
            if same_len:                                           # the bug: layer 1 accepts
                assert not fails and not unb, (name, fails[:5])
            continue
        assert fails, name
        pinned_dom = "p2limb" if len(pair[0]) != len(LIMB) or pair[0] != LIMB else "p2words"
        last = {d.name: len(d.constraints) - 1 for d in doms}
        assert (pinned_dom, last[pinned_dom]) in fails, (name, fails)    # the pin constraint (each domain's last)
    if control:
        print("CONTROL: the one-byte forgeries pass layer 1's constraints (bug reproduced)")
        return
    print("every forgery fails at the pinned rows")

    # pin_bytes refuses bytes it did not just read; the plan refuses a pin that does not cover its message
    def bad():
        tr = T.Transcript(b"pin-test", 4, msgs=honest)
        tr.absorb(b"pin|")
        tr.send(None)
        tr.challenge()
        tr.send_bytes(None)
        R.pin_bytes(tr, b"something else")
    try:
        trx.record(bad)
        raise AssertionError("pin_bytes accepted bytes it did not read")
    except RuntimeError as e:
        print(f"pin_bytes refuses other bytes: {e}")
    sh = rt.sh
    m = max(sh.pinned)
    keep = sh.pinned[m]
    sh.pinned[m] = np.concatenate([keep, [0]])
    try:
        PC.Plan(rt)
        raise AssertionError("a pin longer than its message passed")
    except RuntimeError as e:
        print(f"plan refuses a partial pin: {e}")
    finally:
        sh.pinned[m] = keep


def _merge_checks():
    from zk.recur_glm import segrec
    v = lambda *x: np.array(x, dtype=np.int64)
    seg0 = dict(order=[((), 0), ((), 1)], pinned={1: v(7, 8)})
    seg1 = dict(order=[((), 0), ((), 1), ((b"L0",), 0)], pinned={1: v(7, 8), 2: v(9)})
    owner = {b"L0": 1}
    mmap = [np.array([0, 1]), np.array([0, 1, 2])]
    out = segrec.merge_pins([seg0, seg1], owner, mmap)
    assert sorted(out) == [1, 2] and np.array_equal(out[2], v(9)), out
    seg1b = dict(seg1, pinned={1: v(7, 9)})
    try:
        segrec.merge_pins([seg0, seg1b], owner, mmap)
        raise AssertionError("conflicting main pins merged")
    except RuntimeError:
        pass
    print("segrec.merge_pins: fork pins kept under the merged index, conflicting pins refused")


def test_pin_bytes():
    env = dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)
    env["ZK_PIN_CONTROL"] = "1"
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
        if os.environ.get("ZK_PIN_CONTROL") != "1":
            from zk.recur_glm import segrec
            if hasattr(segrec, "merge_pins"):
                _merge_checks()
    else:
        test_pin_bytes()
        print("pinned byte messages: honest passes, forgeries fail at the pins, the control accepts them")
