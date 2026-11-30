"""The fail-closed coverage check of recordings (p2chip.coverage, docs/zk/setup-checks.md; as the Qwen pipeline's
check): every element of every message the recorded verifier reads is read by a check
other than a sponge; exempt caps, proof-of-work nonces and pinned messages; absorbed half-word byte messages pinned.
Host only (CUDA_VISIBLE_DEVICES=, ZK_HASH=poseidon2):

  synthetic   tests/test_p2chip.protocol: exactly its two field messages that nothing reads are reported (the
              recorded leaf values and path siblings are read by the Merkle permutations, the caps and the nonce are
              exempt); tests/test_algchip.protocol: nothing (every message element reaches the algebra chip)
  pins        tests/test_pin_bytes.protocol (a limb-mode and a word-mode byte message the verifier parses in
              Python): pinned, only its two unread field messages are reported; without the pins (pin_bytes a
              no-op) the limb message is reported as an unpinned half-word byte
              message and the word message as unread, and Plan refuses the record
  forgery     without the pins, the coverage check is what stops the record: test_pin_bytes's control shows the
              forged byte messages then satisfy every layer-1 constraint; here Plan(coverage on) raises and the
              control (coverage a no-op) builds the plan
  segmented   segrec.merge_forms maps forms, absorbed and nonce messages to merged indices by owner, refuses a
              message with two forms, and a merged recording without forms (segments recorded without them) is
              refused by coverage
  stale       a recording whose permutation list has no sponge tags is refused"""
import os
import subprocess
import sys
import numpy as np


def _record(proto, label, seed, **kw):
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur_glm import trx
    tr = Transcript(label, 4)
    proto(tr, np.random.default_rng(seed))
    return trx.record(lambda: proto(T.Transcript(label, 4, msgs=tr.msgs)), **kw), tr.msgs


def _report(rt):
    from zk.recur_glm import p2chip as PC, algchip as AC
    try:
        ap = AC.APlan(rt.alg, rt)
        mval, qbit = ap.mval, ap.qbit
    except AttributeError:                     # a hash-only protocol: no algebra recorded
        mval, qbit = {}, None
    plan = PC.Plan(rt, mval, qbit, coverage_check=False)
    return plan, PC.coverage(plan, rt, report=True), (mval, qbit)


def _synthetic():
    from tests.glm.test_p2chip import protocol as merkle
    from tests.glm.test_algchip import protocol as algebra
    rt, _ = _record(merkle, b"p2-test", 5)
    _, bad, _ = _report(rt)
    assert sorted(b["msg"] for b in bad) == [0, 1] and all("field message" in b["what"] for b in bad), bad
    print(f"test_p2chip.protocol: {len(rt.sh.mform)} messages, reported {[(b['msg'], b['n']) for b in bad]} "
          f"(its two field messages nothing reads)")
    rt, _ = _record(algebra, b"l1-test", 3)
    _, bad, _ = _report(rt)
    assert not bad, bad
    print(f"test_algchip.protocol: {len(rt.sh.mform)} messages, nothing reported")


def _pins():
    from zk import transcript as T
    from zk.recur_glm import trx, p2chip as PC, p2rec as R
    from tests import test_pin_bytes as TP
    honest, _ = TP._native_draws((TP.LIMB, TP.WORD), 5)
    rt = trx.record(lambda: TP.protocol(T.Transcript(b"pin-test", 4, msgs=honest)))
    _, bad, _ = _report(rt)
    assert sorted(b["msg"] for b in bad) == [0, 3] and all("field message" in b["what"] for b in bad), bad
    print(f"pinned: reported {[(b['msg'], b['what']) for b in bad]} (the protocol's unread field messages)")
    pin = R.pin_bytes
    R.pin_bytes = lambda tr, b: None
    try:
        rt = trx.record(lambda: TP.protocol(T.Transcript(b"pin-test", 4, msgs=honest)))
    finally:
        R.pin_bytes = pin
    assert not rt.sh.pinned
    _, bad, mq = _report(rt)
    what = {}
    for b in bad:
        what[b["msg"]] = what.get(b["msg"], ()) + (b["what"],)
    assert "half-word byte message not pinned" in what.get(1, ()), what
    assert any("absorbed word message" in w for w in what.get(2, ())), what
    print(f"unpinned: limb message: {what[1]}; word message: {what[2]}")
    try:
        PC.Plan(rt, *mq)
        raise AssertionError("Plan accepted a recording with unpinned parsed byte messages")
    except ValueError as e:
        assert "read by no check" in str(e), e
        print(f"forgery: Plan refuses the unpinned record ({str(e)[:90]}...)")
    cov = PC.coverage
    PC.coverage = lambda plan, rt, report=False: []
    try:
        PC.Plan(rt, *mq)
        print("control (a tree without the check): the unpinned record builds its plan "
              "(tests/test_pin_bytes ZK_PIN_CONTROL=1: its forged proofs then satisfy layer 1)")
    finally:
        PC.coverage = cov


def _segmented():
    from zk.recur_glm import segrec, p2rec as R, p2chip as PC
    seg0 = dict(order=[((), 0), ((), 1), ((b"L0",), 0)], mform={0: (R.M, 3), 1: (R.W, 2), 2: (R.M, 9)},
                absorbed={0, 1}, grind_msgs={1})
    seg1 = dict(order=[((), 0), ((b"L0",), 0), ((b"L0",), 1)], mform={0: (R.M, 3), 1: (R.M, 4), 2: (R.H, 6)},
                absorbed={1, 2}, grind_msgs=set())
    owner = {b"L0": 1}
    mmap = [np.array([0, 1, -1]), np.array([0, 2, 3])]
    mf, ab, gr = segrec.merge_forms([seg0, seg1], owner, mmap)
    assert mf == {0: (R.M, 3), 1: (R.W, 2), 2: (R.M, 4), 3: (R.H, 6)} and ab == {0, 1, 2, 3} and gr == {1}, (mf, ab, gr)
    bad = dict(seg1, mform={0: (R.M, 3), 1: (R.M, 4), 2: (R.H, 6)}, order=[((), 0), ((b"L0",), 0), ((b"L0",), 0)])
    try:
        segrec.merge_forms([seg0, bad], owner, [mmap[0], np.array([0, 2, 2])])
        raise AssertionError("two forms of one message merged")
    except RuntimeError:
        pass
    assert segrec.merge_forms([seg0, {k: v for k, v in seg1.items() if k != "mform"}], owner, mmap) == (None,) * 3

    class Sh:
        mform = absorbed = grind_msgs = None
    class Rt:
        sh = Sh()
    try:
        PC.coverage(None, Rt())
        raise AssertionError("coverage ran without message forms")
    except ValueError as e:
        assert "message forms" in str(e)
    p = R.Perms()
    p.add(np.zeros((2, 16), dtype=np.int64), sponge=True)
    p.spg = []
    try:
        p.sponge_mask()
        raise AssertionError("a permutation list without sponge tags passed")
    except ValueError:
        pass
    print("segmented: forms merged by owner, conflicts refused; records without forms or sponge tags refused")


def run():
    from zk.recur_glm import trxchip as X
    X.HOST[0] = True
    _synthetic()
    _pins()
    _segmented()
    print("ok")


def test_coverage():
    subprocess.run([sys.executable, "-m", "tests.test_coverage"], check=True,
                   env=dict(os.environ, ZK_HASH="poseidon2", CUDA_VISIBLE_DEVICES=""))


if __name__ == "__main__":
    run()
