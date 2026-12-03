"""The Poseidon2 hash chip (zk/recur/p2chip.py) for a main proof built with ZK_HASH=poseidon2, checked
on the host (numpy domains, trxchip.host_check): a synthetic protocol (field messages, constant
absorbs, challenges, a proof of work, query positions, a plain tree of 70 columns and a mixed-height
tree with an injected class, opened at every query) is recorded with p2rec and its layer-1 domains
satisfy every constraint and balance every memory; a changed message element, sibling word or
proof-of-work nonce is caught.  Joined with the algebra chip (the protocol of tests/test_algchip.py),
the challenge and message-element tuples balance.  Runs in a subprocess with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np

NBITS, Q, GRIND = 4, 5, 6          # trees of 16 leaves (class 5) and 8 leaves (class 4)


def _tree(leaves):
    from zk import p2hash as H
    lv = [leaves]
    while lv[-1].shape[0] > 1:
        lv.append(H.compress(lv[-1][0::2], lv[-1][1::2]))
    return lv


def _paths(lv, idx, depth):
    return np.stack([np.stack([lv[L][(i >> L) ^ 1] for L in range(depth)]) for i in idx]).astype("<u4")


def commitment(rng):
    """Leaf values of tree A (16 leaves x 70 columns) and of the mixed tree (16 leaves x 5 columns
    plus 8 leaves x 3 columns injected at level 1); returns (vals, levels, caps)."""
    from zk import mhash, p2hash as H
    from zk.field import P
    A = rng.integers(0, P, (16, 70, 4))
    B = rng.integers(0, P, (16, 5, 4))
    C = rng.integers(0, P, (8, 3, 4))
    la = _tree(mhash.leaves(A))
    lb = [mhash.leaves(B)]
    lc = mhash.leaves(C)
    nxt = H.compress(lb[0][0::2], lb[0][1::2])
    lb.append(H.compress(nxt, lc))
    while lb[-1].shape[0] > 1:
        lb.append(H.compress(lb[-1][0::2], lb[-1][1::2]))
    return (A, B, C), (la, lb), (la[2], lb[2])           # caps: 4 entries each (depth 2)


def protocol(tr, rng=None):
    from zk import mhash
    from zk.field import P
    prover = rng is not None
    tr.absorb(b"p2chip|")
    tr.send(rng.integers(0, P, 13) if prover else None)
    a = tr.challenge()
    tr.send(rng.integers(0, P, (3, 4)) if prover else None)
    tr.absorb(b"x")
    b = tr.challenge(3)
    c = tr.challenge_base(17)
    if prover:
        vals, lv, caps = commitment(rng)
        for cp in caps:
            tr.send_bytes(cp.astype("<u4").tobytes())
        n = 0
        while not tr.h.copy().grind_ok(n, GRIND):
            n += 1
        tr.send_bytes(int(n).to_bytes(8, "little"))
    else:
        caps = [np.frombuffer(tr.send_bytes(None), dtype="<u4").reshape(-1, 8).astype(np.uint32) for _ in range(2)]
        if not tr.verify_grind_bytes(GRIND):
            raise ValueError("grinding")
    qs = tr.challenge_bits(NBITS, Q)
    if prover:
        A, B, C = vals
        la, lb = lv
        tr.record(A[qs]); tr.record_bytes(_paths(la, qs, 2).tobytes())
        tr.record(B[qs]); tr.record(C[qs >> 1]); tr.record_bytes(_paths(lb, qs, 2).tobytes())
        return a, b, c
    va = tr.record(None)
    pa = np.frombuffer(tr.record_bytes(None), dtype="<u4").reshape(Q, 2, 8)
    if not mhash.paths(mhash.leaves(va), pa, qs, caps[0]).all():
        raise ValueError("path A")
    vb, vc = tr.record(None), tr.record(None)
    pb = np.frombuffer(tr.record_bytes(None), dtype="<u4").reshape(Q, 2, 8)
    dig = {5: mhash.leaves(vb), 4: mhash.leaves(vc)}
    if not mhash.paths(dig[5], pb, qs, caps[1], 5, dig).all():
        raise ValueError("path B")
    return a, b, c


def _checks():
    from zk.transcript import Transcript
    from zk.field import P
    from zk import transcript as T
    from zk.recur_glm import trx, p2chip as PC, trxchip as X
    from zk import domain as dm
    tr = Transcript(b"p2-test", 4)
    protocol(tr, np.random.default_rng(5))
    protocol(Transcript(b"p2-test", 4, msgs=tr.msgs))
    rt = trx.record(lambda: protocol(T.Transcript(b"p2-test", 4, msgs=tr.msgs)))
    plan = PC.Plan(rt, coverage_check=False)   # hash-only synthetic protocol: no algebra chip reads its messages
    print(f"{plan.N} permutations, {len(plan.draws)} draws, {len(plan.roots)} root checks, "
          f"{len(plan.grinds)} proofs of work")
    X.HOST[0] = True

    def doms_of(msgs):
        W = PC.witness(plan, msgs)
        ref = [v for _, _, v in rt.draws]                        # W["draws"]: alg.Draws (one flat array)
        assert len(W["draws"]) == len(ref) and all(np.array_equal(np.asarray(a).reshape(-1), np.asarray(b).reshape(-1))
                                                   for a, b in zip(W["draws"], ref))
        doms = PC.domains(plan, W)
        # stand-in for the algebra chip: read every challenge coordinate with its public value
        rows = [(di, m, v) for di, vals in enumerate(W["draws"]) for m, v in enumerate(vals)]
        d = dm.Domain("chalread", max(2, (len(rows) - 1).bit_length()), 1)
        A = np.zeros((1 << d.n, 3), dtype=np.int64)
        act = np.zeros(1 << d.n, dtype=np.int64)
        A[:len(rows)], act[:len(rows)] = rows, 1
        pub = X._pub(d, True)
        d.lookup(PC.CHAL_TAG, pub("d", A[:, 0]), pub("m", A[:, 1]), pub("v", A[:, 2]), num=pub("a", act),
                 dynamic=True)
        return doms + [d]

    fails, unb = X.host_check(doms_of(tr.msgs))
    assert not fails and not unb, (fails[:5], list(unb.items())[:5])
    print("honest: every constraint holds, every memory balances")
    # a padding row of the cap-word domain as a second writer of word 0 of the first message:
    # its multiplicity must be zero
    from zk.recur_glm import p2rec as R
    W = PC.witness(plan, tr.msgs)
    nw = len(plan.of_kind(R.W))
    cm = np.asarray(W["words"]["cm"]).copy()
    assert len(cm) > nw, "the test protocol's cap-word domain has no padding row"
    cm[nw] = 1
    W["words"]["cm"] = cm
    fails, _ = X.host_check(PC.domains(plan, W) + doms_of(tr.msgs)[-1:])
    assert any(f[0] == "p2words" for f in fails), fails[:5]
    print("a padding row writing a cap word: caught by the p2words padding constraint")
    for what in ("elem", "sibling", "nonce"):
        msgs = list(tr.msgs)
        if what == "elem":
            i = 1
            m = np.array(msgs[i]).copy()
            m[0] = (m[0] + 1) % P
            msgs[i] = m
        else:
            idx = [k for k, m in enumerate(msgs) if isinstance(m, (bytes, bytearray))]
            i = idx[-1] if what == "sibling" else idx[2]
            b = bytearray(msgs[i])
            b[0] ^= 1
            msgs[i] = bytes(b)
        # the prover recomputes the witness from the changed messages, but the challenges it must
        # present (the algebra chip's reads) are the honest ones
        W = PC.witness(plan, msgs)
        doms = doms_of(tr.msgs)[-1:]
        fails, unb = X.host_check(PC.domains(plan, W) + doms)
        assert fails or unb, what
        print(f"changed {what}: caught ({len(fails)} constraints, {len(unb)} unbalanced tuples)")


def _alg_checks():
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur_glm import trx, p2chip as PC, trxchip as X, algchip as AC
    from tests.glm.test_algchip import protocol as alg_protocol
    tr = Transcript(b"l1-test", 4)
    alg_protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: alg_protocol(T.Transcript(b"l1-test", 4, msgs=tr.msgs)))
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    X.HOST[0] = True
    W = PC.witness(plan, rt.msgs)
    V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
    assert not bad
    fails, unb = X.host_check(PC.domains(plan, W) + AC.domains(ap, AC.witness(ap, V, W["draws"])))
    assert not fails and not unb, (fails[:5], list(unb.items())[:5])
    print(f"with the algebra chip: {len(ap.mval)} message reads, every memory balances")


def test_p2chip():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
        _alg_checks()
    else:
        test_p2chip()
        print("Poseidon2 hash chip: the recorded checks hold on the host; tampering is caught")
