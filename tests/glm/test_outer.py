"""Outer layers (zk/recur/outer.py) on the chips of tests/test_p2layer1.py as layer 1: layer 2 proves layer
1's verifier (deferring its statement-column claims), layer 3 proves layer 2's; the final verifier checks
layer 3 and the deferred claims against the statement.  Checks: the chain verifies; layer 2's circuit is
the same for two layer-1 proofs of one shape; the recordings pin the verified layer's key; another statement, a changed deferred claim, a layer-3 proof
of another public input and a changed layer-2 message are rejected.  Runs with ZK_HASH=poseidon2."""
import hashlib
import os
import subprocess
import sys
import numpy as np
from tests.glm.test_p2layer1 import stmt_decl

D = 4
PCS = dict(queries=20, grind=4)


def layer1(seed):
    import zk.transcript as T
    from zk.recur_glm import layer, trx, p2chip as PC, algchip as AC
    from tests.glm.test_p2layer1 import _protocol
    tr = T.Transcript(b"l1-p2", D)
    _protocol(tr, np.random.default_rng(seed))
    rt = trx.record(lambda: _protocol(T.Transcript(b"l1-p2", D, msgs=tr.msgs)))
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=False)   # synthetic: test_p2chip.protocol sends two field messages nothing reads
    W = PC.witness(plan, rt.msgs)
    V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
    assert not bad
    WA = AC.witness(ap, V, W["draws"])
    doms = PC.domains(plan, W) + AC.domains(ap, WA)
    return doms, PC.domains(plan) + AC.domains(ap), layer.statement_cols(doms)


def _vkh(vk):
    return hashlib.sha256(b"".join(k.encode() + b"".join(v) for k, v in sorted(vk.items()))).hexdigest()


def _rejects(f):
    try:
        f()
    except (ValueError, AssertionError) as e:
        print("  rejected:", str(e)[:100])
        return True
    return False


def _checks():
    import zk.transcript as T
    from zk.field import P
    from zk.recur_glm import layer, outer

    recs = []

    def step(doms, vdoms, spec, X, lab, defer, decl):
        """Prove a layer with public input X and record its verifier: (vk, proof messages, next layer); decl: its
        statement columns' declaration for the writer check."""
        vk = layer.setup(doms, stmt=decl, **PCS)
        tr = T.Transcript(lab, D)
        layer.prove(tr, doms, pub=X, **PCS)
        rt, Xn, lay = outer.record(lambda: layer.verify(T.Transcript(lab, D, msgs=tr.msgs), vdoms, vk, spec,
                                                         pub=True, defer=defer, **PCS))
        recs.append((vk, rt))
        return vk, tr.msgs, outer.build(rt, Xn), Xn, lay

    def pins_cover(vk, rt):
        """Every word of vk's fixed caps is pinned in the recording of its verifier (layer._pin_vk): the next
        layer's circuit holds the verified layer's verification key as constants."""
        def flat(x):
            if isinstance(x, (bytes, bytearray)):
                yield bytes(x)
            else:
                for v in (x.values() if isinstance(x, dict) else x):
                    yield from flat(v)
        want = {tuple(np.frombuffer(b, dtype="<u4").tolist()) for b in flat(vk)}
        got = {tuple(np.asarray(v).tolist()) for v in rt.sh.pinned.values()}
        return bool(want) and want <= got

    stmt = b"statement A"
    d1, vd1, sp1 = layer1(3)
    vk1, m1, (d2, vd2, sp2, _), X2, lay = step(d1, vd1, sp1, outer.digest(stmt), layer.label(b"layer1", **PCS), True, stmt_decl(d1))
    vk2, m2, (d3, vd3, sp3, _), X3, _ = step(d2, vd2, sp2, X2, layer.label(b"outer", **PCS), False, sp2)
    assert (X3 == X2).all()
    assert all(pins_cover(vk, rt) for vk, rt in recs), "a verified layer's key is not pinned in its recording"
    print("layers 2 and 3 pin the verified layer's verification key")
    vk3 = layer.setup(d3, stmt=sp3, **PCS)
    tr = T.Transcript(layer.label(b"outer", **PCS), D)
    layer.prove(tr, d3, pub=X3, **PCS)

    def final(msgs=tr.msgs, st=stmt, Xc=None):
        X, _ = layer.verify(T.Transcript(layer.label(b"outer", **PCS), D, msgs=msgs), vd3, vk3, sp3, pub=True, **PCS)
        return outer.final_check(X if Xc is None else Xc, st, lay, sp1)
    assert final()
    print(f"layers 1-3 verify: layer-3 proof {tr.sent_bytes >> 10} KiB, public input {X3.shape[0]} values, "
          f"{len(lay)} deferred claims")

    d1b, vd1b, sp1b = layer1(5)
    vk1b, _, (d2b, _, sp2b, _), _, _ = step(d1b, vd1b, sp1b, outer.digest(b"statement B"), layer.label(b"layer1", **PCS), True,
                                            stmt_decl(d1b))
    assert _vkh(vk1b) == _vkh(vk1) and _vkh(layer.setup(d2b, stmt=sp2b, **PCS)) == _vkh(vk2)
    print("layer 2's circuit is the same for another layer-1 proof")
    # layer 2's recorded verifier rejects a layer-1 proof made under another label.
    # The label sets the sponge's initial state, which layer 2's circuit holds as constants: the proof does not verify
    # under the layer-1 label, and recording the verifier under the other label (here another role, same parameters)
    # gives a layer-2 circuit with another key.
    other = layer.label(b"outer", **PCS)
    tro = T.Transcript(other, D)
    layer.prove(tro, d1b, pub=outer.digest(b"statement B"), **PCS)
    assert _rejects(lambda: outer.record(lambda: layer.verify(
        T.Transcript(layer.label(b"layer1", **PCS), D, msgs=tro.msgs), vd1b, vk1b, sp1b, pub=True, defer=True, **PCS)))
    rto, Xo, _ = outer.record(lambda: layer.verify(T.Transcript(other, D, msgs=tro.msgs), vd1b, vk1b, sp1b, pub=True,
                                                    defer=True, **PCS))
    # The label reaches layer 2 as statement data (the p2pub statement columns), not as circuit constants: the layer-2
    # circuit and key are the same, and layer 2's verifier, holding the statement columns of the expected label,
    # rejects a layer-2 proof of the other recording.
    do, vdo, so, _ = outer.build(rto, Xo)
    assert _vkh(layer.setup(do, stmt=so, **PCS)) == _vkh(vk2)
    lo = layer.label(b"outer", **PCS)
    trq = T.Transcript(lo, D)
    layer.prove(trq, do, pub=Xo, **PCS)
    layer.verify(T.Transcript(lo, D, msgs=trq.msgs), vdo, vk2, so, pub=True, **PCS)   # sanity: with its own statement
    assert _rejects(lambda: layer.verify(T.Transcript(lo, D, msgs=trq.msgs), vd2, vk2, sp2, pub=True, **PCS))
    print("layer-1 proof under another label: rejected by layer 2's verifier; recorded under its own label, layer 3's "
          "verifier (the expected label's statement columns) rejects its layer-2 proof")

    assert _rejects(lambda: final(st=b"statement B"))
    print("another statement: rejected")
    Xb = X3.copy()
    Xb[-1, 0] = (Xb[-1, 0] + 1) % P
    assert _rejects(lambda: final(Xc=Xb))
    print("changed deferred claim: rejected")
    trb = T.Transcript(layer.label(b"outer", **PCS), D)
    layer.prove(trb, d3, pub=Xb, **PCS)
    assert _rejects(lambda: final(msgs=trb.msgs))
    print("layer-3 proof of another public input: rejected")
    msgs = list(m2)
    i = next(i for i in range(len(msgs) - 1, -1, -1) if isinstance(msgs[i], np.ndarray) and msgs[i].ndim == 2)
    m = msgs[i].copy()
    m.reshape(-1)[0] = (m.reshape(-1)[0] + 1) % P
    msgs[i] = m

    def tampered():
        rt, Xn, _ = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"outer", **PCS), D, msgs=msgs), vd2, vk2, sp2,
                                                       pub=True, **PCS))
        outer.build(rt, Xn)
    assert _rejects(tampered)
    print("changed layer-2 message: rejected")


def test_outer():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_outer()
        print("outer layers: verify, tampering rejected")
