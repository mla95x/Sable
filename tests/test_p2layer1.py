"""A committed layer-1 proof (zk/recur/layer.py) of the Poseidon2 hash chip with the algebra chip, for
the synthetic protocols of tests/test_p2chip.py (Merkle trees, proof of work, query positions) and
tests/test_algchip.py, both on one Poseidon2 transcript: the honest proof verifies; a changed proof
message and a wrong verification key are rejected.  Runs in a subprocess with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np

D = 4
PCS = dict(queries=20, grind=4)


def _protocol(tr, rng=None):
    from tests.test_p2chip import protocol as merkle
    from tests.test_algchip import protocol as algebra
    algebra(tr, rng)
    return merkle(tr, rng)


def stmt_decl(doms):
    """The statement-column declaration of this protocol's layer 1 for the writer check (layer.setup(stmt=...)): it
    has no statement arrays, so the label's elements (p2pub v) are its only statement data; every other statement
    column is layout (docs/spec-2026-11-29-k8-qwen.md section 4)."""
    from zk.recur import layer
    from zk.recur.writers import Support
    assert not any(d.name.split("#")[0] == "algsel" for d in doms)
    return {(d.name, c.name): Support(np.arange(1 << d.n)) if (d.name, c.name) == ("p2pub", "v") else Support()
            for d in doms for c in d.cols if layer._role(d, c) == "s"}


def build():
    from zk import transcript as T
    from zk.transcript import Transcript
    from zk.recur import trx, p2chip as PC, algchip as AC
    tr = Transcript(b"l1-p2", D)
    _protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: _protocol(T.Transcript(b"l1-p2", D, msgs=tr.msgs)))
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, coverage_check=False)   # synthetic protocol: test_p2chip.protocol sends unused messages
    W = PC.witness(plan, rt.msgs)
    V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
    assert not bad
    WA = AC.witness(ap, V, W["draws"])
    return PC.domains(plan, W) + AC.domains(ap, WA), PC.domains(plan) + AC.domains(ap), plan


def _checks():
    from zk.field import P
    from zk.transcript import Transcript
    from zk.recur import layer
    doms, vdoms, plan = build()

    def check(msgs, vk, stmt):
        try:
            return layer.verify(Transcript(layer.label(b"layer1", **PCS), D, msgs=msgs), vdoms, vk, stmt, **PCS)
        except ValueError as e:
            print("  rejected:", e)
            return False
    vk = layer.setup(doms, stmt=stmt_decl(doms), **PCS)
    stmt = layer.statement_cols(doms)
    tr = Transcript(layer.label(b"layer1", **PCS), D)
    layer.prove(tr, doms, **PCS)
    assert check(tr.msgs, vk, stmt)
    print(f"honest layer-1 proof verifies ({plan.N} permutations, {len(doms)} domains, "
          f"{tr.sent_bytes / 2**10:.0f} KiB)")
    msgs = list(tr.msgs)
    i = next(i for i in range(len(msgs) - 1, -1, -1) if isinstance(msgs[i], np.ndarray) and msgs[i].ndim == 2)
    m = msgs[i].copy()
    m.reshape(-1)[0] = (m.reshape(-1)[0] + 1) % P
    msgs[i] = m
    assert not check(msgs, vk, stmt)
    print("changed proof message: rejected")
    bad = {u: list(c) for u, c in vk.items()}
    u = next(iter(bad))
    b = bytearray(bad[u][0])
    b[0] ^= 1
    bad[u][0] = bytes(b)
    assert not check(tr.msgs, bad, stmt)
    print("wrong verification key: rejected")


def test_p2layer1():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_p2layer1()
        print("Poseidon2 layer-1 proof: verifies, tampering rejected")
