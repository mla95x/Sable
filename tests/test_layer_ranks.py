"""A layer proved by several ranks (layer.prove ranks: per-rank merge sets, the domains' proofs and openings on
per-rank transcript forks joined in rank order), for the synthetic Poseidon2 layer of tests/test_p2layer1.py:
the honest proof verifies; a changed fork message, a wrong rank count and a wrong key are rejected; ranks=1 is
the single-transcript proof.  Runs in a subprocess with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np

D = 4
PCS = dict(queries=20, grind=4)


def _checks():
    from zk.field import P
    from zk.transcript import Transcript
    from zk.recur_glm import layer
    from tests.glm.test_p2layer1 import build, stmt_decl
    doms, vdoms, plan = build()
    stmt = layer.statement_cols(doms)

    def check(pf, vk, ranks):
        try:
            return layer.verify(Transcript(layer.label(b"layer1", ranks=ranks, **PCS), D, msgs=pf), vdoms, vk, stmt, ranks=ranks, **PCS)
        except (ValueError, KeyError, AssertionError) as e:
            print("  rejected:", type(e).__name__, e)
            return False
    for R in (3, 1):
        vk = layer.setup(doms, ranks=R, stmt=stmt_decl(doms), **PCS)
        tr = Transcript(layer.label(b"layer1", ranks=R, **PCS), D)
        layer.prove(tr, doms, ranks=R, **PCS)
        pf = tr.proof()
        assert check(pf, vk, R), R
        print(f"ranks {R}: honest proof verifies ({len(doms)} domains, forks {sorted(pf['forks'])})")
    vk3 = layer.setup(doms, ranks=3, stmt=stmt_decl(doms), **PCS)
    tr = Transcript(layer.label(b"layer1", ranks=3, **PCS), D)
    layer.prove(tr, doms, ranks=3, **PCS)
    pf = tr.proof()
    assert not check(pf, vk3, 2), "wrong rank count accepted"
    assert not check(pf, layer.setup(doms, ranks=1, stmt=stmt_decl(doms), **PCS), 3), "wrong key accepted"
    lb = sorted(pf["forks"])[0]
    fm = pf["forks"][lb]["msgs"]
    i = next(i for i in range(len(fm) - 1, -1, -1) if isinstance(fm[i], np.ndarray) and fm[i].ndim == 2)
    m = fm[i].copy()
    m.reshape(-1)[0] = (m.reshape(-1)[0] + 1) % P
    fm[i] = m
    assert not check(pf, vk3, 3), "changed fork message accepted"
    print("tampering rejected")


def test_layer_ranks():
    env = dict(os.environ, ZK_HASH="poseidon2", PYTHONPATH=".")
    r = subprocess.run([sys.executable, "-c", "from tests.test_layer_ranks import _checks; _checks()"], env=env,
                       capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0


if __name__ == "__main__":
    _checks()
