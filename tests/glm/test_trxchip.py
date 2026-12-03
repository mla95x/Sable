"""The transcript chip (zk/recur/trxchip.py): layer 1 recomputes the challenges of a transcript from
its messages, and its proof verifies against the challenges the verifier drew; a changed message
element and a wrong expected challenge unbalance the sets.  The transcript is a short synthetic
protocol (field and byte messages, base and extension challenges, multi-block outputs, the edge
values 0 and p - 1); a real proof's whole transcript is checked by scripts_trxcheck.py (constraints and
memory balance on the host), since its first message alone needs about 700 compressions."""
import numpy as np
from zk.gkr import NBETA
from zk import domain as dm
from zk import transcript as T
from zk.field import P, Ext
from zk.fe import fe
from zk.transcript import Transcript
from zk.recur_glm import trx, trxchip as X

D = 4


def protocol(tr, rng=None):
    """A prover (rng given) or verifier run of a small interactive protocol."""
    tr.absorb(b"synthetic statement")
    for r in range(6):
        n = 3 + 5 * r
        a = None if rng is None else rng.integers(0, P, n)
        if a is not None:
            a[0], a[-1] = P - 1, 0
        tr.send(a)
        tr.challenge()
        tr.send_bytes(None if rng is None else rng.integers(0, 256, 9 + 7 * r, dtype=np.uint8).tobytes())
        tr.challenge(k=1 + r)
        tr.challenge_base(3)


def run(plan, msgs, chals):
    W = X.witness(plan, msgs)
    tr = Transcript(b"trx", D)
    Z, beta = tr.challenge(), tr.challenge(NBETA)
    pd = X.domains(plan, msgs, chals, W)
    for d in pd:
        dm.prove(tr, d, Z, beta)
    tv = Transcript(b"trx", D, msgs=tr.msgs)
    Zv, bv = tv.challenge(), tv.challenge(NBETA)
    roots, claims = [], []
    try:
        for d in X.domains(plan, msgs, chals):
            c, r = dm.verify(tv, d, Zv, bv)
            roots += r
            claims.append(c)
    except ValueError:
        return False
    E = Ext(D)          # committed columns stand in for PCS openings; public ones are evaluated
    for d, c in zip(pd, claims):
        for col in d.cols:
            pt, v = c[col.name]
            assert E.eq(v[:, 0], E.mle_eval(col.data.cpu().numpy().astype(np.int64) % P, pt))
    return dm.frac_sum(fe(D), roots) == fe(D).zero


def main():
    tr = Transcript(b"trx-test", D)
    protocol(tr, np.random.default_rng(5))
    rt = trx.record(lambda: protocol(T.Transcript(b"trx-test", D, msgs=tr.msgs)))
    lay = trx.layout(rt)
    plan = X.Plan(lay)
    chals = [v for _, _, v in lay.draws]
    print(f"{plan.N} compressions, {len(chals)} draws, {len(lay.stream)} stream bytes")
    assert run(plan, rt.msgs, chals)
    print("challenges recomputed from the messages: proof verifies")
    msgs = list(rt.msgs)
    msgs[2] = msgs[2].copy()
    msgs[2][1] = (msgs[2][1] + 1) % P
    assert not run(plan, msgs, chals)
    print("changed message element: rejected")
    bad = [list(v) for v in chals]
    bad[-1][0] = (bad[-1][0] + 1) % P
    assert not run(plan, rt.msgs, bad)
    print("wrong expected challenge: rejected")


if __name__ == "__main__":
    main()
