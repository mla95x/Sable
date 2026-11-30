"""The algebra chip (zk/recur/algchip.py) with the transcript chip: a small interactive protocol whose
verifier uses fe (sumcheck-style rounds: claim checks and Lagrange interpolation at challenges, an F4
inverse, an F8 product) is recorded (alg.py), and layer 1 proves its algebra from the
messages and the challenges the transcript chip derives; a changed message element breaks an
assertion and is rejected.  A real proof's whole layer is checked on the host (scripts_trxcheck.py)."""
import numpy as np
from zk.gkr import NBETA
from zk import domain as dm
from zk import transcript as T
from zk.field import P, Ext
from zk.fe import fe
from zk.transcript import Transcript
from zk.recur_glm import trx, trxchip as X, algchip as AC

D = 4


def protocol(tr, rng=None):
    """Prover (rng given) or verifier run; raises ValueError when a check fails."""
    F, F8 = fe(4), fe(8)
    tr.absorb(b"algebra statement")
    claim = F.c(tr.send(None if rng is None else rng.integers(0, P, 4)))
    for _ in range(3):
        if rng is not None:
            e0, e2 = F.c(rng.integers(0, P, 4)), F.c(rng.integers(0, P, 4))
            evs = [e0, F.sub(claim, e0), e2]
            m = tr.send(np.array(evs))
        else:
            m = tr.send(None)
        evs = [F.c(m[k]) for k in range(3)]
        if F.add(evs[0], evs[1]) != claim:
            raise ValueError("round sum")
        x = F.c(tr.challenge())
        claim = F.lagrange(evs, x)
        z = F.inv(x)
        if F.mul(z, x) != F.one:
            raise ValueError("inverse")
    fin = F.c(tr.send(None if rng is None else np.array(claim)))
    if fin != claim:
        raise ValueError("final claim")
    x8 = F8.c(tr.challenge(D=8))
    y = F8.add(F8.mul(x8, x8), F8.smul(x8, 3))
    got = F8.c(tr.send(None if rng is None else np.array(y)))
    if got != y:
        raise ValueError("F8 product")


def run(lay, ap, msgs):
    tp = X.Plan(lay)
    WT = X.witness(tp, msgs)
    vals = trx.byte_values(lay, msgs, [bytes(nb) for _, _, nb in lay.outs])
    dig, _ = trx.replay(lay, vals, fill=True)
    draws = trx.draw_values(lay, dig)
    V, _ = AC.node_values(ap, msgs, draws)
    WA = AC.witness(ap, V, draws)
    tr = Transcript(b"alg", D)
    Z, beta = tr.challenge(), tr.challenge(NBETA)
    pd = X.domains(tp, msgs, None, WT, mval=ap.mval) + AC.domains(ap, WA)
    for d in pd:
        dm.prove(tr, d, Z, beta)
    tv = Transcript(b"alg", D, msgs=tr.msgs)
    Zv, bv = tv.challenge(), tv.challenge(NBETA)
    roots, claims = [], []
    try:
        for d in X.domains(tp, msgs, None, mval=ap.mval) + AC.domains(ap):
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
    tr = Transcript(b"alg-test", D)
    protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: protocol(T.Transcript(b"alg-test", D, msgs=tr.msgs)))
    lay = trx.layout(rt)
    ap = AC.APlan(rt.alg, lay)
    print(f"{len(rt.alg.ops)} ops, {len(ap.asserts)} assertions, {len(ap.coords)} challenge coordinates")
    assert run(lay, ap, rt.msgs)
    print("algebra recomputed from messages and challenges: proof verifies")
    msgs = list(rt.msgs)
    m = np.ascontiguousarray(msgs[1]).copy()
    m.reshape(-1)[5] = (m.reshape(-1)[5] + 1) % P
    msgs[1] = m
    assert not run(lay, ap, msgs)
    print("changed message element: rejected")


if __name__ == "__main__":
    main()
