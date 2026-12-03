"""The Merkle chip (zk/recur/mrkchip.py) with the transcript chip: layer 1 recomputes the commitment's
query checks (leaf hashing, chained chunks and merged-set leaves, paths ordered by the query bits,
a mixed-height tree's injections, roots against the caps the transcript absorbed, the proof-of-work check) from the messages
and the query positions it draws, and its proof verifies; a changed leaf element and a changed path
sibling are rejected.  The commitment is a small synthetic one, checked by gpcs's own verifier
routines; a real proof is checked by scripts_trxcheck.py on the host."""
import blake3
import numpy as np
from zk.gkr import NBETA
from zk import domain as dm, gpcs
from zk import transcript as T
from zk.field import P, Ext
from zk.fe import fe
from zk.transcript import Transcript
from zk.recur_glm import trx, mrkchip as MC
from tests.glm.test_trxchip import protocol as trx_protocol

D, NBITS, Q, GRIND = 4, 3, 5, 8          # NV = 4: query positions q < 8


def _node(a, b):
    return blake3.blake3(a + b).digest()


def _levels(leaves, inject=None):
    """Tree levels from leaf digests; inject: {level: digests hashed into that level's nodes}."""
    lv = [leaves]
    while len(lv[-1]) > 1:
        cur = lv[-1]
        nxt = [_node(cur[2 * i], cur[2 * i + 1]) for i in range(len(cur) // 2)]
        if inject and len(lv) in inject:
            nxt = [_node(x, y) for x, y in zip(nxt, inject[len(lv)])]
        lv.append(nxt)
    return lv


def _path(lv, i, depth):
    out = []
    for L in range(depth):
        out.append(lv[L][i ^ 1])
        i >>= 1
    return b"".join(out)


def protocol(tr, rng=None):
    """trx_protocol, then a commitment: a plain tree (class 3: 4 leaves of 70 columns, cap 1) and
    a mixed tree (class 4: 8 leaves of two merged units of 5 and 3 columns, with the class-3 leaves
    of a third unit (6 columns) injected at level 1; cap 2), its query openings and checks."""
    trx_protocol(tr, rng)
    if rng is not None:
        A = rng.integers(0, P, (4, 70, 4))          # plain tree, class 3
        U1, U2 = rng.integers(0, P, (8, 5, 4)), rng.integers(0, P, (8, 3, 4))
        C3 = rng.integers(0, P, (4, 6, 4))           # injected class 3 unit
        A[0, 0, 0], U1[1, 0, 0] = P - 1, 0
        la = [gpcs.leaf_digest_host(A[i]) for i in range(4)]
        lm = [gpcs.leaf_digest_host(U2[i], gpcs.leaf_digest_host(U1[i])) for i in range(8)]
        l3 = [gpcs.leaf_digest_host(C3[i]) for i in range(4)]
        tA, tM = _levels(la), _levels(lm, {1: l3})
        tr.send_bytes(b"".join(tA[2]))
        tr.send_bytes(b"".join(tM[2]))
    else:
        capA = np.frombuffer(tr.send_bytes(None), dtype="<u4").reshape(-1, 8).astype(np.uint32)
        capM = np.frombuffer(tr.send_bytes(None), dtype="<u4").reshape(-1, 8).astype(np.uint32)
    if rng is not None:                      # proof of work before the query positions
        tr.grind_bytes(GRIND)
    elif not tr.verify_grind_bytes(GRIND):
        raise ValueError("grinding")
    qs = tr.challenge_bits(NBITS, Q)
    if rng is not None:
        tr.record(np.stack([A[q >> 1] for q in qs]))
        tr.record_bytes(b"".join(_path(tA, q >> 1, 2) for q in qs))
        tr.record(np.stack([U1[q] for q in qs]))
        tr.record(np.stack([U2[q] for q in qs]))
        tr.record(np.stack([C3[q >> 1] for q in qs]))
        tr.record_bytes(b"".join(_path(tM, q, 2) for q in qs))
        return
    va = tr.record(None)
    pa = np.frombuffer(tr.record_bytes(None), dtype="<u4").reshape(Q, 2, 8)
    v1, v2, v3 = tr.record(None), tr.record(None), tr.record(None)
    pm = np.frombuffer(tr.record_bytes(None), dtype="<u4").reshape(Q, 2, 8)
    for i, q in enumerate(qs):
        q = int(q)
        if not gpcs._check_path(gpcs.leaf_digest_host(va[i]), pa[i], q >> 1, capA):
            raise ValueError("plain path")
        dig = [None] * 3 + [gpcs.leaf_digest_host(v3[i]), gpcs.leaf_digest_host(v2[i], gpcs.leaf_digest_host(v1[i]))]
        if not gpcs._check_mixed(dig, 4, [3, 4], pm[i], q, capM):
            raise ValueError("mixed path")


def run(lay, msgs, chals):
    tp, mp = MC.plans(lay)
    W = MC.layer_witness(tp, mp, msgs)
    tr = Transcript(b"mrk", D)
    Z, beta = tr.challenge(), tr.challenge(NBETA)
    pd = MC.layer_domains(tp, mp, msgs, chals, W)
    for d in pd:
        dm.prove(tr, d, Z, beta)
    tv = Transcript(b"mrk", D, msgs=tr.msgs)
    Zv, bv = tv.challenge(), tv.challenge(NBETA)
    roots, claims = [], []
    try:
        for d in MC.layer_domains(tp, mp, msgs, chals):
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
    tr = Transcript(b"mrk-test", D)
    protocol(tr, np.random.default_rng(7))
    rt = trx.record(lambda: protocol(T.Transcript(b"mrk-test", D, msgs=tr.msgs)))
    lay = trx.layout(rt)
    chals = [v for _, _, v in lay.draws]
    tp, mp = MC.plans(lay)
    print(f"{tp.N} transcript and {mp.N} Merkle compressions, {len(mp.log.roots)} root checks")
    assert run(lay, rt.msgs, chals)
    print("query checks recomputed: proof verifies")
    nl = len(rt.msgs)
    for i, what in ((nl - 4, "leaf element"), (nl - 1, "path sibling")):
        msgs = list(rt.msgs)
        if isinstance(msgs[i], np.ndarray):
            m = np.ascontiguousarray(msgs[i]).copy()
            m.reshape(-1)[3] = (m.reshape(-1)[3] + 1) % P
        else:
            m = bytearray(msgs[i])
            m[5] ^= 1
            m = bytes(m)
        msgs[i] = m
        assert not run(lay, msgs, chals)
        print(f"changed {what}: rejected")


if __name__ == "__main__":
    main()
