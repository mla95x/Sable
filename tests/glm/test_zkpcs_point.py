"""The common-point hiding commitment of the zero-knowledge layer (zk/recur/zkpcs.py PointPCS): a public and two
hiding vectors whose slots (mixed sizes) are claimed at prefixes r[:n] of one point r, as zk/recur/zkl.py claims
them.  The opening verifies; a wrong claimed value and a changed leaf are rejected; and between two commitments of
the same data, the opened data symbols and every BaseFold message differ (the random upper halves and the F_p^8
randomizer Psi).  Runs with ZK_HASH=poseidon2, once per hash of the layer (BLAKE3, Poseidon2)."""
import os
import subprocess
import sys
import numpy as np

QUERIES, GRIND = 8, 4


def _run():
    HASH = os.environ.get("ZK_ZKL_HASH", "blake3")       # the trees and transcript hash (both are tested)
    import torch
    import zk.transcript as T
    from zk.field import P
    from zk.ext import gops
    from zk.recur_glm import zkpcs as Z
    G4 = gops(4)
    rng = np.random.default_rng(3)
    NV = 12
    shapes = {"F": ([12, 9, 9, 5], False), "W": ([12, 12, 10, 7, 3], True), "H": ([11, 8, 8], True)}
    L = NV + 1
    data = {nm: [torch.from_numpy(rng.integers(0, P, size=1 << n).astype(np.int32)).cuda() for n in s]
            for nm, (s, _) in shapes.items()}
    r = rng.integers(0, P, size=(4, NV))
    vals = {nm: [np.asarray(G4.mle(data[nm][i], r[:, :n]), dtype=np.int64) for i, n in enumerate(s)]
            for nm, (s, _) in shapes.items()}
    kw = dict(queries=QUERIES, grind=GRIND)

    def pcs(tr, prover):
        pc = Z.PointPCS(tr, prover, L, **kw)
        for nm, (s, h) in shapes.items():
            pc.add(Z.PVec(nm, s, h, L))
        return pc

    def prove():
        tr = T.Transcript(b"zkpcs-point", 4, hash=HASH)
        pc = pcs(tr, True)
        fcap = pc.commit("F", data["F"], send=False)
        for nm in ("W", "H"):
            pc.commit(nm, data[nm])
        for nm in shapes:
            tr.send(np.array(vals[nm]).reshape(-1, 4))
        pc.open_point(r, vals)
        return tr, fcap, pc

    def verify(msgs, fcap, v):
        tv = T.Transcript(b"zkpcs-point", 4, msgs=msgs, hash=HASH)
        pv = pcs(tv, False)
        pv.commit("F", cap=np.frombuffer(fcap, dtype="<u4").reshape(-1, 8).astype(np.int64))
        for nm in ("W", "H"):
            pv.commit(nm)
        for nm in shapes:
            tv.send(None)
        return pv.open_point(r, v)

    tr, fcap, pc1 = prove()
    assert verify(tr.msgs, fcap, vals)
    print(f"opening verifies: L={L}, {tr.sent_bytes >> 10} KiB")

    def rejects(f):
        try:
            f()
        except (ValueError, AssertionError) as e:
            print("  rejected:", str(e)[:80])
            return True
        return False
    bad = {k: list(v) for k, v in vals.items()}
    bad["W"][3] = (bad["W"][3] + 1) % P
    assert rejects(lambda: verify(tr.msgs, fcap, bad))
    msgs = list(tr.msgs)
    i = len(msgs) - 6                          # the W tree's leaf values (trees F, W, H, psi are opened last)
    m = np.array(msgs[i], copy=True, order="C")
    m.reshape(-1)[2] = (m.reshape(-1)[2] + 1) % P
    msgs[i] = m
    assert rejects(lambda: verify(msgs, fcap, vals))
    print("wrong value, changed leaf: rejected")
    tr2, _, pc2 = prove()
    for nm in ("W", "H"):                      # the data columns' codewords differ between commitments
        same = (pc1.st[nm]["cw"] == pc2.st[nm]["cw"]).double().mean().item()
        assert same < 0.01, f"{nm}: codeword symbols repeat across commitments ({same:.3f})"
    nmsg = len(tr.msgs)
    rep = sum(1 for a, b in zip(tr.msgs, tr2.msgs) if not isinstance(a, (bytes, bytearray))
              and np.asarray(a).size > 1 and np.array_equal(np.asarray(a), np.asarray(b)))
    assert rep <= 3, f"{rep} field messages repeat across commitments"   # claims (and F's leaves at equal queries)
    print(f"two commitments of the same data: codewords and BaseFold messages differ ({rep} of {nmsg} equal)")


def test_zkpcs_point():
    for h in ("blake3", "poseidon2"):          # the layer's own hash (zkl.HASH); the circuit's is Poseidon2
        print(f"-- final-layer hash: {h}", flush=True)
        env = dict(os.environ, ZK_HASH="poseidon2", ZK_ZKL_HASH=h)
        subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _run()
    else:
        test_zkpcs_point()
