"""The hiding commitment of the zero-knowledge layer (zk/recur/zkpcs.py): a public and two hiding vectors
of slots of mixed sizes, claims (single evaluations and combinations) at random points; the opening
verifies, a wrong value or a changed opening is rejected.  Regression: an opened leaf's pair f(w), f(-w)
gives the even part (f(w) + f(-w)) / 2 = D_h(w^2) of the data column's polynomial, which must be masked by
the column's random half (before the fix it was a function of the data alone); and the mask column must be
F_p^8-valued (with a base-field mask, the tables after the first round, (1 - s0) D + s0 M with s0 in F_p^8, give
the data back entrywise).  Runs with ZK_HASH=poseidon2, once per hash of the layer (BLAKE3, Poseidon2)."""
import os
import subprocess
import sys
import numpy as np

QUERIES, GRIND = 12, 4


def _claims(rng, vecs, data):
    import torch
    from zk.ext import gops
    G4 = gops(4)
    out = {}
    for nm, v in vecs.items():
        cl = []
        for i, n in enumerate(v.sizes):
            z = rng.integers(0, 2**31 - 2**24, size=(4, n))
            val = G4.mle(data[nm][i], z) if n else np.eye(4, 1, dtype=np.int64)[:, 0] * int(data[nm][i][0])
            cl.append(([(np.eye(4, 1, dtype=np.int64)[:, 0], i, z)], np.asarray(val, dtype=np.int64)))
        # a combination of two slots with ext coefficients
        if len(v.sizes) >= 2:
            c0, c1 = rng.integers(0, 2**31 - 2**24, size=(2, 4))
            z0 = rng.integers(0, 2**31 - 2**24, size=(4, v.sizes[0]))
            z1 = rng.integers(0, 2**31 - 2**24, size=(4, v.sizes[1]))
            F = __import__("zk.fe", fromlist=["fe"]).fe(4)
            a, b = F.c(G4.mle(data[nm][0], z0)), F.c(G4.mle(data[nm][1], z1))
            val = F.add(F.mul(F.c(c0), a), F.mul(F.c(c1), b))
            cl.append(([(c0, 0, z0), (c1, 1, z1)], np.array(val, dtype=np.int64)))
        out[nm] = cl
    return out


def _run():
    HASH = os.environ.get("ZK_ZKL_HASH", "blake3")       # the trees and transcript hash (both are tested)
    import torch  # noqa: F811
    import zk.transcript as T
    from zk.field import P
    from zk.recur import zkpcs as Z
    rng = np.random.default_rng(1)
    shapes = {"F": ([9, 7, 7, 3], False), "W": ([10, 10, 8, 5, 0, 6], True), "H": ([6, 6, 4], True)}
    L = max(Z.Vec.need(s, h) for s, h in shapes.values())
    vecs = {nm: Z.Vec(nm, s, h, L) for nm, (s, h) in shapes.items()}
    data = {nm: [torch.from_numpy(rng.integers(0, P, size=1 << n).astype(np.int32)).cuda() for n in v.sizes]
            for nm, v in vecs.items()}
    cl = _claims(rng, vecs, data)
    kw = dict(queries=QUERIES, grind=GRIND)

    def prove():
        tr = T.Transcript(b"zkpcs", 4, hash=HASH)
        pc = Z.PCS(tr, True, L, **kw)
        for v in vecs.values():
            pc.add(v)
        fcap = pc.commit("F", data["F"], send=False)
        for nm in ("W", "H"):
            pc.commit(nm, data[nm])
        for nm in vecs:
            for _, val in cl[nm]:
                tr.send(np.asarray(val).reshape(1, -1))
        pc.open(cl)
        return tr, fcap, pc

    def verify(msgs, fcap, claims):
        tv = T.Transcript(b"zkpcs", 4, msgs=msgs, hash=HASH)
        pv = Z.PCS(tv, False, L, **kw)
        for v in vecs.values():
            pv.add(Z.Vec(v.name, v.sizes, v.hidden, L))
        pv.commit("F", cap=np.frombuffer(fcap, dtype="<u4").reshape(-1, 8).astype(np.int64))
        for nm in ("W", "H"):
            pv.commit(nm)
        for nm in vecs:
            for _, val in claims[nm]:
                tv.send(None)
        return pv.open(claims)

    tr, fcap, pc1 = prove()
    assert verify(tr.msgs, fcap, cl)
    print(f"opening verifies: L={L}, {tr.sent_bytes >> 10} KiB")
    tr2, _, pc2 = prove()
    assert tr.msgs[1] != tr2.msgs[1], "hiding commitments differ between proofs"
    inv2 = (P + 1) // 2
    for nm in ("W", "H"):                      # D_h(w^2) at every position pair, two commitments of the same data
        e1, e2 = [((st["cw"][0::8, 0::2].to(torch.int64) + st["cw"][0::8, 1::2].to(torch.int64)) * inv2 % P)
                  for st in (pc1.st[nm], pc2.st[nm])]  # committed column 8 h holds D_h (the others: masks only)
        same = (e1 == e2).double().mean().item()
        assert same < 0.01, f"{nm}: the even part of opened pairs repeats across commitments ({same:.3f})"
    print("opened pairs: data polynomial masked")
    for nm in ("W", "H"):                      # T = (1 - s0) D + s0 M with s0 in F_p^8: a base-field mask M would make
        v, st = vecs[nm], pc1.st[nm]           # every entry of T lie in span(1, s0), so T would give D back
        n2 = v.ncols << (v.Ld + 1)
        Mf = st["Mf"][:, :n2]
        base = (Mf[1:] == 0).all(dim=0).double().mean().item()
        assert Mf.shape[0] == 8 and base < 0.01, f"{nm}: the mask is not F_p^8-valued ({base:.3f} base entries)"
    print("masks: F_p^8-valued")

    def rejects(f):
        try:
            f()
        except (ValueError, AssertionError) as e:
            print("  rejected:", str(e)[:80])
            return True
        return False
    bad = {k: list(v) for k, v in cl.items()}
    t, val = bad["W"][2]
    bad["W"][2] = (t, (np.asarray(val) + 1) % P)
    assert rejects(lambda: verify(tr.msgs, fcap, bad))
    msgs = list(tr.msgs)
    i = len(msgs) - 2                          # the last tree's leaf values
    m = np.array(msgs[i], copy=True, order="C")
    m.reshape(-1)[3] = (m.reshape(-1)[3] + 1) % P
    msgs[i] = m
    assert rejects(lambda: verify(msgs, fcap, cl))
    print("wrong value, changed leaf: rejected")


def test_zkpcs():
    for h in ("blake3", "poseidon2"):          # the layer's own hash (zkl.HASH); the circuit's is Poseidon2
        print(f"-- final-layer hash: {h}", flush=True)
        env = dict(os.environ, ZK_HASH="poseidon2", ZK_ZKL_HASH=h)
        subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _run()
    else:
        test_zkpcs()
