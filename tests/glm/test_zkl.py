"""The zero-knowledge final layer (zk/recur/zkl.py) on the toy chain of tests/test_outer.py: layer 1, layer 2
(deferring its statement claims), then the zero-knowledge layer proving layer 2's verifier; the final
verifier checks it and the deferred claims.  Checks: the chain verifies; two proofs of one witness share
no revealed value but the public input; the verification key is the same for another layer-1 proof of
the same shape; another statement, a changed public input, round message, claimed value and opened leaf
are rejected.  Runs with ZK_HASH=poseidon2."""
import os
import subprocess
import sys
import numpy as np

D = 4
PCS = dict(queries=20, grind=4)


def _chain(seed, stmt):
    import zk.transcript as T
    from zk.recur_glm import layer, outer
    from tests.glm.test_outer import layer1
    from tests.glm.test_p2layer1 import stmt_decl
    d1, vd1, sp1 = layer1(seed)
    vk1 = layer.setup(d1, stmt=stmt_decl(d1), **PCS)
    tr = T.Transcript(layer.label(b"layer1", **PCS), D)
    layer.prove(tr, d1, pub=outer.digest(stmt), **PCS)
    rt, X2, lay = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"layer1", **PCS), D, msgs=tr.msgs), vd1, vk1, sp1,
                                                     pub=True, defer=True, **PCS))
    d2, vd2, sp2, _ = outer.build(rt, X2)
    vk2 = layer.setup(d2, stmt=sp2, **PCS)
    tr = T.Transcript(layer.label(b"outer", **PCS), D)
    layer.prove(tr, d2, pub=X2, **PCS)
    rt, X3, _ = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"outer", **PCS), D, msgs=tr.msgs), vd2, vk2, sp2,
                                                   pub=True, **PCS))
    d3, vd3, sp3, _ = outer.build(rt, X3)
    return d3, vd3, sp3, X3, lay, sp1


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
    from zk.recur_glm import zkl, outer
    stmt = b"statement A"
    d3, vd3, sp3, X3, lay, sp1 = _chain(3, stmt)
    vk = zkl.setup(d3, spec=sp3, nx=np.asarray(X3).reshape(-1, 4).shape[0], **PCS)

    def prove(X=X3):
        tr = zkl.transcript()
        zkl.prove(tr, d3, vk, X, **PCS)
        return tr.msgs

    def final(msgs, st=stmt):
        X = zkl.verify(zkl.transcript(msgs), vd3, vk, sp3, **PCS)
        return outer.final_check(X, st, lay, sp1)
    m1 = prove()
    assert final(m1)
    print(f"zero-knowledge layer verifies: {sum(len(m) if isinstance(m, bytes) else 4 * np.size(m) for m in m1) >> 10} KiB")
    m2 = prove()
    assert final(m2)
    v1 = np.concatenate([np.asarray(m, dtype=np.int64).reshape(-1) for m in m1[1:] if not isinstance(m, bytes)])
    v2 = np.concatenate([np.asarray(m, dtype=np.int64).reshape(-1) for m in m2[1:] if not isinstance(m, bytes)])
    common = np.intersect1d(v1[v1 > 1], v2[v2 > 1])
    assert np.array_equal(m1[0], m2[0]) and common.size <= 2, common.size
    print(f"two proofs share only the public input ({common.size} coincidences among {v1.size} values)")

    d3b, _, sp3b, _, _, _ = _chain(5, b"statement B")
    assert zkl.setup(d3b, spec=sp3b, nx=np.asarray(X3).reshape(-1, 4).shape[0], **PCS) == vk
    print("the verification key is the same for another layer-1 proof")

    assert _rejects(lambda: final(m1, b"statement B"))
    print("another statement: rejected")
    Xb = X3.copy()
    Xb[-1, 0] = (Xb[-1, 0] + 1) % P
    assert _rejects(lambda: final(prove(Xb)))
    print("a proof of another public input: rejected")

    def tamper(i, k=0):
        msgs = list(m1)
        m = np.array(msgs[i], copy=True, order="C")
        m.reshape(-1)[k] = (m.reshape(-1)[k] + 1) % P
        msgs[i] = m
        return msgs
    arr = [i for i, m in enumerate(m1) if not isinstance(m, bytes)]
    DG = zkl.Shape(d3, vk["ext"]).DG
    rnd = next(i for i in arr if np.shape(m1[i]) == (DG + 1, D))
    assert _rejects(lambda: final(tamper(0)))
    assert _rejects(lambda: final(tamper(rnd)))
    fin = next(i for i in range(rnd, len(m1)) if np.shape(m1[i]) != np.shape(m1[rnd]))
    assert _rejects(lambda: final(tamper(fin)))
    assert _rejects(lambda: final(tamper(arr[-1], 5)))
    print("changed public input, round message, claimed value, opened leaf: rejected")
    pth = [i for i, m in enumerate(m1) if isinstance(m, bytes)][-1]            # the last Merkle paths message
    msgs = list(m1)
    msgs[pth] = bytes([msgs[pth][0] ^ 1]) + msgs[pth][1:]
    assert _rejects(lambda: final(msgs))
    other = "poseidon2" if zkl.HASH == "blake3" else "blake3"
    assert _rejects(lambda: zkl.verify(zkl.transcript(m1, hash=other), vd3, vk, sp3, **PCS))
    assert _rejects(lambda: zkl.verify(zkl.transcript(m1, hash=other), vd3, zkl.setup(d3, hash=other, spec=sp3, nx=np.asarray(X3).reshape(-1, 4).shape[0], **PCS), sp3, **PCS))
    print(f"changed Merkle path; the proof under the other hash ({other}): rejected ({zkl.HASH} layer)")
    vk2 = dict(vk, ext=[not vk["ext"][0]] + list(vk["ext"][1:]))
    vk3 = dict(vk, fcap=bytes([vk["fcap"][0] ^ 1]) + vk["fcap"][1:])
    for v in (vk2, vk3):
        try:                                   # the first challenge already differs: the key is absorbed
            zkl.verify(zkl.transcript(m1), vd3, v, sp3, **PCS)
            assert False, "a proof verified under another key"
        except ValueError as e:
            assert "grinding" in str(e) or "cap" in str(e) or "shape" in str(e), e
    print("the proof under a key with another padding decision or fixed commitment: rejected")
    # the whole key is bound: parameters (absorbed, and not taken from the caller), domains and statement spec
    import copy
    vk4 = dict(vk, params=dict(vk["params"], queries=vk["params"]["queries"] + 1))
    assert _rejects(lambda: zkl.verify(zkl.transcript(m1), vd3, vk4, sp3))
    assert _rejects(lambda: zkl.verify(zkl.transcript(m1), vd3, vk, sp3, queries=PCS["queries"] - 1))
    sp_bad = dict(sp3)
    k_arr = next(k for k, v in sp3.items() if isinstance(v, np.ndarray) and v.size)
    sp_bad[k_arr] = sp3[k_arr].copy()
    sp_bad[k_arr].reshape(-1)[0] += 1
    vd_bad = copy.copy(vd3)
    di = next(i for i, d in enumerate(vd3) if d.constraints)
    vd_bad[di] = copy.copy(vd3[di])
    vd_bad[di].constraints = vd3[di].constraints[1:]
    for args in ((vd3, vk, sp_bad), (vd_bad, vk, sp3)):
        try:
            zkl.verify(zkl.transcript(m1), *args, **PCS)
            assert False, "a proof verified with other domains or another statement spec"
        except ValueError as e:
            assert "differ from the verification key" in str(e), e
    print("a key with other parameters, a changed statement spec or a dropped constraint: rejected")
    for extra in (b"\x00", np.zeros((1, 4), dtype=np.int64)):
        assert _rejects(lambda: zkl.verify(zkl.transcript(list(m1) + [extra]), vd3, vk, sp3, **PCS))
    print("a proof with a trailing message: rejected")


def test_zkl():
    for h in ("blake3", "poseidon2"):          # the layer's own hash (zkl.HASH); the circuit's is Poseidon2
        print(f"-- final-layer hash: {h}", flush=True)
        env = dict(os.environ, ZK_HASH="poseidon2", ZK_ZKL_HASH=h)
        subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_zkl()
