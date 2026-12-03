"""Per-shape preparation of the outer layers (outer.prepare / outer.fill): layers 2 and 3 are recorded on the
chain of statement A, prepared (through a cachefile round trip), and filled with the messages of the chain of
statement B; the filled layers must give the same statement spec and the same proof, message for message,
as layers recorded and built on B itself, also when filled on the GPU and assembled from a skeleton captured on A.
Runs with ZK_HASH=poseidon2."""
import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np
from tests.glm.test_p2layer1 import stmt_decl

D = 4
PCS = dict(queries=20, grind=4)


def _h(msgs):
    from zk import proofio
    return hashlib.sha256(proofio.dumps(msgs)).hexdigest()[:16]


def _same_spec(a, b):
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, tuple):
            assert all(np.array_equal(u, v) for u, v in zip(x, y)), k
        else:
            assert np.array_equal(np.asarray(x), np.asarray(y)), k


def _checks():
    import zk.transcript as T
    from zk.recur_glm import layer, outer, cachefile
    from tests.glm.test_outer import layer1

    def chain(seed, stmt):
        """Layers 1-3 recorded and built: per layer k = 2, 3 (prover domains, spec, (plan, ap), public
        input, the verified layer's messages), and the final layer's proof messages."""
        doms, vdoms, spec = layer1(seed)
        X, lab, out = outer.digest(stmt), layer.label(b"layer1", **PCS), []
        for k in (2, 3):
            vk = layer.setup(doms, stmt=stmt_decl(doms) if k == 2 else spec, **PCS)
            tr = T.Transcript(lab, D)
            layer.prove(tr, doms, pub=X, **PCS)
            rt, Xn, _ = outer.record(lambda: layer.verify(T.Transcript(lab, D, msgs=tr.msgs), vdoms, vk, spec,
                                                           pub=True, defer=(k == 2), **PCS))
            doms, vdoms, spec, pa = outer.build(rt, Xn)
            out.append((doms, spec, pa, Xn, tr.msgs))
            X, lab = Xn, layer.label(b"outer", **PCS)
        tr = T.Transcript(lab, D)
        layer.prove(tr, doms, pub=X, **PCS)
        return out, tr.msgs

    A, _ = chain(3, b"statement A")
    B, finB = chain(5, b"statement B")
    with tempfile.TemporaryDirectory() as tmp:
        for k, (a, b) in zip((2, 3), zip(A, B)):
            path = os.path.join(tmp, f"layer{k}.prep")
            cachefile.save(outer.prepare(*a[2], a[3]), path)
            P = cachefile.load(path)
            doms_ref, spec_ref, _, Xb, msgs_b = b
            doms, spec = outer.fill(P["plan"], P["ap"], msgs_b, Xb)
            _same_spec(spec, spec_ref)
            lab = layer.label(b"outer", **PCS)
            t1, t2 = T.Transcript(lab, D), T.Transcript(lab, D)
            layer.prove(t1, doms_ref, pub=Xb, **PCS)
            layer.prove(t2, doms, pub=Xb, **PCS)
            assert _h(t1.msgs) == _h(t2.msgs), f"layer {k}: the filled layer's proof differs"
            print(f"layer {k}: B filled from A's preparation = B recorded ({_h(t2.msgs)}, {len(t2.msgs)} messages)")
            # on the GPU (outer_cached ZK_OUTGPU): node values on the device, the skeleton captured on the first
            # fill (from A's messages) and B's domains assembled from it
            sk = os.path.join(tmp, f"layer{k}.skel")
            outer.fill(P["plan"], P["ap"], a[4], a[3], host=True, gpu=True, skel=sk)
            for name, kw in (("GPU", dict(gpu=True)), ("GPU, skeleton", dict(gpu=True, skel=sk))):
                doms_g, spec_g = outer.fill(P["plan"], P["ap"], msgs_b, Xb, host=True, **kw)
                _same_spec(spec_g, spec_ref)
                t3 = T.Transcript(lab, D)
                layer.prove(t3, doms_g, pub=Xb, **PCS)
                assert _h(t3.msgs) == _h(t1.msgs), f"layer {k}: the {name} fill's proof differs"
                print(f"layer {k}: {name} fill = B recorded")
    assert _h(t2.msgs) == _h(finB)


def test_outerprep():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _checks()
    else:
        test_outerprep()
        print("outer layers: a proof filled from another proof's preparation equals its own record")
