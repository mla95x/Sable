"""outer.fill on the host vs on the GPU (with and without the per-shape skeleton): build times and the
proofs' transcript digests, which must agree.
usage: python -m scripts.outer_gpucheck_glm PREP VERIFIED_PROOF SKELDIR [zk]   (ZK_HASH=poseidon2)"""
import hashlib
import shutil
import sys
import time
import numpy as np
import torch
from zk import proofio, kern
from zk.transcript import Transcript
from zk.recur_glm import cachefile, layer, outer, zkl


def h(msgs):
    return hashlib.sha256(proofio.dumps(msgs)).hexdigest()[:16]


def main(pp, proof, skel, zk=False):
    msgs = proofio.loads(open(proof, "rb").read())
    R = cachefile.load(pp)
    plan, ap = R["plan"], R["ap"]
    X = np.asarray(ap.g.rt.statement["pub"], dtype=np.int64).reshape(-1, 4)
    shutil.rmtree(skel, ignore_errors=True)
    out = {}
    for name, kw in (("host", {}), ("gpu", dict(gpu=True)), ("gpu+capture", dict(gpu=True, skel=skel)),
                     ("gpu+skeleton", dict(gpu=True, skel=skel)), ("gpu+skeleton(2)", dict(gpu=True, skel=skel))):
        torch.cuda.synchronize()
        t0 = time.time()
        doms, spec = outer.fill(plan, ap, msgs, X, host=True, log=print, **kw)
        torch.cuda.synchronize()
        tb = time.time() - t0
        t0 = time.time()
        if zk:
            vk = zkl.setup(doms, spec=spec, nx=np.asarray(X).reshape(-1, 4).shape[0])
            tr = zkl.transcript()
            # zkl.prove draws fresh masking randomness: compare the statement spec and verification key instead
            zkl.prove(tr, doms, vk, X)
            d = zkl.key_digest(vk).hex()[:16]
            Xf = zkl.verify(zkl.transcript(tr.msgs), outer.vdomains(plan, ap), vk, spec)
            assert np.array_equal(np.asarray(Xf, dtype=np.int64) % 2130706433, X % 2130706433), "zk proof does not verify"
        else:
            tr = Transcript(layer.label(b"outer"), 4)
            with kern.fast_long():
                layer.prove(tr, doms, pub=X)
            d = h(tr.msgs)
        torch.cuda.synchronize()
        sp = hashlib.sha256(repr(sorted((k, np.asarray(v[0] if isinstance(v, tuple) else v).tobytes().hex()[:64])
                                        for k, v in spec.items())).encode()).hexdigest()[:16]
        out[name] = (d, sp)
        print(f"{name:16s} build {tb:6.2f}s  prove {time.time() - t0:6.2f}s  digest {d}  spec {sp}", flush=True)
        del doms
    assert len(set(out.values())) == 1, out
    print("all builds give the same proof")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], len(sys.argv) > 4)
