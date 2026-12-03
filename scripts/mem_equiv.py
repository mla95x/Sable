"""Equivalence of two trees' host-built layer-1 arrays on CPU: record the synthetic protocols, build the plans,
the per-shape DAG arrays (alg._dag_arrays, dagdev.shape_arrays) and the Poseidon2 chip's per-shape arrays
(p2chip._shape via PC.PREP, computed then reloaded), and the host-built layer-1 domains; print sha256 of every array
and a digest of every column.  Run under each tree and diff the outputs:

  git archive REF zk tests scripts | tar -x -C OLD
  CUDA_VISIBLE_DEVICES= ZK_HASH=poseidon2 PYTHONPATH=. python scripts/mem_equiv.py DIR_NEW > new.txt
  (cd OLD && CUDA_VISIBLE_DEVICES= ZK_HASH=poseidon2 PYTHONPATH=OLD python /path/scripts/mem_equiv.py DIR_OLD > old.txt)
  diff new.txt old.txt"""
import hashlib, os, sys, tempfile, inspect
import numpy as np
out_dir = sys.argv[1]
from zk import transcript as T
from zk.transcript import Transcript
from zk.recur_glm import trx, p2chip as PC, algchip as AC, trxchip as X, alg, dagdev

X.HOST[0] = True
kw = {"coverage_check": False} if "coverage_check" in inspect.signature(PC.Plan.__init__).parameters else {}


def h(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(repr((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()[:16]


def run(name, proto, label, seed):
    tr = Transcript(label, 4)
    proto(tr, np.random.default_rng(seed))
    rt = trx.record(lambda: proto(T.Transcript(label, 4, msgs=tr.msgs)))
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit, **kw)
    lines = []
    kind, Dn, a, b, sc, (cn, crow), srcs, asr = alg._dag_arrays(rt.alg)
    lines.append(f"{name} dag_arrays " + " ".join(h(x) for x in (kind, Dn, a, b, sc, cn, crow, asr)) + " " +
                 " ".join(f"{c}:{h(v)}" for c, v in sorted(srcs.items())))
    del rt.alg._arr
    prep = os.path.join(out_dir, name)
    os.makedirs(prep, exist_ok=True)
    S = dagdev.shape_arrays(rt.alg, prep)
    lines.append(f"{name} shape_arrays " + " ".join(f"{k}:{h(S[k])}" for k in sorted(["kind", "Dn", "a", "b", "sc", "cn", "cval", "asr", "src_m", "src_x", "src_k", "src_q", "src_s", "src_p"]) if os.path.exists(os.path.join(prep, "dag", k + ".npy"))))
    PC.PREP[0] = os.path.join(prep, "p2")
    os.makedirs(PC.PREP[0], exist_ok=True)
    for rep in range(2):                    # first: computed and saved; second: from the files
        plan.__dict__.pop("_shapec", None)
        W = PC.witness(plan, rt.msgs)
        V, bad = AC.node_values(ap, rt.msgs, W["draws"], W["qs"])
        WA = AC.witness(ap, V, W["draws"])
        doms = PC.domains(plan, W) + AC.domains(ap, WA)
        lines.append(f"{name} domains[{rep}] " + h(np.array([int(h(np.asarray(c.data if not hasattr(c.data, 'cpu') else c.data.cpu().numpy())), 16) & 0x7fffffff for d in doms for c in d.cols])))
    for f in sorted(os.listdir(PC.PREP[0])):
        if f.endswith(".npy"):
            lines.append(f"{name} p2prep {f} {h(np.load(os.path.join(PC.PREP[0], f)))}")
    PC.PREP[0] = None
    return lines


from tests.glm.test_p2layer1 import _protocol
from tests.glm.test_algchip import protocol as algebra
res = run("p2layer1", _protocol, b"l1-p2", 3) + run("algchip", algebra, b"l1-test", 3)
print("\n".join(res))
