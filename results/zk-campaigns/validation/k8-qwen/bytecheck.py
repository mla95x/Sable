"""Byte identity of keys and proofs with and without the (H5) checks (GPU).  Runs unchanged in the old tree (6518d47)
and the new one (k8-qwen): the declarations are passed only where the code has them.
  python bytecheck.py make OUT.pkl        tiny Qwen2 main proofs A, B (run once, in either tree: zk/ main prover untouched)
  python bytecheck.py hash OUT.pkl        sha256 of layer-1/2/3 keys and proofs: tiny Qwen chain (layer 1 of B with its
                                          statement map, layer 2, zero-knowledge layer per client: key digest, proof
                                          verified) and the synthetic chain of tests/test_outer (layers 1-3)"""
import hashlib, pickle, sys
import numpy as np


def H(b):
    return hashlib.sha256(b).hexdigest()


def hv(vk):
    return H(pickle.dumps(vk, protocol=5))


def hm(msgs):
    from zk import proofio
    return H(proofio.dumps(msgs))


def new_code():
    from zk.recur import stmtmap
    return hasattr(stmtmap.StatementMap, "support")


def make(out):
    from scripts import l1_models as LM
    M = LM.model("qwen2")
    A = LM.make(M, 2, bytes(32), LM.BITS["qwen2"])
    B = LM.make(M, 7, bytes(range(32)), LM.BITS["qwen2"])
    for p in (A, B):
        p.pop("sh")
    pickle.dump(LM._cpu(dict(M=M, A=A, B=B)), open(out, "wb"))
    print("main proofs", hm(A["msgs"]), hm(B["msgs"]))


def tiny(src):
    import zk.transcript as T
    from scripts import l1_models as LM, zk_tiny as Z
    from zk.recur import layer, outer, zkl, big
    from zk.recur import stmtmap as SM
    PCS = Z.PCS
    D = pickle.load(open(src, "rb"))
    M, A, B = D["M"], D["A"], D["B"]
    LM._cpu(M)
    ap, plan = Z.layer1(M, A)
    p = B
    nw = new_code()
    doms = big.build_p2(plan, ap, p["msgs"], p["st"], p["label"], log=lambda *a: None)
    nsel = [d.n for d in doms if d.name == "algsel"][0]
    smap = SM.StatementMap(ap, plan, len(p["label"]), sel_n=nsel, src_rl=big.RL, nseq=p["nseq"])
    X1 = smap.public(p["label"], p["st"])
    vk1 = layer.setup(doms, stmt=smap.support(), **PCS) if nw else layer.setup(doms, **PCS)
    tr = T.Transcript(layer.label(b"layer1", **PCS), 4)
    layer.prove(tr, doms, pub=X1, aux=smap.aux(p["label"], p["st"]), **PCS)
    out = {"tiny layer1 vk": hv(vk1), "tiny layer1 proof": hm(tr.msgs)}
    vd1, sp1 = big.skeleton(doms), layer.statement_cols(doms)
    rt, X2, lay = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"layer1", **PCS), 4, msgs=tr.msgs), vd1,
                                                     vk1, sp1, pub=True, defer=True, aux=True, **PCS), check=smap.check)
    d2, vd2, sp2, _ = outer.build(rt, X2)
    vk2 = layer.setup(d2, stmt=sp2, **PCS) if nw else layer.setup(d2, **PCS)
    tr2 = T.Transcript(layer.label(b"outer", **PCS), 4)
    layer.prove(tr2, d2, pub=X2, **PCS)
    out.update({"tiny layer2 vk": hv(vk2), "tiny layer2 proof": hm(tr2.msgs)})
    for q in range(p["nseq"]):
        rt, X3, _ = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"outer", **PCS), 4, msgs=tr2.msgs), vd2,
                                                       vk2, sp2, pub=True, **PCS), rows=[0, 1, 2 + 2 * q, 3 + 2 * q])
        d3, vd3, sp3, _ = outer.build(rt, X3)
        vk3 = zkl.setup(d3, spec=sp3, nx=np.asarray(X3).reshape(-1, 4).shape[0], **PCS)
        tz = zkl.transcript()
        zkl.prove(tz, d3, vk3, X3, **PCS)
        K = dict(vk=vk3, vdoms=vd3, spec=sp3)
        ok = Z.final(tz.msgs, K, *Z.client(p, q))
        out[f"tiny zk layer client {q} key digest"] = zkl.key_digest(vk3).hex()
        out[f"tiny zk layer client {q} verifies"] = str(bool(ok))
    return out


def synthetic():
    import zk.transcript as T
    from zk.recur import layer, outer
    from tests.test_outer import layer1, PCS
    nw = new_code()
    if nw:
        from tests.test_p2layer1 import stmt_decl
    d1, vd1, sp1 = layer1(3)
    out = {}
    X, lab, doms, vdoms, spec, decl = outer.digest(b"statement A"), layer.label(b"layer1", **PCS), d1, vd1, sp1, None
    for k in (1, 2, 3):
        kw = ({"stmt": stmt_decl(doms) if k == 1 else spec} if nw else {})
        vk = layer.setup(doms, **kw, **PCS)
        tr = T.Transcript(lab, 4)
        layer.prove(tr, doms, pub=X, **PCS)
        out[f"synthetic layer{k} vk"], out[f"synthetic layer{k} proof"] = hv(vk), hm(tr.msgs)
        if k == 3:
            break
        rt, Xn, _ = outer.record(lambda: layer.verify(T.Transcript(lab, 4, msgs=tr.msgs), vdoms, vk, spec, pub=True,
                                                       defer=(k == 1), **PCS))
        doms, vdoms, spec, _ = outer.build(rt, Xn)
        X, lab = Xn, layer.label(b"outer", **PCS)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        from zk.recur import codeid
        print("code id", codeid.code_id(), "checks", new_code(), flush=True)
        res = {**synthetic(), **tiny(sys.argv[2])}
        for k, v in res.items():
            print(f"HASH {k}: {v}", flush=True)
