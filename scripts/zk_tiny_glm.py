"""The chain with the zero-knowledge layer on a tiny model's Poseidon2 main proof (scripts/l1_p2_glm.py makes
DIR/ab.pkl): layer 1 of proof B with the statement digest (zk/recur/stmtmap.py) as public input, layer 2
checking layer 1's statement columns in the circuit with the statement private, the zero-knowledge layer
proving layer 2's verifier; the final verifier needs only the statement.

  ZK_HASH=poseidon2 python -m scripts.zk_tiny_glm DIR"""
import os
import pickle
import sys
import time
import numpy as np
import zk.transcript as T
from zk import llm
from zk.recur_glm import trx, trxchip as X_, p2chip as PC, algchip as AC, layer, outer, zkl, big
from zk.recur_glm import stmtmap as SM
from tests.test_cpuverify import SH

PCS = dict(queries=20, grind=4)


def layer1(M, A):
    """Record the main verifier (proof A) once: (plans, statement map)."""
    sh = llm.Shp(M.cfg, *SH)
    X_.HOST[0] = True
    rt = trx.record(lambda: llm.verify(M, sh, A["tokens"], A["targets"], A["msgs"], C_W=A["cw"], cpu=True),
                    statement=A["st"])
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    return ap, plan


def chain(ap, plan, p, log=print, claim=None, xpad=None):
    """Layers 1, 2 and the zero-knowledge layer for proof p: (zero-knowledge proof messages, keys);
    claim: the statement layer 1 takes as public input (default p's; tests: another one); xpad (tests): a value
    written into the padding of layer 1's public input (a cheating prover's free element)."""
    claim = claim or p
    t0 = time.time()
    doms = big.build_p2(plan, ap, p["msgs"], p["st"], p["label"], log=lambda *a: None)
    nsel = [d.n for d in doms if d.name == "algsel"][0]
    smap = SM.StatementMap(ap, plan, len(p["label"]), sel_n=nsel, src_rl=big.RL, nseq=p["nseq"])
    X1 = smap.public(claim["label"], claim["st"])
    if xpad is not None:
        n_st = smap.n_enc + sum(smap.st_len.values())
        assert X1.size > n_st, "no padding in this public input"
        X1 = X1.copy()
        X1.reshape(-1)[n_st] = xpad
    vk1 = layer.setup(doms, stmt=smap.support(), **PCS)
    tr = T.Transcript(layer.label(b"layer1", **PCS), 4)
    layer.prove(tr, doms, pub=X1, aux=smap.aux(claim["label"], claim["st"]), **PCS)
    vd1, sp1 = big.skeleton(doms), layer.statement_cols(doms)
    log(f"layer 1: {time.time() - t0:.0f}s, {tr.sent_bytes >> 10} KiB")
    t0 = time.time()
    rt, X2, lay = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"layer1", **PCS), 4, msgs=tr.msgs), vd1, vk1, sp1,
                                                     pub=True, defer=True, aux=True, **PCS), check=smap.check)
    assert not lay and X2.shape == (2 + 2 * p["nseq"], 4)
    d2, vd2, sp2, _ = outer.build(rt, X2)
    vk2 = layer.setup(d2, stmt=sp2, **PCS)
    tr = T.Transcript(layer.label(b"outer", **PCS), 4)
    layer.prove(tr, d2, pub=X2, **PCS)
    log(f"layer 2: {time.time() - t0:.0f}s, {len(rt.alg.ops):,} ops, {tr.sent_bytes >> 10} KiB")
    out = {}
    for q in range(p["nseq"]):                 # one zero-knowledge proof per client (sequence q)
        t0 = time.time()
        rt, X3, _ = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"outer", **PCS), 4, msgs=tr.msgs), vd2, vk2, sp2,
                                                       pub=True, **PCS), rows=[0, 1, 2 + 2 * q, 3 + 2 * q])
        d3, vd3, sp3, _ = outer.build(rt, X3)
        vk3 = zkl.setup(d3, spec=sp3, nx=np.asarray(X3).reshape(-1, 4).shape[0], **PCS)
        tz = zkl.transcript()
        zkl.prove(tz, d3, vk3, X3, **PCS)
        log(f"zero-knowledge layer, client {q}: {time.time() - t0:.0f}s, {tz.sent_bytes >> 10} KiB")
        K = dict(vk=vk3, vdoms=vd3, spec=sp3, vk2=vk2, vk1=vk1)
        if "sh" in p:
            K["seq"] = (p["sh"].cfg.V, p["sh"].S, p["sh"].ng)
        out[q] = (tz.msgs, K)
    return out


def final(msgs, K, head, x, y):
    """Client q's verifier: its zero-knowledge proof, the statement's head (llm.statement_head: model, policy,
    shape) and its own sequence (prompt and reply tokens x, targets y)."""
    X = zkl.verify(zkl.transcript(msgs), K["vdoms"], K["vk"], K["spec"], **PCS)
    want = np.concatenate([llm.global_commit(head), llm.seq_commit(x, y)]).reshape(4, 4)
    if not np.array_equal(np.asarray(X) % (2**31 - 2**24 + 1), want):
        raise ValueError("final: the proof is for another statement")
    if "seq" in K:                             # the client's own check of its sequence (vocabulary, stop rule, ...)
        V, S, ng = K["seq"]
        llm.check_sequence(llm.Policy(), V, S, ng, x, y)
    return True


def client(p, q):
    """Client q's view of proof p: (head, x_q, y_q)."""
    x = np.asarray(p["st"]["x"]).reshape(p["nseq"], -1)[q]
    y = np.asarray(p["st"]["y"]).reshape(p["nseq"], -1)[q]
    return p["head"], x, y


def main():
    d = pickle.load(open(os.path.join(sys.argv[1], "ab.pkl"), "rb"))
    M, A, B = d["M"], d["A"], d["B"]
    t0 = time.time()
    ap, plan = layer1(M, A)
    print(f"record {time.time() - t0:.0f}s")
    res = chain(ap, plan, B)
    for q, (msgs, K) in res.items():
        t0 = time.time()
        assert final(msgs, K, *client(B, q))
        print(f"client {q}: final verify {time.time() - t0:.2f}s: True")
        for other in [r for r in range(B["nseq"]) if r != q]:
            try:
                final(msgs, K, *client(B, other))
                raise AssertionError("accepted another client's sequence")
            except ValueError:
                print(f"client {q}'s proof with sequence {other}: rejected")


if __name__ == "__main__":
    main()
