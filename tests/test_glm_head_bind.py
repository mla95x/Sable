"""Layer 2 binds the GLM head (docs/zk/head-binding.md, for GLM: stmtmap._head_pins asserts the label's 'GLM|' | h_circ
halves against the recorded values).  Layer 1 recorded from honest proof A; layer 2 recorded from A's layer-1
proof, then filled (outer.fill) with the layer-1 proofs of honest B (control: fills) and of B', a main proof whose
coordinator labels it with another h_circ (glmproof.statement patched) while its ranks prove the honest model:
layer 1 accepts B' (its circuit holds the honest model; h_circ is only label bytes), layer 2 must fail.
Control: with stmtmap._head_pins a no-op, B' fills.
Needs 2 GPUs:

  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 python -m tests.test_glm_head_bind"""
import numpy as np


def main():
    import torch
    import zk.transcript as T
    from zk import glmdist as GD, glmproof as GP, ext, llm
    from zk.field import P
    from zk.recur_glm import trx, p2rec, layer, outer, big
    from zk.recur_glm import stmtmap as SM
    from scripts.glm_layer1 import inputs, verifier, statement, label_of, nseq_of_label
    from scripts.layer1_cached_glm import AlgData
    from zk.recur_glm import algchip as AC, p2chip as PC
    from zk import glmrelease

    def main_proof(name, fake_hc=False):
        spec, rel, C_T, toks, targets = inputs(name)
        st0 = GP.statement
        if fake_hc:                         # the label's head names another configuration
            def st_fake(*a, **k):
                lab = bytearray(st0(*a, **k))
                lab[4] ^= 1                 # first byte of h_circ
                return bytes(lab)
            GP.statement = st_fake
        try:
            proof, _, _, _ = GD.prove(spec, 2, [0, 1])
            label = GP.statement(*_stmt_args(spec, rel, toks, targets)) if fake_hc else label_of(rel, toks, targets)
        finally:
            GP.statement = st0
        return dict(spec=spec, rel=rel, C_T=C_T, toks=toks, targets=targets, proof=proof, label=label,
                    st=statement(toks, targets))

    def _stmt_args(spec, rel, toks, targets):
        from scripts.glm_layer1 import model_view
        return (model_view(rel), toks.cuda(), targets.cuda(), rel["cb"])

    A, B, Bf = main_proof("tiny"), main_proof("tiny:7"), main_proof("tiny:7", fake_hc=True)
    assert Bf["label"] != B["label"]
    ext.CPU[0] = True
    rt = trx.record(verifier(A["spec"], A["rel"], A["C_T"], A["toks"], A["targets"], A["proof"], pin=True),
                    statement=A["st"])
    ext.CPU[0] = False
    order = list(rt.sh.order)
    rt.vocab = int(glmrelease.config(A["rel"]).V)
    ap = AC.APlan(AlgData(rt.alg, A["st"]), rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    lab1 = layer.label(b"layer1")

    def layer1(p):
        msgs = p2rec.flatten(p["proof"], order)
        doms = big.build_p2(plan, ap, msgs, p["st"], p["label"], log=lambda *a: None)
        nsel = [d.n for d in doms if d.name == "algsel"][0]
        smap = SM.StatementMap(ap, plan, len(p["label"]), sel_n=nsel, src_rl=big.RL, nseq=nseq_of_label(p["label"]))
        vk1 = layer.setup(doms, stmt=smap.support())
        tr = T.Transcript(lab1, 4)
        layer.prove(tr, doms, pub=smap.public(p["label"], p["st"]), aux=smap.aux(p["label"], p["st"]))
        return tr.msgs, vk1, big.skeleton(doms), layer.statement_cols(doms), smap

    def commits(p):
        n = nseq_of_label(p["label"])
        head = p["label"][:len(p["label"]) - 32 * n - 65]
        x, y = np.asarray(p["st"]["x"]).reshape(n, -1), np.asarray(p["st"]["y"]).reshape(n, -1)
        return np.concatenate([llm.global_commit(head)] + [llm.seq_commit(x[b], y[b]) for b in range(n)]).reshape(-1, 4)

    msA, vk1, vd1, sp1, smap = layer1(A)
    rt2, X2, _ = outer.record(lambda: layer.verify(T.Transcript(lab1, 4, msgs=msA), vd1, vk1, sp1, pub=True,
                                                    defer=True, aux=True), check=smap.check)
    _, _, _, (plan2, ap2) = outer.build(rt2, X2)
    for name, p, want_fail in (("honest B", B, False), ("B' with another h_circ in its label", Bf, True)):
        ms, vk1b, _, _, _ = layer1(p)
        assert vk1b == vk1
        try:
            outer.fill(plan2, ap2, ms, commits(p) % P)
            failed = False
        except AssertionError as e:
            failed = True
            print(f"  {name}: layer-2 circuit: {str(e)[:160]}")
        assert failed == want_fail, name
    print("GLM layer 2 binds h_circ: honest B fills, B' with another h_circ in its label fails")


if __name__ == "__main__":
    main()
