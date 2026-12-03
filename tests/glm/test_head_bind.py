"""Layer 2 binds the head's C_W and h_circ (docs/zk/head-binding.md).  Layer 2 recorded once
from honest proof A, then filled (outer.fill, the per-shape path) with the layer-1 proofs of: honest B (control: no
failing assertion), and B' whose main proof uses the honest weights but whose label claims C_W' (layer 1 accepts it:
its weight pins hold; without the head pins layer 2 and every client with head(C_W') would accept).  Runs with
ZK_HASH=poseidon2."""
import os
import subprocess
import sys


def _run():
    import numpy as np
    import torch
    import zk.transcript as T
    from scripts import l1_models_glm as LM, zk_tiny_glm as Z
    from zk import llm
    from zk.field import P
    from zk.recur_glm import layer, outer, big
    from zk.recur_glm import stmtmap as SM
    from tests.test_llm import statement
    PCS = Z.PCS

    def fake_cw(M, seed, salt, bits, cw):
        sh = llm.Shp(M.cfg, LM.B_, LM.S_, *bits, LM.NGEN)
        tokens, targets = statement(M, LM.B_, LM.S_, LM.NGEN, seed=seed)
        msgs = llm.prove(M, sh, tokens, targets, C_W=cw, salt=salt)
        st = dict(x=[int(v) for v in tokens.reshape(-1).tolist()],
                  y=[int(v) for v in np.asarray(targets.cpu() if torch.is_tensor(targets) else targets).reshape(-1).tolist()])
        return dict(sh=sh, msgs=msgs, st=st, label=llm.statement(M, sh, tokens, targets, cw, None, bytes(32), salt),
                    nseq=sh.B, head=llm.statement_head(M, sh, cw))

    def layer1(ap, plan, p):
        doms = big.build_p2(plan, ap, p["msgs"], p["st"], p["label"], log=lambda *a: None)
        nsel = [d.n for d in doms if d.name == "algsel"][0]
        smap = SM.StatementMap(ap, plan, len(p["label"]), sel_n=nsel, src_rl=big.RL, nseq=p["nseq"])
        vk1 = layer.setup(doms, stmt=smap.support(), **PCS)
        tr = T.Transcript(layer.label(b"layer1", **PCS), 4)
        layer.prove(tr, doms, pub=smap.public(p["label"], p["st"]), aux=smap.aux(p["label"], p["st"]), **PCS)
        return tr.msgs, vk1, big.skeleton(doms), layer.statement_cols(doms), smap

    def commits(p):
        B = p["nseq"]
        x, y = np.asarray(p["st"]["x"]).reshape(B, -1), np.asarray(p["st"]["y"]).reshape(B, -1)
        return np.concatenate([llm.global_commit(p["head"])] + [llm.seq_commit(x[b], y[b]) for b in range(B)]).reshape(-1, 4)

    M = LM.model("qwen2")
    A = LM.make(M, 2, bytes(32), LM.BITS["qwen2"])
    B = LM.make(M, 7, bytes(range(32)), LM.BITS["qwen2"])
    Bf = fake_cw(M, 7, bytes(range(32)), LM.BITS["qwen2"], b"\xab" * 32)
    LM._cpu(M)
    ap, plan = Z.layer1(M, A)
    msA, vk1, vd1, sp1, smap = layer1(ap, plan, A)
    rt, X2, _ = outer.record(lambda: layer.verify(T.Transcript(layer.label(b"layer1", **PCS), 4, msgs=msA), vd1, vk1, sp1, pub=True,
                                                   defer=True, aux=True, **PCS), check=smap.check)
    _, _, _, (plan2, ap2) = outer.build(rt, X2)
    for name, p, want_fail in (("honest B", B, False), ("B' with C_W' in its label", Bf, True)):
        ms, vk1b, _, _, _ = layer1(ap, plan, p)
        assert vk1b == vk1
        try:
            outer.fill(plan2, ap2, ms, commits(p) % P)
            failed = False
        except AssertionError as e:
            failed = True
            print(f"  {name}: layer-2 circuit: {e}")
        assert failed == want_fail, name
    print("layer 2 binds C_W and h_circ: honest B fills, B' with another C_W in its label fails")


def test_head_bind():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _run()
    else:
        test_head_bind()
