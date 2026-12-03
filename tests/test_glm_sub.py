"""One GLM sub-block of a calibrated tiny model, proved and verified in isolation:
hc -> (MLA | KDA | MLP | MoE) -> mix, with every routed claim checked against the committed
data and every lookup tuple against the GLM table (testctx).

usage: python -m tests.test_glm_sub {mla,kda,mlp,moe} [T]"""
import sys
import time
import torch
from zk import glm_ref as R
from zk import glm_model as G
from zk import glm as GL
from zk import gtables as gt
from zk import gadgets as gd
from zk import tables as tb
from zk.transcript import Transcript
from zk.testctx import MemStore, TCtx, host_columns
from zk.llm import rm
from zk import gkr

_M = {}


def model(T, seed=0):
    if T not in _M:
        cfg = R.tiny_cfg()
        get = R.random_get(cfg, seed=seed, device="cuda")
        toks = torch.randint(0, cfg.V, (T,), generator=torch.Generator().manual_seed(3))
        M = G.quantize(cfg, get, toks, dev="cuda", f_h=17)
        tg = gt.GTab(M)
        tg.use()
        t0 = time.time()
        tcols = host_columns(tb.build_columns(tg.values("cpu"), "cpu"))
        print(f"table {time.time() - t0:.0f}s", flush=True)
        _M[T] = (M, toks, tg, tcols)
    return _M[T]


class GP:
    def __init__(self, ctx, M, gtab, T, cb):
        self.ctx, self.M, self.gtab = ctx, M, gtab
        self.T, self.t, self.cb, self.n = T, (T - 1).bit_length(), cb, M.cfg.hc
        self.d = M.cfg.d
        self.Kd = self.d >> cb


def run(kind, T=64, cb=7):
    M, toks, tg, tcols = model(T)
    cfg = M.cfg
    l = {"mla": 3, "kda": 0, "mlp": 0, "moe": 1}[kind]
    sub = 1 if kind in ("mlp", "moe") else 0
    Ly = M.layers[l]
    X = G.embed(M, toks.cuda())
    for L_ in M.layers[:l]:
        X = G.layer_forward(M, L_, X)
    if sub == 1:
        post, C, x = G.hc_pre(M, Ly.hc[0], X)
        qp, Eh = G.rmsnorm_in(M, x)
        y = G.mla(M, Ly, qp, Eh) if Ly.mla else G.kda(M, Ly, qp, Eh)
        X = G.hc_post(post, C, X, y)
    hw = Ly.hc[sub]
    w = GL.hc_wit(M, hw, X, cb)
    qp, Eh = w["n2"]["qp"], w["n2"]["Eh"]
    mk = {"mla": (GL.MLA, GL.mla_wit), "kda": (GL.KDA, GL.kda_wit) if hasattr(GL, "KDA") else None,
          "mlp": (GL.MLP, GL.mlp_wit), "moe": (GL.MoE, GL.moe_wit)}[kind]
    cls, witf = mk
    wm = witf(M, Ly, qp, Eh) if kind == "mla" else witf(M, Ly, qp, Eh, cb)
    w2 = GL.mix_wit(2 * w["posth"], w["C"][-1], X, wm["y"])
    Xh, Xl = gd.limbs(X.reshape(T, -1))
    store = MemStore()

    def proto(mode, tr):
        ctx = TCtx(mode, tr, store, tcols=tcols if mode == "prove" else None, layout=tg.layout)
        gp = GP(ctx, M, tg, T, cb)
        src = GL.Src(ctx, "in.Xh", "in.Xl", data=lambda: (Xh, Xl), Kd=gp.Kd)
        hc = GL.HC(gp, "0.a.", hw, src, lambda: w)
        sb = cls(gp, "0.a.", Ly, hc, lambda: wm)
        mix = GL.Mix(gp, "0.a.", hc, src, *sb.y_names(), lambda: w2, sb.gety)
        ctx.group("in", [("in.Xh", cfg.hc * gp.Kd, cb + gp.t), ("in.Xl", cfg.hc * gp.Kd, cb + gp.t)])
        ctx.group("W", hc.weight_items() + sb.weight_items())
        experts = cls.EXPERTS if kind == "moe" else ()
        for nm in experts:
            ctx.group("We." + nm, sb.expert_items(nm))
        hc.declare()
        sb.declare()
        mix.declare()
        P_ = ctx.P
        wt = lambda: {**hc.weight_tensors(), **sb.weight_tensors()}
        inp = lambda: {"in.Xh": rm(Xh, cb), "in.Xl": rm(Xl, cb)}
        ctx.commit("in", inp() if P_ else None)
        ctx.commit("W", wt() if P_ else None)
        for nm in experts:
            ctx.commit("We." + nm, sb.expert_tensor(nm) if P_ else None)
        ctx.commit("0.a.hc", hc.tensors() if P_ else None)
        ctx.commit(sb.gname, sb.tensors() if P_ else None)
        ctx.commit("0.a.mix", mix.tensors() if P_ else None)
        ctx.Z, ctx.beta = ctx.chal(), ctx.chal(gkr.NBETA)
        mix.steps()
        mix.open()
        sb.steps()
        sb.open()
        hc.steps()
        hc.open()
        ctx.open("W", wt() if P_ else None)
        for nm in experts:
            ctx.open("We." + nm, sb.expert_tensor(nm) if P_ else None)
        ctx.open("in", inp() if P_ else None)
        if not P_:
            ctx.check_sets()
        unused = {k: len(v) for k, v in ctx.virt.items() if v}
        if unused:
            raise ValueError(f"unconsumed virtual claims {unused}")
        left = [k for k, v in ctx.claims.items() if v] + [k for k, v in ctx.wclaims.items() if v]
        if left:
            raise ValueError(f"claims on unopened tensors {left}")
        return ctx
    t0 = time.time()
    trp = Transcript(b"glm-sub", 4)
    cp = proto("prove", trp)
    tp = time.time() - t0
    trv = Transcript(b"glm-sub", 4, msgs=trp.msgs)
    proto("verify", trv)
    print(f"{kind}: prove {tp:.1f}s verify {time.time() - t0 - tp:.1f}s, domains tuple-checked {cp.checked}, "
          f"claims checked {store.nclaims}, {trp.sent_bytes / 2**10:.0f} KiB")


if __name__ == "__main__":
    # KDA needs T a multiple of its 128-token chunk and heads x chunks >= 4 (the tiny config has 2 heads)
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else (256 if sys.argv[1] == "kda" else 64))
