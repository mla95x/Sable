"""mHC sub-protocol (pre + post-mix) of the GLM proof on a tiny shape: prove, verify, and
check every routed claim against the committed data and every lookup tuple against the
GLM table (testctx)."""
import sys
import time
import types
import numpy as np
import torch
from zk import glm_ref as R
from zk import glm_model as G
from zk import glm as GL
from zk import gtables as gt
from zk import gadgets as gd
from zk import gkr
from zk.transcript import Transcript
from zk.testctx import MemStore, TCtx, host_columns
from zk.llm import rm, f32


def stub_model(cfg, f_h=15):
    M = G.GModel(cfg)
    M.f_h = f_h
    M.E_attn = 0
    M.attn_scale = 1.0 / 16
    return M


_TCOLS = {}


def table(M):
    tg = gt.GTab(M)
    tg.use()
    key = id(M)
    if key not in _TCOLS:
        t0 = time.time()
        _TCOLS[key] = host_columns(tb_columns(tg))
        print(f"table {time.time() - t0:.0f}s", flush=True)
    return tg, _TCOLS[key]


def tb_columns(tg):
    from zk import tables as tb
    return tb.build_columns(tg.values("cpu"), "cpu")


class GP:
    def __init__(self, ctx, M, gtab, T, d, cb):
        self.ctx, self.M, self.gtab = ctx, M, gtab
        self.T, self.t, self.d, self.cb, self.n = T, (T - 1).bit_length(), d, cb, M.cfg.hc
        self.Kd = d >> cb


def dense_layer(cfg, get, Qr, l=0):
    """A dense-MLP GLayer (weights only; gains fused as in glm_model.build_layer)."""
    import math
    Ly = G.GLayer()
    Ly.l, Ly.mla, Ly.moe = l, False, False
    g2 = get(f"layers.{l}.post_attention_layernorm.weight").float().cuda()
    sq = math.sqrt(cfg.d) / 127.0
    m = f"layers.{l}.mlp."
    Ly.Wg, Ly.eWg = G.qcols(G._lin(get, m + "gate_proj.weight", Qr, g2, "cuda", sq))
    Ly.Wu, Ly.eWu = G.qcols(G._lin(get, m + "up_proj.weight", Qr, g2, "cuda", sq))
    Ly.Wd, e_ = G.qcols(get(m + "down_proj.weight").float().cuda().T @ Qr, per_tensor=True)
    Ly.eWd = int(e_[0])
    return Ly


def moe_layer(cfg, get, Qr, l=1):
    import math
    Ly = G.GLayer()
    Ly.l, Ly.mla, Ly.moe = l, False, True
    g2 = get(f"layers.{l}.post_attention_layernorm.weight").float().cuda()
    G._build_moe(None, Ly, get, f"layers.{l}.mlp.", Qr, g2, "cuda", math.sqrt(cfg.d) / 127.0) if False else None
    M = types.SimpleNamespace(cfg=cfg)
    G._build_moe(M, Ly, get, f"layers.{l}.mlp.", Qr, g2, "cuda", math.sqrt(cfg.d) / 127.0)
    return Ly


def run(T=64, d=256, cb=7, seed=0, bad=None, kind="mix"):
    cfg = R.tiny_cfg(d=d)
    M = stub_model(cfg)
    tg, tcols = table(M)
    g = torch.Generator().manual_seed(seed)
    get = R.random_get(cfg, seed=seed)
    Qr = G.rot(d, 1234, "cuda")
    hw = G._hc_weights(cfg, get, "layers.0.", "attn", Qr, "cuda")
    X = (torch.randn(T, cfg.hc, d, generator=g) * 3e4).round().to(torch.int64).cuda()
    X[:, 1] += X[:, 0] // 2
    y = (torch.randn(T, d, generator=g) * 2e3).round().to(torch.int64).cuda()
    w = GL.hc_wit(M, hw, X, cb)
    if kind == "mlp":
        Ly = dense_layer(cfg, get, Qr)
        wm = GL.mlp_wit(M, Ly, w["n2"]["qp"], w["n2"]["Eh"], cb)
        y = wm["y"]
    if kind == "moe":
        Ly = moe_layer(cfg, get, Qr)
        wm = GL.moe_wit(M, Ly, w["n2"]["qp"], w["n2"]["Eh"], cb)
        y = wm["y"]
        print("experts per slot", wm["ids"][:4].tolist(), "w", wm["ww"][:2].tolist())
    w2 = GL.mix_wit(2 * w["posth"], w["C"][-1], X, y)
    if bad == "x":
        w["x"] = w["x"].clone()
        w["x"][3, 5] += 1
    if bad == "C":
        w["C"][7] = w["C"][7].clone()
        w["C"][7][2, 1, 1] += 1
    Xh, Xl = gd.limbs(X.reshape(T, -1))
    yh, yl = gd.limbs(y)
    store = MemStore()

    def proto(mode, tr):
        ctx = TCtx(mode, tr, store, tcols=tcols if mode == "prove" else None, layout=tg.layout)
        gp = GP(ctx, M, tg, T, d, cb)
        src = GL.Src(ctx, "in.Xh", "in.Xl", data=lambda: (Xh, Xl), Kd=gp.Kd)
        hc = GL.HC(gp, "0.a.", hw, src, lambda: w)
        sub = None
        if kind in ("mlp", "moe"):
            sub = (GL.MLP if kind == "mlp" else GL.MoE)(gp, "0.a.", Ly, hc, lambda: wm)
            ynames, gety = sub.y_names(), sub.gety
        else:
            ynames, gety = ("y.h", "y.l"), lambda: (yh, yl)
        mix = GL.Mix(gp, "0.a.", hc, src, ynames[0], ynames[1], lambda: w2, gety)
        ctx.group("in", [("in.Xh", cfg.hc * gp.Kd, cb + gp.t), ("in.Xl", cfg.hc * gp.Kd, cb + gp.t)])
        if sub is None:
            ctx.group("y", [("y.h", gp.Kd, cb + gp.t), ("y.l", gp.Kd, cb + gp.t)])
        ctx.group("W", hc.weight_items() + (sub.weight_items() if sub else []))
        hc.declare()
        if sub is not None:
            sub.declare()
        mix.declare()
        P_ = ctx.P
        wt = lambda: {**hc.weight_tensors(), **(sub.weight_tensors() if sub else {})}
        ctx.commit("in", {"in.Xh": rm(Xh, cb), "in.Xl": rm(Xl, cb)} if P_ else None)
        if sub is None:
            ctx.commit("y", {"y.h": rm(yh, cb), "y.l": rm(yl, cb)} if P_ else None)
        ctx.commit("W", wt() if P_ else None)
        ctx.commit("0.a.hc", hc.tensors() if P_ else None)
        if sub is not None:
            ctx.commit(sub.gname, sub.tensors() if P_ else None)
        ctx.commit("0.a.mix", mix.tensors() if P_ else None)
        ctx.mode = "prove" if P_ else "verify"
        ctx.Z, ctx.beta = ctx.chal(), ctx.chal(gkr.NBETA)
        mix.steps()
        mix.open()
        if sub is not None:
            sub.steps()
            sub.open()
        hc.steps()
        hc.open()
        opens = [("W", wt), ("in", lambda: {"in.Xh": rm(Xh, cb), "in.Xl": rm(Xl, cb)})]
        if sub is None:
            opens.append(("y", lambda: {"y.h": rm(yh, cb), "y.l": rm(yl, cb)}))
        for gname, tens in opens:
            ctx.open(gname, tens() if P_ else None)
        if not P_:
            ctx.check_sets()
        return ctx
    t0 = time.time()
    trp = Transcript(b"glm-hc", 4)
    cp = proto("prove", trp)
    tp = time.time() - t0
    trv = Transcript(b"glm-hc", 4, msgs=trp.msgs)
    cv = proto("verify", trv)
    print(f"prove {tp:.1f}s verify {time.time() - t0 - tp:.1f}s, domains tuple-checked {cp.checked}, "
          f"claims checked {store.nclaims}, {trp.sent_bytes / 2**10:.0f} KiB")
    return True


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "mix"
    run(kind=kind)
    if kind != "mix":
        raise SystemExit
    for bad in ("x", "C"):
        try:
            run(bad=bad)
        except Exception as e:      # noqa: BLE001
            print(f"bad {bad} rejected: {type(e).__name__}: {str(e)[:120]}")
        else:
            raise SystemExit(f"bad {bad} accepted")
