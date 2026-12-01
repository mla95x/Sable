"""Work of the GLM-5.3-Flash proof as implemented (zk/glm.py, zk/glmproof.py) at real shapes, without data.

usage: python scripts_glm_dry.py [T] [cb]
Builds every domain of one layer of each kind (KDA + dense MLP, KDA + MoE, MLA + MoE), the head and the
embedding in a dry context (no witness, no sumchecks), and reports committed elements, lookups and
constraint terms per token, scaled to the 45 layers, with the cost model's unit costs (costmodel.py)."""
import sys
import math
import os
import types
import numpy as np
import torch
from zk import glm_ref as R
from zk import glm_model as G
from zk import gtables as gt
from zk import tables as tb
from zk.proto import Ctx
from zk.transcript import Transcript
from zk.glmproof import GLMProof
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "costmodel"))
import costmodel as CM  # noqa: E402


class DryPCS:
    def __init__(self):
        self.cmax = 23

    def declare(self, name, items):
        pass

    def commit(self, *a, **k):
        pass

    def open(self, *a, **k):
        pass

    def finish(self, *a, **k):
        pass


class DryCtx(Ctx):
    def __init__(self):
        super().__init__("verify", Transcript(b"dry", 4), 4)
        self.pcs = DryPCS()
        self.doms = []
        self.items = {}

    P = property(lambda self: False)
    proving = property(lambda self: False)
    active = property(lambda self: False)

    def group(self, gname, items):
        super().group(gname, items)
        self.items[gname] = [(it[0], it[1], it[2]) for it in items]

    def run_domain(self, dom, routes):
        N = dom.K << dom.n
        st = sum(1 for (t_, v, num), dy in zip(dom.lookups, dom.dyn) if not dy and num is None)
        self.doms.append((dom.name, dom.n, dom.K, N, st, len(dom.lookups) - st, len(dom.constraints), len(dom.cols)))


def meta(*shape, dtype=torch.int8):
    return torch.empty(*shape, dtype=dtype, device="meta")


def shape_model(cfg, T):
    """A GModel with the real shapes: big weights on the meta device, plausible exponents."""
    M = G.GModel(cfg)
    M.f_h, M.E_attn, M.attn_scale = 15, -8, 2.0 ** -2.5 / 16
    M.emb = meta(cfg.V, cfg.d, dtype=torch.int32)
    M.Wlm, M.eWlm = meta(cfg.d, cfg.V), -12
    M.Kz = -8 - M.eWlm
    dev = "cuda"
    iv = lambda n, v: torch.full((n,), v, dtype=torch.int64, device=dev)
    d, n = cfg.d, cfg.hc
    for l in range(cfg.L):
        Ly = G.GLayer()
        Ly.l, Ly.mla, Ly.moe = l, cfg.is_mla(l), cfg.is_moe(l)
        Ly.hc = [dict(W=meta(n * d, (2 + n) * n), eW=iv(24, -13), kc=iv(24, 6), bias=iv(24, 0)) for _ in range(2)]
        if Ly.mla:
            nh, kvr, qr = cfg.nh, cfg.kv_lora, cfg.q_lora
            N = qr + kvr + cfg.ihd + cfg.ih + cfg.ihd
            Ly.Win, Ly.eWin = meta(d, N), iv(N, -12)
            Ly.Wqk, Ly.eWqk = meta(qr, nh * kvr), iv(nh * kvr, -10)
            Ly.Wiq, Ly.eWiq = meta(qr, cfg.ih * cfg.ihd), iv(cfg.ih * cfg.ihd, -10)
            Ly.Wo, Ly.eWo = meta(nh * kvr, d), -12
            Ly.ikw, Ly.ikb = iv(cfg.ihd, 4000), iv(cfg.ihd, 0)
            Ly.ape = torch.zeros(4, cfg.ihd, device=dev)
            for k_, v in (("eiq", -6), ("eiw", -6), ("eik", -6)):
                M.cal.e[(l, k_)] = v
            M.cal.e[(l, "eq")] = iv(nh, -8)
        else:
            w = cfg.kh * cfg.kd
            N = 3 * w + cfg.kd + cfg.kh + cfg.kd
            Ly.Win, Ly.eWin = meta(d, N), iv(N, -12)
            Ly.conv = [(torch.ones(4, w, dtype=torch.int64, device=dev), iv(w, -4)) for _ in range(3)]
            Ly.Wfb, Ly.eWfb = meta(cfg.kd, w), iv(w, -10)
            Ly.Wgb, Ly.eWgb = meta(cfg.kd, w), iv(w, -10)
            Ly.dt = torch.zeros(w, device=dev)
            Ly.Wo, Ly.eWo = meta(w, d), -12
            for nm in "qkv":
                M.cal.e[(l, nm, "eK")] = -12
                M.cal.e[(l, nm, "eY")] = -14
        if Ly.moe:
            E = cfg.E
            Ly.Wr, Ly.eWr, Ly.rbias = meta(d, E), iv(E, -10), iv(E, 0)
            Ly.Wge, Ly.Wue, Ly.Wde = meta(E + 1, d, cfg.de), meta(E + 1, d, cfg.de), meta(E + 1, cfg.de, d)
            Ly.eWge, Ly.eWue, Ly.eWde, Ly.eWdc = iv(E + 1, -10), iv(E + 1, -10), iv(E + 1, -10), 0
        else:
            Ly.Wg, Ly.eWg = meta(d, cfg.dff), iv(cfg.dff, -10)
            Ly.Wu, Ly.eWu = meta(d, cfg.dff), iv(cfg.dff, -10)
            Ly.Wd, Ly.eWd = meta(cfg.dff, d), -10
        M.layers.append(Ly)
    return M


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
    cb = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    cfg = R.GLM53
    M = shape_model(cfg, T)
    tg = gt.GTab(M)
    tg.use()
    ctx = DryCtx()
    ngen = 512
    pr = GLMProof(ctx, M, tg, torch.zeros(T, dtype=torch.int64), torch.zeros(ngen, dtype=torch.int64), cb=cb)
    pr.declare()
    per = {}
    for l, kind in ((0, "KDA+dense"), (4, "KDA+MoE"), (3, "MLA+MoE")):
        ctx.doms = []
        pr.layer_steps(l)
        lk = sum(N * st for _, _, _, N, st, _, _, _ in ctx.doms)
        dy = sum(N * dl for _, _, _, N, _, dl, _, _ in ctx.doms)
        rel = sum(N * nc for _, _, _, N, _, _, nc, _ in ctx.doms)
        com = sum(K << c for g in pr.groups(l) for _, K, c in ctx.items[g])
        per[kind] = (com, lk + dy, rel)
        print(f"{kind:10s} per token: committed {com / T:10.0f} lookups {(lk + dy) / T:10.0f} "
              f"(dynamic {dy / T:.0f}) relation terms {rel / T:10.0f}  [{len(ctx.doms)} domains]")
    ctx.doms = []
    pr.fin_steps()
    pr.emb_steps()
    fl = sum(N * (st + dl) for _, _, _, N, st, dl, _, _ in ctx.doms)
    fc = sum(K << c for g in ("fin", "emb.g") for _, K, c in ctx.items[g])
    fr = sum(N * nc for _, _, _, N, _, _, nc, _ in ctx.doms)
    n_kda, n_mla, n_dense = 34, 11, 3
    tot = [0.0, 0.0, 0.0]
    for kind, cnt in (("KDA+dense", n_dense), ("KDA+MoE", n_kda - n_dense), ("MLA+MoE", n_mla)):
        for i in range(3):
            tot[i] += per[kind][i] * cnt
    tot = [tot[0] + fc, tot[1] + fl, tot[2] + fr]
    print(f"total per token: committed {tot[0] / T:.0f} lookups {tot[1] / T:.0f} relation terms {tot[2] / T:.0f}")
    # cost model units (Mode P, BASE and OPT unit costs; the implementation uses BASE gadgets)
    m = CM.GLM_ACT
    for prof, lab in ((CM.BASE, "BASE units"), (CM.OPT, "OPT units")):
        u = CM.units_for("P", prof)
        work = tot[0] * u["c_commit"] + tot[1] * u["c_lookup"] + tot[2] * u["c_rel"]
        work += m.N_total * (CM.C_WRED + CM.C_WOPEN) + 2 * m.N_active * T * CM.C_MAC
        n8 = CM.node8("glm53")
        ref, info = CM.proof_work(m, T, ngen, prof=prof)
        print(f"{lab}: implementation {work:.0f} H100-s -> 8xRTX {work / n8:.0f} s ({T * n8 / work:.0f} tok/s); "
              f"cost model row GLM-5.3-Flash* {ref:.0f} H100-s ({T * n8 / ref:.0f} tok/s; "
              f"committed {info['committed'] / T:.0f}/tok, lookups {info['lookups'] / T:.0f}/tok)")


if __name__ == "__main__":
    main()


def breakdown(T=16384, cb=10, top=14):
    cfg = R.GLM53
    M = shape_model(cfg, T)
    tg = gt.GTab(M)
    tg.use()
    ctx = DryCtx()
    pr = GLMProof(ctx, M, tg, torch.zeros(T, dtype=torch.int64), torch.zeros(512, dtype=torch.int64), cb=cb)
    pr.declare()
    for l, kind in ((4, "KDA+MoE"), (3, "MLA+MoE")):
        ctx.doms = []
        pr.layer_steps(l)
        com = sorted(((K << c, nm) for g in pr.groups(l) for nm, K, c in ctx.items[g]), reverse=True)[:top]
        lk = sorted(((N * (st + dl), nm) for nm, _, _, N, st, dl, _, _ in ctx.doms), reverse=True)[:top]
        print(f"== {kind}: committed per token by tensor")
        print("  " + ", ".join(f"{nm.split('.', 2)[-1]} {v / T:.0f}" for v, nm in com))
        print(f"== {kind}: lookups per token by domain")
        print("  " + ", ".join(f"{nm.split('.', 2)[-1]} {v / T:.0f}" for v, nm in lk))
