"""MoE sub-protocol of the GLM-5.3-Flash proof (glm_model.moe).

Per token t: router logits z (16-bit SatShift), (s16, s12) = RSIG(z), choice a = s16 + bias;
Top-k over the E experts (ties to the smaller index) with per-element sel, d flags and a
boundary index; the k routed slots carry their expert index (Boolean bits), s12, and the
expert's weight exponents, tied to the selected set by a dynamic multiset lookup
  {(t, e_tk, g_tk, eg, eu, ed)}_k  =  {(t, j, s12_tj, eWg_j, eWu_j, eWd_j) : sel_tj = 1};
router weights w = Div(10 g, sum_k g + 1, 2^9); slot k + 1 is the shared expert.
Experts: per (t, slot) the clamped SwiGLU (SatShift -> SILUG, SatShift -> Requant8), m =
a qu -> Requant8, omega = ShiftRound(w, Et - es) with Et the slot maximum of es = em + eu + ed
(a one-hot flag), r = qm omega -> Requant8 over the token's (k + 1) de values; one down
accumulator per token, y = ShiftRound(acc, kd) as 12-bit limbs.

Expert products are gathers (spec, Gathers): phase 1 binds the input dimension against the
prover's gathered rows W[e_tk](., r_n); phase 2 reduces those to the one-hot of the address
bits and one claim on the stacked expert tensor at (rho_e, rho_c, r_n)."""
import math
import numpy as np
import torch
from .poly import Poly
from .sumcheck import Tab, FULL, ROW, COL
from .proto import nbits, const_pt, cat
from . import tables as tb
from . import gtables as gt
from . import glm_model as G
from . import gadgets as gd
from .llm import (DB, R_blk, R_virt, R_pub, f32, rm, matmul, combine_blocks, check_eq, mle_host, sr_pack,
                  SR_F, RQ_F, eq_host)
from .glm import gather_rowsum, wl, half_pt

DYN_MOE = 128 + 1000            # (gtables.GLM_DYN0; fixed at import)  # dynamic multiset tags: DYN_MOE + layer


def pow2bits(n):
    return max(0, (n - 1).bit_length())


def low_pow2(n, cap):
    """largest 2^c dividing n, c <= cap."""
    c = 0
    while c < cap and n % (1 << (c + 1)) == 0:
        c += 1
    return c


# =================================================================== witness
def moe_wit(M, Ly, qp, Eh, cb):
    cfg = M.cfg
    T = qp.shape[0]
    dev = qp.device
    E, k, de = cfg.E, cfg.topk_e, cfg.de
    cbe = min(cb, pow2bits(de))
    w = {}
    acc_r = G.imm(qp, Ly.Wr)
    kr = (-G.R_E - Ly.eWr).unsqueeze(0) + Eh.unsqueeze(1)
    sz = gd.satshift_pack(acc_r, kr, torch.zeros_like(acc_r), 1 << 15)
    z = sz["q"]
    rs = G.tab_rsig(dev)[z + (1 << 15)]
    s16, s12 = rs[..., 0], rs[..., 1]
    a = s16 + Ly.rbias.unsqueeze(0)
    key = a * (E + 1) + (E - torch.arange(E, device=dev)).unsqueeze(0)
    idx = torch.topk(key, k, dim=-1).indices                                 # (T, k), key descending
    sel = torch.zeros((T, E), dtype=torch.int64, device=dev)
    sel.scatter_(1, idx, 1)
    jt = idx[:, -1]                                                          # boundary
    theta = a.gather(1, jt.unsqueeze(1)).squeeze(1)
    dfl = (a == theta.unsqueeze(1)).to(torch.int64)
    g = s12.gather(1, idx)
    S = g.sum(dim=1)
    wt = gd.div_pack(g * int(round(cfg.rscale * 4)), (S + 1).unsqueeze(1), 1 << (G.W_FRAC - 2))
    ids = torch.cat([idx, torch.full((T, 1), E, device=dev, dtype=torch.int64)], dim=1)
    ww = torch.cat([wt, torch.full((T, 1), 1 << G.W_FRAC, device=dev, dtype=torch.int64)], dim=1)
    K1 = k + 1
    eg, eu, ed = Ly.eWge[ids], Ly.eWue[ids], Ly.eWde[ids]                   # (T, K1)
    accg = torch.empty((T, K1, de), dtype=torch.int64, device=dev)
    accu = torch.empty_like(accg)
    for e in torch.unique(ids).tolist():
        rows, slot = torch.where(ids == e)
        accg[rows, slot] = G.imm(qp[rows], Ly.Wge[e])
        accu[rows, slot] = G.imm(qp[rows], Ly.Wue[e])
    kg = (G.EG - eg) + Eh.unsqueeze(1)
    ku = (G.EUP - eu) + Eh.unsqueeze(1)
    sg = gd.satshift_pack(accg, kg.unsqueeze(-1), torch.zeros_like(accg), 1 << 14)
    av = G.tab_silu_gate(dev)[sg["q"] + (1 << 14)]
    su = gd.satshift_pack(accu, ku.unsqueeze(-1), torch.zeros_like(accu), 10 << -G.EUP)
    ru = gd.rq_pack(su["q"], cbe)
    m = av * ru["q"]
    rmq = gd.rq_pack(m, cbe)
    es = rmq["e"] + ru["e"] + ed
    Et = es.max(dim=1).values
    fl = torch.zeros_like(es)
    fl.scatter_(1, es.argmax(dim=1, keepdim=True), 1)
    ksh = (Et.unsqueeze(1) - es)
    om = G.gsr(ww, ksh.clamp(max=24))
    assert bool((ksh <= 24).all()), "omega shift above 24"
    r = rmq["q"] * om.unsqueeze(-1)
    r2 = gd.rq_pack(r.reshape(T, K1 * de), cbe)
    q2 = r2["q"].reshape(T, K1, de)
    accd = torch.zeros((T, cfg.d), dtype=torch.int64, device=dev)
    for e in torch.unique(ids).tolist():
        rows, slot = torch.where(ids == e)
        accd.index_add_(0, rows, G.imm(q2[rows, slot], Ly.Wde[e]))
    kd = -(Ly.eWdc + r2["e"] + Et + G.EUP + G.EA - G.W_FRAC + M.f_h)
    y = G.gsr(accd, kd.unsqueeze(1))
    assert torch.equal(y, G.moe(M, Ly, qp, Eh)), "moe witness differs from F"
    yh, yl = gd.limbs(y)
    w.update(acc_r=acc_r, kr=kr, z=z, zo=sz["o"], zwh=sz["wh"], s16=s16, s12=s12, a=a, idx=idx, sel=sel, jt=jt,
             theta=theta, dfl=dfl, g=g, S=S, wt=wt, ids=ids, ww=ww, eg=eg, eu=eu, ed=ed, accg=accg, accu=accu,
             c=sg["q"], co=sg["o"], cwh=sg["wh"], av=av, u=su["q"], uo=su["o"], uwh=su["wh"], ru=ru, m=m, rm=rmq,
             es=es, Et=Et, fl=fl, ksh=ksh, om=om, r=r, r2=r2, q2=q2, accd=accd, kd=kd, y=y, yh=yh, yl=yl,
             pg=tb.p2t(G.EG - eg).to(torch.int64), pu=tb.p2t(G.EUP - eu).to(torch.int64))
    return w


def slots_rm(X, cbe):
    """(T, K1, de) -> row-major blocks (slot, fblock): [K1][de >> cbe][T][2^cbe]."""
    T, K1, de = X.shape
    return f32(X.reshape(T, K1, de >> cbe, 1 << cbe).permute(1, 2, 0, 3))


def per_slot(X):
    """(T, K1) -> [K1][T]."""
    return f32(X.T.contiguous())


# =================================================================== protocol
class MoE:
    def __init__(self, gp, p, Ly, hc, getw):
        self.gp, self.p, self.Ly, self.hc, self.getw = gp, p, Ly, hc, getw
        cfg = gp.M.cfg
        self.E, self.k, self.de = cfg.E, cfg.topk_e, cfg.de
        self.K1 = self.k + 1
        self.lk = pow2bits(self.k)
        assert 1 << self.lk == self.k
        self.cbe = min(gp.cb, pow2bits(self.de))
        self.Kde = self.de >> self.cbe
        self.cbr = low_pow2(self.E, 5)
        self.KE = self.E >> self.cbr
        self.nbE = pow2bits(self.E + 1)
        self.ld = pow2bits(cfg.d)
        self.lde = pow2bits(self.de)
        self.tag = DYN_MOE + Ly.l

    # ------------------------------------------------------------ declarations
    def declare(self):
        gp, p = self.gp, self.p
        cb, t, Kd = gp.cb, gp.t, gp.Kd
        cbe, Kde, K1, cbr, KE, lk, nbE = self.cbe, self.Kde, self.K1, self.cbr, self.KE, self.lk, self.nbE
        Kx = K1 * Kde
        rows = lambda pre, fields, kb=1: [(pre + f, kb, t, False) for f in fields]
        nbx = cbe + nbits(Kde)
        nb2 = cbe + nbits(Kx)
        items = [(p + f, KE, cbr + t) for f in ("z", "zo", "zwh", "s16", "s12", "sel", "dfl")]
        items += [(p + "jtb", nbits(self.E), t)]
        items += [(p + "eb", nbE, lk + t)] + [(p + f, 1, lk + t) for f in ("g", "w", "seg", "seu", "sed")]
        items += [(p + f, Kx, cbe + t, False) for f in ("c", "co", "cwh", "av", "u", "uo", "uwh", "qu", "qm", "q2")]
        items += rows(p + "ru.", RQ_F, K1) + [(p + "ru.jb", nbx * K1, t, False)]
        items += rows(p + "rm.", RQ_F, K1) + [(p + "rm.jb", nbx * K1, t, False)]
        items += rows(p + "r2.", RQ_F) + [(p + "r2.jb", nb2, t, False)]
        items += [(p + f, K1, t, False) for f in ("fl", "om", "pg", "pu")] + rows(p + "ok.", SR_F, K1)
        items += [(p + "Et", 1, t)] + rows(p + "sd.", SR_F) + [(p + "yh", Kd, cb + t), (p + "yl", Kd, cb + t)]
        gp.ctx.group(p + "moe", items)

    def tensors(self):
        p, w = self.p, self.getw()
        cbr, cbe, lk, gp = self.cbr, self.cbe, self.lk, self.gp
        out = {}
        for f in ("z", "zo", "zwh", "s16", "s12", "sel", "dfl"):
            out[p + f] = rm(w[f], cbr)
        jb = [(w["jt"] >> i) & 1 for i in range(nbits(self.E))]
        out[p + "jtb"] = torch.cat([f32(b) for b in jb])
        out[p + "eb"] = torch.cat([rm((w["idx"] >> i) & 1, lk) for i in range(self.nbE)])
        out[p + "g"], out[p + "w"] = rm(w["g"], lk), rm(w["wt"], lk)
        out[p + "seg"], out[p + "seu"], out[p + "sed"] = (rm(w[f][:, :self.k], lk) for f in ("eg", "eu", "ed"))
        for f, X in (("c", w["c"]), ("co", w["co"]), ("cwh", w["cwh"]), ("av", w["av"]), ("u", w["u"]),
                     ("uo", w["uo"]), ("uwh", w["uwh"]), ("qu", w["ru"]["q"]), ("qm", w["rm"]["q"]), ("q2", w["q2"])):
            out[p + f] = slots_rm(X, cbe)
        for pre, r in (("ru.", w["ru"]), ("rm.", w["rm"])):
            for f in RQ_F:
                out[p + pre + f] = per_slot(r[f])
            out[p + pre + "jb"] = torch.cat([per_slot(b) for b in r["jb"]])
        for f in RQ_F:
            out[p + "r2." + f] = f32(w["r2"][f])
        out[p + "r2.jb"] = torch.cat([f32(b) for b in w["r2"]["jb"]])
        for f in ("fl", "om", "pg", "pu"):
            out[p + f] = per_slot(w[f])
        ok = sr_pack(w["ksh"])
        for f in SR_F:
            out[p + "ok." + f] = f32(ok[f].reshape(w["ksh"].shape).T.contiguous())
        out[p + "Et"] = f32(w["Et"])
        sd = sr_pack(w["kd"])
        for f in SR_F:
            out[p + "sd." + f] = f32(sd[f])
        out[p + "yh"], out[p + "yl"] = rm(w["yh"], gp.cb), rm(w["yl"], gp.cb)
        return out

    def weight_items(self):
        p, gp = self.p, self.gp
        cb, cbe, Kd, Kde, cbr, KE = gp.cb, self.cbe, gp.Kd, self.Kde, self.cbr, self.KE
        Ex = self.E + 1
        return [(p + "Wr", Kd * KE, cb + cbr, (Kd, KE)), (p + "Wge", Ex * Kd * Kde, cb + cbe, False),
                (p + "Wue", Ex * Kd * Kde, cb + cbe, False), (p + "Wde", Ex * Kde * Kd, cbe + cb, False)]

    def weight_tensors(self):
        p, Ly, cb, cbe = self.p, self.Ly, self.gp.cb, self.cbe
        st = lambda Wst, ci, co: torch.cat([wl(Wst[e], ci, co) for e in range(Wst.shape[0])])
        return {p + "Wr": wl(Ly.Wr, cb, self.cbr), p + "Wge": st(Ly.Wge, cb, cbe), p + "Wue": st(Ly.Wue, cb, cbe),
                p + "Wde": st(Ly.Wde, cbe, cb)}

    def y_names(self):
        return self.p + "yh", self.p + "yl"

    def gety(self):
        w = self.getw()
        return w["yh"], w["yl"]

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.p + "moe", self.tensors() if ctx.P else None)

    # ------------------------------------------------------------ routes
    def r_slot(self, name, k, const=None):
        """A per-(t, slot) value as a ROW column (claims at the row point): routed slots claim
        the (T x k) tensor name at (bits(k), rows); the shared slot k = K - 1 is public."""
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals, k=k):
            pass
        return f

    # ------------------------------------------------------------ steps
    def steps(self):
        self.step_out()
        self.step_rows2()
        self.step_omega()
        self.step_experts()
        self.step_rows_slots()
        if self.gp.ctx.active:
            self.gathers_slots()
            self.down_product()
            self.gate_up_product()
        self.step_slots()
        self.step_router()

    def step_out(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, t, Kd = gp.cb, gp.t, gp.Kd
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "moe.out", cb + t, Kd)
        acc = db.col("accd", lambda: rm(W()["accd"], cb), R_virt(ctx, (p, "accd")))
        yh = db.col(p + "yh", lambda: rm(W()["yh"], cb), R_blk(ctx, p + "yh"))
        yl = db.col(p + "yl", lambda: rm(W()["yl"], cb), R_blk(ctx, p + "yl"))
        sr = {f: db.col(p + "sd." + f, (lambda f=f: f32(sr_pack(W()["kd"])[f])), R_blk(ctx, p + "sd." + f),
                        kind=ROW, c=cb, shared=True) for f in ("s", "R", "tR", "tB", "oB")}
        gd.sr_elem(db, acc, (1 << 12) * yh + yl, sr)
        gd.limb_elem(db, yh, yl)
        db.run()

    def step_rows2(self):
        """Requant8 rows of the token row r (K1 de) and the output shift."""
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t = gp.t
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "moe.rows2", t)
        r2 = gd.rq_rows(ctx, db, p + "r2.", lambda: W()["r2"], self.K1 * self.Kde, self.cbe, (p, "asel2"))
        Et = db.col(p + "Et", lambda: f32(W()["Et"]), R_blk(ctx, p + "Et"))
        Kc = -(Ly.eWdc + G.EUP + G.EA - G.W_FRAC + gp.M.f_h)
        gd.sr_tuple_rows(ctx, db, p + "sd.", lambda: W()["kd"], Kc - r2["e"] - Et)
        db.run()

    def _slotval(self, db, name, getter, routed_name, const):
        """Per-(t, slot) ROW columns of a (t)-domain with one column per slot."""
        cols = []
        ctx = self.gp.ctx
        for s in range(self.K1):
            if s < self.k and routed_name is not None:
                cols.append(db.col(f"{name}{s}", lambda s=s: f32(getter()[:, s]),
                                   self._r_routed(routed_name, s)))
            elif s == self.k and const is not None:
                cols.append(Poly.const(int(const)))
            else:
                cols.append(db.col(f"{name}{s}", lambda s=s: f32(getter()[:, s]), self._r_perslot(name, s)))
        return cols

    def _r_routed(self, name, s):
        """Claims on a (T x k) slot tensor (lk + t) at (bits(s), rows)."""
        ctx, p, lk = self.gp.ctx, self.p, self.lk

        def f(pt, vals):
            ctx.claim(p + name, cat(const_pt(ctx.D, [(s >> i) & 1 for i in range(lk)]), pt), {0: vals[:, 0]})
        return f

    def _r_perslot(self, name, s):
        """Claims on a per-slot tensor ([K1][T], K1 blocks of t) at block s."""
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals):
            ctx.claim(p + name, pt, {s: vals[:, 0]})
        return f

    def step_omega(self):
        """omega_s = ShiftRound(w_s, Et - es_s), es = em + eu + ed, Et = es at a flagged slot and
        Et - es >= 0 for every slot; per (t, slot) also 2^(EG - eg), 2^(EUP - eu)."""
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, k, K1 = gp.t, self.k, self.K1
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "moe.om", t)
        d = db.dom
        Et = db.col(p + "Et", lambda: f32(W()["Et"]), R_blk(ctx, p + "Et"))
        ww = self._slotval(db, "w", lambda: W()["ww"], "w", 1 << G.W_FRAC)
        em = [db.col(f"em{s}", lambda s=s: f32(W()["rm"]["e"][:, s]), self._r_rq("rm.e", s)) for s in range(K1)]
        eu = [db.col(f"eu{s}", lambda s=s: f32(W()["ru"]["e"][:, s]), self._r_rq("ru.e", s)) for s in range(K1)]
        ed = self._slotval(db, "sed", lambda: W()["ed"], "sed", int(Ly.eWde[self.E]))
        eg = self._slotval(db, "seg", lambda: W()["eg"], "seg", int(Ly.eWge[self.E]))
        eus = self._slotval(db, "seu", lambda: W()["eu"], "seu", int(Ly.eWue[self.E]))
        fsum = Poly.const(0)
        for s in range(K1):
            fl = db.col(f"fl{s}", lambda s=s: f32(W()["fl"][:, s]), self._r_perslot("fl", s))
            om = db.col(f"om{s}", lambda s=s: f32(W()["om"][:, s]), self._r_perslot("om", s))
            pg = db.col(f"pg{s}", lambda s=s: f32(W()["pg"][:, s]), self._r_perslot("pg", s))
            pu = db.col(f"pu{s}", lambda s=s: f32(W()["pu"][:, s]), self._r_perslot("pu", s))
            sr = {f: db.col(f"ok.{f}{s}", (lambda f=f, s=s: f32(sr_pack(W()["ksh"][:, s])[f])),
                            self._r_perslot("ok." + f, s)) for f in SR_F}
            es = em[s] + eu[s] + ed[s]
            d.zero(fl * (1 - fl))
            d.zero(fl * (Et - es))
            d.lookup(24, Et - es)
            d.lookup(tb.SR, *[sr[f] for f in SR_F])
            d.zero(sr["k"] - (Et - es - tb.SR_KMIN))
            gd.sr_elem(db, ww[s], om, sr)
            d.lookup(tb.POW, G.EG - eg[s] + tb.POW_OFF, pg)
            d.lookup(tb.POW, G.EUP - eus[s] + tb.POW_OFF, pu)
            fsum = fsum + fl
        d.zero(fsum - 1)
        db.run()

    def _r_rq(self, f, s):
        return self._r_perslot(f, s)

    def step_experts(self):
        """Elementwise over (cbe + t) x (K1 Kde): blocks (slot, fblock)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, cbe, Kde, K1 = gp.t, self.cbe, self.Kde, self.K1
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        db = DB(ctx, p + "moe.e", cbe + t, K1 * Kde)
        accg = db.col("accg", lambda: slots_rm(W()["accg"], cbe), R_virt(ctx, (p, "accg")))
        accu = db.col("accu", lambda: slots_rm(W()["accu"], cbe), R_virt(ctx, (p, "accu")))
        F = {}
        for f, key in (("c", "c"), ("co", "co"), ("cwh", "cwh"), ("av", "av"), ("u", "u"), ("uo", "uo"),
                       ("uwh", "uwh"), ("qu", None), ("qm", None), ("q2", "q2")):
            src = (lambda key=key, f=f: slots_rm(W()[key] if key else (W()["ru"]["q"] if f == "qu" else W()["rm"]["q"]),
                                                 cbe))
            F[f] = db.col(p + f, src, R_blk(ctx, p + f))

        def rowslot(name, getter, route):
            # per (t, slot) value repeated over the slot's fblocks: ROW, not shared
            return db.col(name, lambda: f32(getter().T.contiguous().repeat_interleave(Kde, dim=0)), route,
                          kind=ROW, c=cbe)

        def r_ps(tname):
            def f(pt, vals):
                ctx.claim(p + tname, pt, {s: vals[:, s * Kde] for s in range(K1)})
            return f

        def r_rows_shared(tname):
            return R_blk(ctx, tname)
        Eh = db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"), kind=ROW,
                    c=cbe, shared=True)
        pEh = db.col(self.hc.p + "n2.pEh", lambda: f32(HW()["n2"]["pEh"]), R_blk(ctx, self.hc.p + "n2.pEh"),
                     kind=ROW, c=cbe, shared=True)
        e2 = db.col(p + "r2.e", lambda: f32(W()["r2"]["e"]), R_blk(ctx, p + "r2.e"), kind=ROW, c=cbe, shared=True)
        s2 = db.col(p + "r2.s", lambda: f32(W()["r2"]["s"]), R_blk(ctx, p + "r2.s"), kind=ROW, c=cbe, shared=True)
        egk = rowslot("egk", lambda: G.EG - W()["eg"], self._r_egk("seg", G.EG, int(self.Ly.eWge[self.E])))
        euk = rowslot("euk", lambda: G.EUP - W()["eu"], self._r_egk("seu", G.EUP, int(self.Ly.eWue[self.E])))
        pg = rowslot("pg", lambda: W()["pg"], r_ps("pg"))
        pu = rowslot("pu", lambda: W()["pu"], r_ps("pu"))
        eu = rowslot("ru.e", lambda: W()["ru"]["e"], r_ps("ru.e"))
        su = rowslot("ru.s", lambda: W()["ru"]["s"], r_ps("ru.s"))
        em = rowslot("rm.e", lambda: W()["rm"]["e"], r_ps("rm.e"))
        sm = rowslot("rm.s", lambda: W()["rm"]["s"], r_ps("rm.s"))
        om = rowslot("om", lambda: W()["om"], r_ps("om"))
        d = db.dom
        gd.satshift_elem_ext(db, accg, F["c"], F["co"], F["cwh"], egk + Eh, pg * pEh, 0, 1 << 14)
        d.lookup(gt.SILUG, F["c"] + (1 << 14), F["av"])
        Bu = 10 << -G.EUP
        gd.satshift_elem_ext(db, accu, F["u"], F["uo"], F["uwh"], euk + Eh, pu * pEh, 0, Bu)
        gd.bound_elem(db, F["u"], Bu)
        gd.rq_elem(db, F["u"], F["qu"], eu, su)
        gd.rq_elem(db, F["av"] * F["qu"], F["qm"], em, sm)
        gd.rq_elem(db, F["qm"] * om, F["q2"], e2, s2)
        db.run()

    def _r_egk(self, tname, base, shared_e):
        """EG - eg as a per-(t, slot) column: routed slots claim seg; the shared slot is public."""
        ctx, p, lk, Kde, k = self.gp.ctx, self.p, self.lk, self.Kde, self.k

        def f(pt, vals):
            for s in range(k):
                v = (base - np.asarray(vals[:, s * Kde])) % tb.P if False else None
                # claim on seg: value = base - vals
                vv = np.zeros_like(np.asarray(vals[:, s * Kde]))
                vv[0] = base
                vv = (vv - np.asarray(vals[:, s * Kde])) % tb.P
                ctx.claim(p + tname, cat(const_pt(ctx.D, [(s >> i) & 1 for i in range(lk)]), pt), {0: vv})
            if not ctx.P:
                exp = np.zeros(ctx.D, dtype=np.int64)
                exp[0] = (base - shared_e) % tb.P
                if not np.array_equal(np.asarray(vals[:, k * Kde]) % tb.P, exp):
                    raise ValueError("MoE: shared expert exponent")
        return f

    def step_rows_slots(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "moe.rows", t, self.K1)
        gd.rq_rows(ctx, db, p + "ru.", lambda: W()["ru"], self.Kde, self.cbe, (p, "aselu"), kb=self.K1)
        gd.rq_rows(ctx, db, p + "rm.", lambda: W()["rm"], self.Kde, self.cbe, (p, "aselm"), kb=self.K1)
        db.run()

    def gathers_slots(self):
        """Requant minimality gathers: u and m per slot, r over the token row."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, cbe, Kde, K1 = gp.t, self.cbe, self.Kde, self.K1
        W = self.getw if ctx.P else None
        for key, jb, cols_fn, h in (("aselu", "ru.jb", lambda s: [("u", "u")], lambda c: c[0]),
                                    ("aselm", "rm.jb", lambda s: [("av", "av"), ("qu", None)], lambda c: c[0] * c[1])):
            (pt, vals), = ctx.take((p, key))
            for s in range(K1):
                cols = []
                for nm, kk in cols_fn(s):
                    getter = (lambda kk=kk, s=s: rm(W()[kk][:, s], cbe)) if kk else (lambda s=s: rm(W()["ru"]["q"][:, s], cbe))
                    cols.append((p + nm, getter, self._r_slotblocks(nm, s)))
                rq = "ru" if key == "aselu" else "rm"
                nbx = cbe + nbits(Kde)
                gather_rowsum(ctx, b"moe-g" + key.encode(), t, pt, Kde, cbe, cols, h, None, vals[:, s], None,
                              p + jb, lambda s=s, rq=rq: [b[:, s] for b in W()[rq]["jb"]])
                # oh_check claims jb blocks 0..nbx-1: remap to this slot's blocks
                self._remap_bits(p + jb, nbx, s)
        (pt, vals), = ctx.take((p, "asel2"))
        gather_rowsum(ctx, b"moe-g2", t, pt, K1 * Kde, cbe,
                      [(p + "qm", lambda: slots_rm(W()["rm"]["q"], cbe), R_blk(ctx, p + "qm")),
                       ("omg", lambda: f32(W()["om"].T.contiguous().repeat_interleave(Kde, dim=0)
                                            .unsqueeze(-1).expand(-1, -1, 1 << cbe).reshape(-1)) if False else
                        slots_rm(W()["om"].unsqueeze(-1).expand(-1, -1, self.de), cbe), self._r_omfull())],
                      lambda c: c[0] * c[1], None, vals[:, 0], None, p + "r2.jb", lambda: W()["r2"]["jb"])

    def _r_slotblocks(self, nm, s):
        """Claims on a (slot, fblock) tensor from a gather over slot s's Kde blocks."""
        ctx, p, Kde = self.gp.ctx, self.p, self.Kde

        def f(pt, vals):
            ctx.claim(p + nm, pt, {s * Kde + b: vals[:, b] for b in range(Kde)})
        return f

    def _r_omfull(self):
        """omega broadcast over a slot's de values: a claim at (in-block pt, rows) is omega(rows)."""
        ctx, p, Kde, K1 = self.gp.ctx, self.p, self.Kde, self.K1

        def f(pt, vals):
            cbe = self.cbe
            for s in range(K1):
                v = np.asarray(vals[:, s * Kde])
                for b in range(1, Kde):
                    if not np.array_equal(np.asarray(vals[:, s * Kde + b]) % tb.P, v % tb.P):
                        raise ValueError("MoE: omega broadcast")
                ctx.claim(p + "om", pt[:, cbe:], {s: v})
        return f

    def _remap_bits(self, name, nb, s):
        """oh_check claimed blocks 0..nb-1 of name for slot s: move them to blocks i K1 + s."""
        ctx = self.gp.ctx
        lst = ctx.claims.get(name, [])
        pt, vals = lst[-1]
        if set(vals) == set(range(nb)) and not getattr(self, "_mapped", {}).get((name, id(lst[-1]))):
            lst[-1] = (pt, {i * self.K1 + s: v for i, v in vals.items()})

    # ------------------------------------------------------------ gathered products
    def _phase2(self, label, rho_c, rt, finals_k, Wfold_fns, w_routes, bits_fn):
        """sum_k lam_k G_k(rho_c, rt) with G_k(c, t) = sum_e OH_k(e, t) Wv(e, c): one sumcheck over
        (e, t) x K1 blocks; returns the final point.  Wfold_fns: prover fns -> (D, 2^nbE) ext Wv(e)
        tables (one per weight tensor, combined by gam); w_routes: per tensor fn(rho_e, value)."""
        gp, ctx = self.gp, self.gp.ctx
        F, Gx = ctx.F, ctx.G
        t, nbE, K1, k = gp.t, self.nbE, self.K1, self.k
        lam = ctx.chal(K1)
        claim = F.zero
        for s in range(K1):
            claim = F.add(claim, F.mul(F.c(lam[:, s]), F.c(finals_k[:, s])))
        gam = ctx.chal(len(Wfold_fns))

        def tabs():
            ids = self.getw()["ids"]                                    # (T, K1)
            OH = torch.zeros((K1, gp.T, 1 << nbE), dtype=torch.int32, device="cuda")
            m = torch.arange(gp.T, device="cuda")
            for s in range(K1):
                OH[s, m, ids[:, s]] = 1
            Wv = None
            for i, fn in enumerate(Wfold_fns):
                x = Gx.scale(fn(), np.asarray(gam[:, i], dtype=np.int64))
                Wv = x if Wv is None else Gx.add(Wv, x)
            return [Tab(OH.reshape(-1), FULL), Tab(Wv, COL, nbE, shared=True),
                    Tab(Gx.eq_table(rt), ROW, nbE, shared=True)]
        shapes = [(FULL, 0), (COL, nbE), (ROW, nbE)]
        rho, fin = ctx.sumcheck(label + b"-p2", nbE + t, K1, shapes, np.array(claim), tabs=tabs if ctx.proving else None,
                                terms=[(np.array(F.one), [0, 1, 2])], bw=lam)
        rho_e, rho_t = rho[:, :nbE], rho[:, nbE:]
        check_eq(ctx, label + b"-p2", fin[2], rt, rho_t)
        # the shared slot's one-hot is public
        if not ctx.P:
            e = F.one
            for i in range(nbE):
                e = F.mul(e, F.eq1(F.c(rho_e[:, i]), F.base((self.E >> i) & 1)))
            if F.c(fin[0][:, k]) != e:
                raise ValueError("MoE: shared expert one-hot")
        # weight values at rho_e, combined by gam
        vals = None
        if ctx.P:
            et = Gx.eq_table(rho_e)
            vals = np.stack([np.asarray(Gx.dot(fn(), et), dtype=np.int64) for fn in Wfold_fns], axis=1)
        vals = ctx.send_vals(vals, (ctx.D, len(Wfold_fns)))
        tot = F.zero
        for i in range(len(Wfold_fns)):
            tot = F.add(tot, F.mul(F.c(gam[:, i]), F.c(vals[:, i])))
        if tot != F.c(fin[1][:, 0]):
            raise ValueError("MoE: folded expert weights")
        for i, r in enumerate(w_routes):
            r(rho_e, vals[:, i])
        # one-hot claims of the routed slots -> address bits
        self._oh_slots(label, rho, fin[0], bits_fn)
        return rho

    def _oh_slots(self, label, rho, fin_oh, bits_fn):
        """OH_k(e, t) = eq(bits(e_tk), e) for routed slots k: product sumchecks -> claims on eb."""
        from .poly import Poly
        from .sumcheck import Prog
        from .llm import eqb_expr
        gp, ctx, p = self.gp, self.gp.ctx, self.p
        F = ctx.F
        nbE, lk, t = self.nbE, self.lk, gp.t
        pe, pm = rho[:, :nbE], rho[:, nbE:]
        for s in range(self.k):
            claim = np.asarray(fin_oh[:, s])
            coefs, polys, expr = [], [], None
            for i in range(nbE):
                x = pe[:, i]
                a = F.sub(F.add(F.c(x), F.c(x)), F.one)
                b_ = F.sub(F.one, F.c(x))
                coefs += [np.array(a, dtype=np.int64), np.array(b_, dtype=np.int64)]
                polys.append(Poly.var(i))
                e = eqb_expr(i, 2 * i, 2 * i + 1)
                expr = e if expr is None else ("*", expr, e)
            prog = Prog(polys, expr, coefs)
            rr, fin = ctx.sumcheck(label + b"-oh", t, 1, [(FULL, 0)] * nbE, claim,
                                   tabs=(lambda s=s: [Tab(f32((self.getw()["idx"][:, s] >> i) & 1), FULL)
                                                      for i in range(nbE)]) if ctx.proving else None,
                                   prog=prog, eq_r=pm)
            ctx.claim(p + "eb", cat(const_pt(ctx.D, [(s >> j) & 1 for j in range(lk)]), rr),
                      {i: fin[i][:, 0] for i in range(nbE)})

    def _w_route(self, tname, cin_bits, cb_in, cb_out, rho_c, rn):
        """Claim on a stacked expert tensor (blocks e, inblock-in, inblock-out; in-block (out low,
        in high)) at (rho_e, rho_c, rn): weights eq over (e, in block, out block)."""
        ctx = self.gp.ctx
        Kin, Kout = 1 << (cin_bits - cb_in), None

        def f(rho_e, value):
            nout = rn.shape[1]
            Ko = 1 << (nout - cb_out)
            Ki = 1 << (rho_c.shape[1] - cb_in)
            pt = cat(rn[:, :cb_out], rho_c[:, :cb_in])
            ee = eq_host(ctx.D, rho_e, self.E + 1)
            ei = eq_host(ctx.D, rho_c[:, cb_in:], Ki) if Ki > 1 else None
            eo = eq_host(ctx.D, rn[:, cb_out:], Ko) if Ko > 1 else None
            wb = {}
            for e in range(self.E + 1):
                for bi in range(Ki):
                    for bo in range(Ko):
                        w = ee[:, e]
                        if ei is not None:
                            w = ctx.F.mul(ctx.F.c(w), ctx.F.c(ei[:, bi]))
                        if eo is not None:
                            w = ctx.F.mul(ctx.F.c(w), ctx.F.c(eo[:, bo]))
                        wb[(e * Ki + bi) * Ko + bo] = np.asarray(w, dtype=np.int64)
            ctx.wclaim(self.p + tname, pt, wb, value)
        return f

    def _wfold(self, Wst, rho_c, rn):
        """(D, 2^nbE) ext: W_e(rho_c, rn) for every expert of a stacked (E + 1, in, out) tensor."""
        Gx = self.gp.ctx.G
        ec = Gx.eq_table(rho_c)
        en = Gx.eq_table(rn)
        out = torch.zeros((self.gp.ctx.D, 1 << self.nbE), dtype=torch.int32, device="cuda")
        for e in range(Wst.shape[0]):
            We = Wst[e]                                                       # (in, out) int8
            r1 = Gx.rowdot(We.reshape(-1).contiguous(), en, We.shape[0], We.shape[1])   # (D, in)
            out[:, e] = torch.from_numpy(np.asarray(Gx.dot(r1, ec), dtype=np.int64) % tb.P).to(torch.int32).cuda()
        return out

    def _gathered_rows(self, Wst, rn, cin):
        """Phase-1 table: per slot s, row t: W[e_ts](., rn) as ext (D, K1 2^(cin + t)), [s][t][c]."""
        Gx = self.gp.ctx.G
        en = Gx.eq_table(rn)
        ids = self.getw()["ids"]
        T = self.gp.T
        folded = torch.stack([Gx.rowdot(Wst[e].reshape(-1).contiguous(), en, Wst.shape[1], Wst.shape[2])
                              for e in range(Wst.shape[0])])                  # (E+1, D, in)
        g = folded[ids.T.reshape(-1)]                                          # (K1 T, D, in)
        return g.permute(1, 0, 2).reshape(self.gp.ctx.D, -1).contiguous()

    def gate_up_product(self):
        """Claims on accg, accu (per (slot, fblock) at (rn', rt)) -> qp2 and the stacked Wg, Wu."""
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        F, Gx = ctx.F, ctx.G
        t, cbe, Kde, K1, ld = gp.t, self.cbe, self.Kde, self.K1, self.ld
        HW = self.hc.getw if ctx.P else None
        (pg_, vg), = ctx.take((p, "accg"))
        (pu_, vu), = ctx.take((p, "accu"))
        assert np.array_equal(np.asarray(pg_), np.asarray(pu_))
        rnp, rt = pg_[:, :cbe], pg_[:, cbe:]
        tau = ctx.chal(nbits(Kde)) if Kde > 1 else np.zeros((ctx.D, 0), dtype=np.int64)
        rn = cat(rnp, tau)
        vg_s = np.stack([ctx.blockcomb(tau, vg[:, s * Kde:(s + 1) * Kde]) for s in range(K1)], axis=1)
        vu_s = np.stack([ctx.blockcomb(tau, vu[:, s * Kde:(s + 1) * Kde]) for s in range(K1)], axis=1)
        gam = ctx.chal()
        lam = ctx.chal(K1)
        claim = F.zero
        for s in range(K1):
            claim = F.add(claim, F.mul(F.c(lam[:, s]), F.add(F.c(vg_s[:, s]), F.mul(F.c(gam), F.c(vu_s[:, s])))))

        def tabs():
            A = f32(HW()["n2"]["qp"].reshape(-1))                               # [t][c], c low
            Wg = self._gathered_rows(Ly.Wge, rn, ld)
            Wu = self._gathered_rows(Ly.Wue, rn, ld)
            Wc = Gx.add(Wg, Gx.scale(Wu, np.asarray(gam, dtype=np.int64)))
            return [Tab(Gx.eq_table(rt), ROW, ld, shared=True), Tab(A, ROW, 0, shared=True), Tab(Wc, FULL)]
        shapes = [(ROW, ld), (ROW, 0), (FULL, 0)]
        rho, fin = ctx.sumcheck(b"moe-gu-p1", ld + t, K1, shapes, np.array(claim), tabs=tabs if ctx.proving else None,
                                terms=[(np.array(F.one), [0, 1, 2])], bw=lam)
        rho_c, rho_t = rho[:, :ld], rho[:, ld:]
        check_eq(ctx, b"moe-gu-p1", fin[0], rt, rho_t)
        # qp2 at (rho_c, rho_t): rm layout (cb low, then rows, blocks = c >> cb)
        cb = gp.cb
        ctx.point_claim(self.hc.p + "qp2", cat(rho_c[:, :cb], rho_t, rho_c[:, cb:]), fin[1][:, 0],
                        data=rm(HW()["n2"]["qp"], cb) if ctx.P else None)
        self._phase2(b"moe-gu", rho_c, rho_t, fin[2],
                     [lambda: self._wfold(Ly.Wge, rho_c, rn), lambda: self._wfold(Ly.Wue, rho_c, rn)],
                     [self._w_route("Wge", ld, cb, cbe, rho_c, rn), self._w_route("Wue", ld, cb, cbe, rho_c, rn)],
                     None)

    def down_product(self):
        """Claims on accd (T x d) -> q2 (slot blocks) and the stacked Wd."""
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        F, Gx = ctx.F, ctx.G
        t, cb, Kd, K1, lde, cbe, Kde = gp.t, gp.cb, gp.Kd, self.K1, self.lde, self.cbe, self.Kde
        W = self.getw if ctx.P else None
        cl = ctx.take((p, "accd"))
        (pt, vals), = cl
        po, v = combine_blocks(ctx, pt[:, :cb], vals, nbits(Kd))
        rt = pt[:, cb:]
        rn = po
        ones = np.zeros((ctx.D, K1), dtype=np.int64)
        ones[0, :] = 1

        def tabs():
            q2 = f32(W()["q2"].permute(1, 0, 2).reshape(-1))                     # [s][t][f]
            Wd = self._gathered_rows(Ly.Wde, rn, lde)
            return [Tab(Gx.eq_table(rt), ROW, lde, shared=True), Tab(q2, FULL), Tab(Wd, FULL)]
        shapes = [(ROW, lde), (FULL, 0), (FULL, 0)]
        rho, fin = ctx.sumcheck(b"moe-d-p1", lde + t, K1, shapes, np.array(v), tabs=tabs if ctx.proving else None,
                                terms=[(np.array(F.one), [0, 1, 2])], bw=ones)
        rho_f, rho_t = rho[:, :lde], rho[:, lde:]
        check_eq(ctx, b"moe-d-p1", fin[0], rt, rho_t)
        # q2 per slot at (rho_f, rho_t): blocks (s, fb) of (cbe low, rows)
        ef = eq_host(ctx.D, rho_f[:, cbe:], Kde) if Kde > 1 else None
        pin = cat(rho_f[:, :cbe], rho_t)
        for s in range(K1):
            wb = {s * Kde + b: (ef[:, b] if ef is not None else const_pt(ctx.D, [1])[:, 0]) for b in range(Kde)}
            ctx.wclaim(p + "q2", pin, wb, fin[1][:, s])
        self._phase2(b"moe-d", rho_f, rho_t, fin[2], [lambda: self._wfold(Ly.Wde, rho_f, rn)],
                     [self._w_route("Wde", lde, cbe, cb, rho_f, rn)], None)

    # ------------------------------------------------------------ slots and router
    def step_slots(self):
        """Routed slots over (lk + t): address bits, g, w, the expert exponents; the dynamic
        multiset (slot side), w = Div(10 g, S + 1, 2^9) with S = sum_k g (virtual)."""
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, lk, nbE = gp.t, self.lk, self.nbE
        W = self.getw if ctx.P else None
        D = ctx.D
        db = DB(ctx, p + "moe.slots", lk + t)
        bits = [db.col(f"eb{i}", lambda i=i: rm((W()["idx"] >> i) & 1, lk), R_blk(ctx, p + "eb", bmap=lambda b, i=i: i))
                for i in range(nbE)]
        g = db.col(p + "g", lambda: rm(W()["g"], lk), R_blk(ctx, p + "g"))
        wv = db.col(p + "w", lambda: rm(W()["wt"], lk), R_blk(ctx, p + "w"))
        eg, eu, ed = (db.col(p + nm, lambda key=key: rm(W()[key][:, :self.k], lk), R_blk(ctx, p + nm))
                      for nm, key in (("seg", "eg"), ("seu", "eu"), ("sed", "ed")))

        def r_sum(pt, vals):
            ctx.claim(p + "g", cat(half_pt(D, lk), pt), {0: (np.asarray(vals[:, 0]) * pow(1 << lk, tb.P - 2, tb.P)) % tb.P})
        S = db.col("gsum", lambda: f32(W()["S"]), r_sum, kind=ROW, c=lk)
        T = gp.T
        ti = db.col("ti", lambda: f32(torch.arange(T, device="cuda")),
                    R_pub(ctx, lambda pt: mle_host(ctx, torch.arange(T, device="cuda"), pt).reshape(-1, 1)),
                    kind=ROW, c=lk)
        d = db.dom
        e = Poly.const(0)
        for i, b in enumerate(bits):
            d.zero(b * (1 - b))
            e = e + (1 << i) * b
        d.lookup(24, self.E - 1 - e)
        d.lookup(self.tag, ti, e, g, eg, eu, ed, dynamic=True)
        gd.div_elem(db, int(round(self.gp.M.cfg.rscale * 4)) * g, S + 1, wv, 1 << (G.W_FRAC - 2), 13)
        db.run()

    def step_router(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        cb, t, Kd, cbr, KE, E = gp.cb, gp.t, gp.Kd, self.cbr, self.KE, self.E
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        T = gp.T
        db = DB(ctx, p + "moe.router", cbr + t, KE)
        acc = db.col("accr", lambda: rm(W()["acc_r"], cbr), R_virt(ctx, (p, "accr")))
        Fc = {f: db.col(p + f, (lambda f=f: rm(W()[f], cbr)), R_blk(ctx, p + f))
              for f in ("z", "zo", "zwh", "s16", "s12", "sel", "dfl")}
        Eh = db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"), kind=ROW,
                    c=cbr, shared=True)
        pEh = db.col(self.hc.p + "n2.pEh", lambda: f32(HW()["n2"]["pEh"]), R_blk(ctx, self.hc.p + "n2.pEh"),
                     kind=ROW, c=cbr, shared=True)
        th = db.col("theta", lambda: f32(W()["theta"]), R_virt(ctx, (p, "theta")), kind=ROW, c=cbr, shared=True)
        jt = db.col("jt", lambda: f32(W()["jt"]), R_virt(ctx, (p, "jt")), kind=ROW, c=cbr, shared=True)
        ti = db.col("ti", lambda: f32(torch.arange(T, device="cuda")),
                    R_pub(ctx, lambda pt: mle_host(ctx, torch.arange(T, device="cuda"), pt).reshape(-1, 1)),
                    kind=ROW, c=cbr, shared=True)

        def colpub(name, vec):
            X = lambda: rm(vec.reshape(1, -1).to(torch.int64), cbr)

            def fn(pt):
                Xr = X().reshape(KE, -1)
                return np.stack([mle_host(ctx, Xr[k], pt) for k in range(KE)], axis=1)
            return db.col(name, X, R_pub(ctx, fn), kind=COL, c=cbr)
        kcv = (-G.R_E - Ly.eWr).to(torch.int64)
        kc = colpub("rkc", kcv)
        pk = colpub("rpk", torch.tensor([tb.p2(int(k)) for k in kcv.tolist()], device="cuda"))
        bias = colpub("rbias", Ly.rbias)
        ji = colpub("ji", torch.arange(E, device="cuda"))
        egp = colpub("egp", Ly.eWge[:E])
        eup = colpub("eup", Ly.eWue[:E])
        edp = colpub("edp", Ly.eWde[:E])
        d = db.dom
        gd.satshift_elem_ext(db, acc, Fc["z"], Fc["zo"], Fc["zwh"], kc + Eh, pk * pEh, 0, 1 << 15)
        d.lookup(gt.RSIG, Fc["z"] + (1 << 15), Fc["s16"], Fc["s12"])
        a = Fc["s16"] + bias
        sel, df = Fc["sel"], Fc["dfl"]
        d.zero(sel * (1 - sel))
        d.zero(df * (1 - df))
        d.zero(df * (a - th))
        d.lookup(24, (1 - df) * (sel * (a - th - 1) + (1 - sel) * (th - a - 1))
                 + df * (sel * (jt - ji) + (1 - sel) * (ji - jt - 1)))
        d.lookup(self.tag, ti, ji, Fc["s12"], egp, eup, edp, num=-sel)
        db.run()
        # rows: boundary index bits, its bound, sum of sel = k
        db = DB(ctx, p + "moe.rrows", t)
        nb = nbits(E)
        bits = [db.col(f"jtb{i}", lambda i=i: f32((W()["jt"] >> i) & 1), R_blk(ctx, p + "jtb", bmap=lambda b, i=i: i))
                for i in range(nb)]
        jv = db.col("jt", lambda: f32(W()["jt"]), R_virt(ctx, (p, "jt2")))
        ss = db.col("selsum", lambda: f32(W()["sel"].sum(dim=1)), R_virt(ctx, (p, "selsum")))
        d = db.dom
        js = Poly.const(0)
        for i, b in enumerate(bits):
            d.zero(b * (1 - b))
            js = js + (1 << i) * b
        d.zero(jv - js)
        d.lookup(24, E - 1 - js)
        d.zero(ss - self.k)
        db.run()
        if not ctx.active:
            return
        # jt claims (router domain row column and rows domain) -> one point: claim on the bits
        # theta and the sel row sum: gather sumcheck with h = s16 + bias, q = sel (sel^2 = sel)
        (pth, vth), = ctx.take((p, "theta"))
        (pss, vss), = ctx.take((p, "selsum"))
        (pj1, vj1), = ctx.take((p, "jt"))
        (pj2, vj2), = ctx.take((p, "jt2"))
        for pj, vj in ((pj1, vj1), (pj2, vj2)):
            self._jt_claim(pj, vj[:, 0])
        # theta and selsum at different points: two sumchecks (theta: gather; selsum: row sum)
        biasT = lambda: rm(Ly.rbias.reshape(1, -1).expand(T, -1), cbr)

        def r_bias(pt, vals):
            if not ctx.P:
                Xr = biasT().reshape(KE, -1)
                exp = np.stack([mle_host(ctx, Xr[k], pt) for k in range(KE)], axis=1)
                if not np.array_equal(exp % tb.P, np.asarray(vals) % tb.P):
                    raise ValueError("MoE: router bias")
        gather_rowsum(ctx, b"moe-theta", t, pth, KE, cbr,
                      [(p + "s16", lambda: rm(W()["s16"], cbr), R_blk(ctx, p + "s16")), ("rb", biasT, r_bias)],
                      lambda c: c[0] + c[1], None, vth[:, 0], None, p + "jtb", lambda: [(W()["jt"] >> i) & 1 for i in range(nb)])
        self._rowsum(b"moe-selsum", pss, vss[:, 0], p + "sel", lambda: rm(W()["sel"], cbr))
        # router product
        cl = []
        for pt, vals in ctx.take((p, "accr")):
            po, v = combine_blocks(ctx, pt[:, :cbr], vals, nbits(KE))
            cl.append((po, pt[:, cbr:], v))
        matmul(ctx, b"moe-router", self.hc.p + "qp2", (lambda: rm(HW()["n2"]["qp"], cb)) if ctx.P else None, Kd, T,
               p + "Wr", Ly.Wr if ctx.P else None, KE, cb, cl, cbo=cbr)

    def _jt_claim(self, pt, v):
        """jt(pt) = sum_i 2^i jtb_i(pt): claims on the bit tensor (prover sends bit values)."""
        ctx, p = self.gp.ctx, self.p
        nb = nbits(self.E)
        vals = None
        if ctx.P:
            W = self.getw()
            vals = np.stack([np.asarray(ctx.G.mle(f32((W["jt"] >> i) & 1), pt), dtype=np.int64) for i in range(nb)],
                            axis=1)
        vals = ctx.send_vals(vals, (ctx.D, nb))
        F = ctx.F
        tot = F.zero
        for i in range(nb):
            tot = F.add(tot, F.mul(F.base(1 << i), F.c(vals[:, i])))
        if tot != F.c(v):
            raise ValueError("MoE: boundary index bits")
        ctx.claim(p + "jtb", pt, {i: vals[:, i] for i in range(nb)})

    def _rowsum(self, label, rowpt, val, tname, data):
        """sum_{x} eq(r, rows) X(rows, x) = val over a (cbr + t) x KE tensor -> claim on X."""
        gp, ctx = self.gp, self.gp.ctx
        F = ctx.F
        cbr, KE, t = self.cbr, self.KE, gp.t

        def tabs():
            return [Tab(ctx.G.eq_table(rowpt), ROW, cbr, shared=True), Tab(data(), FULL)]
        rho, fin = ctx.sumcheck(label, cbr + t, KE, [(ROW, cbr), (FULL, 0)], np.array(val),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1])])
        check_eq(ctx, label, fin[0], rowpt, rho[:, cbr:])
        ctx.claim(tname, rho, fin[1])
