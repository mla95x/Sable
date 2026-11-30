"""Incremental F_O of GLM-5.3-Flash (evaluation: greedy generation), bit-identical to glm_model.forward.

F_O is causal (a row depends on itself and earlier rows only), so a sequence can be extended a few rows
at a time from per-layer caches:
  KDA  the last conv - 1 rows of each conv input; the recurrent state after the last complete chunk
       (glm_model.kda_chunk_step) and the inputs of the open chunk, which is recomputed as it grows;
  MLA  every row's latent c^; the pooled index keys of the complete pools and the rows of the open pool.
Everything else in a layer is row-wise.  The code below follows glm_model.kda / glm_model.mla line by
line for the new rows (calibration off); tests/test_glm_decode.py checks it against glm_model.forward."""
import math
import torch
from . import glm_model as G
from .glm_model import (imm, requant, normscale, normunit, eps_int, satshift, gsr, ieinsum, fdiv, bitlen,
                        div_round, tab_silu16, tab_lam, tab_sig, tab_cexp, tab_exp, kz_kmax, kda_chunk_step)


def _cat(a, b):
    return b if a is None else torch.cat([a, b])


# cached values all fit 32 bits (F_O's ranges: |state| <= AMAX, 8- to 16-bit streams); kept as int32
# to halve the caches of the sequences in flight, read back as int64
def _keep(x):
    return x.to(torch.int32)


def _use(x):
    return None if x is None else x.to(torch.int64)


# ------------------------------------------------------------------- KDA
def _kda_recur(st, qh, kh, vh, lam, beta):
    """kda_chunks on new rows from the cached state and open chunk: (z, ft) of the new rows."""
    T, H, D = qh.shape
    dev = qh.device
    if "Hs" not in st:
        st["Hs"] = _keep(torch.zeros((H, D, D), dtype=torch.int64, device=dev))
        st["Hq"] = _keep(torch.zeros((H, D, D), dtype=torch.int64, device=dev))
        st["f"] = torch.zeros((H, 1), dtype=torch.int64, device=dev)
    zs, fts, i = [], [], 0
    while i < T:
        n0 = 0 if st.get("open") is None else st["open"][0].shape[0]
        take = min(T - i, G.KDA_C - n0)
        new = (qh[i:i + take], kh[i:i + take], vh[i:i + take], lam[i:i + take], beta[i:i + take])
        op = new if st.get("open") is None else tuple(torch.cat([_use(a), b]) for a, b in zip(st["open"], new))
        z, ft, Hs, Hq, f = kda_chunk_step(*op, _use(st["Hs"]), _use(st["Hq"]), st["f"])
        zs.append(z[n0:])
        fts.append(ft[n0:])
        if n0 + take == G.KDA_C:
            st["Hs"], st["Hq"], st["f"], st["open"] = _keep(Hs), _keep(Hq), f, None
        else:
            st["open"] = tuple(_keep(a) for a in op)
        i += take
    return torch.cat(zs), torch.cat(fts)


def kda_new(M, Ly, qp, Eh, st):
    """glm_model.kda on new rows of a sequence; st: its KDA cache (a dict, empty for a new sequence)."""
    cfg = M.cfg
    cal = M.cal
    assert not cal.on
    T = qp.shape[0]
    H, D = cfg.kh, cfg.kd
    w = H * D
    dev = qp.device
    acc = imm(qp, Ly.Win)
    l = Ly.l
    ys = []
    for i, nm in enumerate("qkv"):
        cols = slice(i * w, (i + 1) * w)
        xa = acc[:, cols]
        Wc, ex = Ly.conv[i]
        eK = cal.e[(l, nm, "eK")]
        xh = satshift(xa, (ex - Ly.eWin[cols]).unsqueeze(0) + Eh.unsqueeze(1), 0, G.KX_B)
        xf = _cat(_use(st.get(("xh", i))), xh)                 # the cached earlier rows, then the new ones
        npv = xf.shape[0] - T
        kap = torch.zeros_like(xh)
        for j in range(cfg.conv):
            s0 = npv - (cfg.conv - 1 - j)                      # x^[t - sh] for the new rows t
            if s0 >= 0:
                kap += Wc[j].unsqueeze(0) * xf[s0:s0 + T]
            elif T + s0 > 0:
                kap[-s0:] += Wc[j].unsqueeze(0) * xf[:T + s0]
        st[("xh", i)] = _keep(xf[-(cfg.conv - 1):])
        kap = gsr(kap, G.KAP_SH)
        eY = cal.e[(l, nm, "eY")]
        assert bool((kap.abs() <= 1 << 16).all())
        ys.append(tab_silu16(dev, eK + G.KAP_SH, eY, B=G.U_B)[kap + (1 << 16)])
    yq, yk, yv = (y.reshape(T, H, D) for y in ys)
    q8, eq8 = requant(yq, 0, 17, G.QK_PRE)
    k8, ek8 = requant(yk, 0, 17, G.QK_PRE)
    qh = normunit(q8, G.L2C, 0, 181, eps=eps_int(1, 1e-6, eq8 + cal.e[(l, "q", "eY")]), mb=G.QK_MB)
    kh = normunit(k8, G.L2C, 0, 181, eps=eps_int(1, 1e-6, ek8 + cal.e[(l, "k", "eY")]), mb=G.QK_MB)
    vh = yv
    o0 = 3 * w
    fa_u = Ly.eWin[o0:o0 + D]
    m_u = int(fa_u.max())
    fa_al = gsr(acc[:, o0:o0 + D], (m_u - fa_u).unsqueeze(0))
    qfa, efa = requant(fa_al)
    accf = imm(qfa, Ly.Wfb)
    bias_z = torch.round(Ly.dt * (1 << G.HC_E)).to(torch.int64)
    kz = (-G.HC_E - Ly.eWfb - m_u).unsqueeze(0) - (efa - Eh).unsqueeze(1)
    assert int(kz.max()) <= Ly.kz_kmax, "KDA decay logit shift beyond its wrap-free bound"
    z = satshift(accf, kz, bias_z.unsqueeze(0), G.KZ_B)
    lam = tab_lam(dev, cfg.gate_lb)[z + G.KZ_B].reshape(T, H, D)
    ob = o0 + D
    zb = satshift(acc[:, ob:ob + H], (-G.HC_E - Ly.eWin[ob:ob + H]).unsqueeze(0) + Eh.unsqueeze(1), 0, G.KZ_B)
    beta = tab_sig(dev, 8)[zb + G.KZ_B]
    og = ob + H
    ga_u = Ly.eWin[og:og + D]
    mg = int(ga_u.max())
    ga_al = gsr(acc[:, og:og + D], (mg - ga_u).unsqueeze(0))
    qga, ega = requant(ga_al)
    accg = imm(qga, Ly.Wgb)
    kg = (-G.HC_E - Ly.eWgb - mg).unsqueeze(0) - (ega - Eh).unsqueeze(1)
    assert int(kg.max()) <= kz_kmax(0), "KDA gate logit shift beyond its wrap-free bound"
    zg = satshift(accg, kg, 0, G.KZ_B)
    sg = tab_sig(dev, 13)[zg + G.KZ_B].reshape(T, H, D)
    z_o, ft = _kda_recur(st, qh, kh, vh, lam, beta)
    qo, eo = requant(z_o)
    eYv = cal.e[(l, "v", "eY")]
    qn, Ehn = normscale(qo, eps_int(D * D, cfg.eps, eo + ft - G.L2E + eYv))
    g = sg * qn
    Xt = (-Ehn).max(dim=1, keepdim=True).values
    wv = gsr(g, (Xt + Ehn).unsqueeze(-1))
    qm, em = requant(wv.reshape(T, w), B=G.Y_B)
    acco = imm(qm, Ly.Wo)
    y = gsr(acco, -(Ly.eWo + em + Xt.squeeze(1) - 13 + M.f_h).unsqueeze(1))
    assert bool((y.abs() <= G.AMAX).all()), "KDA output outside A"
    return y


# ------------------------------------------------------------------- MLA
def mla_new(M, Ly, qp, Eh, st):
    """glm_model.mla on new rows of a sequence; st: its MLA cache (a dict, empty for a new sequence)."""
    cfg = M.cfg
    cal = M.cal
    assert not cal.on
    l = Ly.l
    T = qp.shape[0]
    dev = qp.device
    nh, kvr, qr, ih, ihd, P_ = cfg.nh, cfg.kv_lora, cfg.q_lora, cfg.ih, cfg.ihd, cfg.kpool
    t0 = st.get("n", 0)                                       # rows before the new ones
    acc = imm(qp, Ly.Win)
    o = 0

    def cols(n_):
        nonlocal o
        s_ = slice(o, o + n_)
        o += n_
        return s_
    cq, ckv, cik, ciw, cig = cols(qr), cols(kvr), cols(ihd), cols(ih), cols(ihd)

    def aligned(s_):
        mu_ = int(Ly.eWin[s_].max())
        return gsr(acc[:, s_], (mu_ - Ly.eWin[s_]).unsqueeze(0)), mu_
    xa, mu_ = aligned(cq)
    qq, eqq = requant(xa)
    qr8, Ehq = normscale(qq, eps_int(qr, cfg.eps, eqq + mu_ - Eh))
    assert int(Ehq.max()) <= G.EHQ_MAX, "MLA q_resid norm exponent beyond EHQ_MAX"
    xa, mu_c = aligned(ckv)
    qc, ec_ = requant(xa)
    ch = normunit(qc, 126.5, G.LAT_S, eps=eps_int(kvr, cfg.eps, ec_ + mu_c - Eh), mb=G.NU_MB)
    accq = imm(qr8, Ly.Wqk)
    e_c = math.log2(math.sqrt(kvr) / (126.5 * 2 ** G.LAT_S))
    eqo = (M.E_attn + torch.zeros(nh, dtype=torch.int64, device=dev)).repeat_interleave(kvr)
    qt = satshift(accq, (eqo - Ly.eWqk).unsqueeze(0) + Ehq.unsqueeze(1), 0, 127).view(T, nh, kvr)
    acci = imm(qr8, Ly.Wiq)
    eiq = cal.e[(l, "eiq")]
    iq = satshift(acci, (eiq - Ly.eWiq).unsqueeze(0) + Ehq.unsqueeze(1), 0, 127).view(T, ih, ihd)
    xa, mu_k = aligned(cik)
    q8, e8 = requant(xa)
    cen = ihd * q8 - q8.sum(dim=1, keepdim=True)
    qk8, e2k = requant(cen)
    nk = normunit(qk8, 126.5, G.IK_S, eps=eps_int(ihd, 1e-6, e2k + e8 + mu_k - Eh - 7), mb=G.NU_MB)
    ik = satshift(nk * Ly.ikw.unsqueeze(0), 12, Ly.ikb.unsqueeze(0), 127)
    eiw = cal.e[(l, "eiw")]
    iw = satshift(acc[:, ciw], (eiw - Ly.eWin[ciw]).unsqueeze(0) + Eh.unsqueeze(1), 0, 127)
    ape = torch.round(Ly.ape * (1 << G.HC_E)).to(torch.int64)
    tq = t0 + torch.arange(T, device=dev)                      # the new rows' positions
    gl = satshift(acc[:, cig], (-G.HC_E - Ly.eWin[cig]).unsqueeze(0) + Eh.unsqueeze(1), ape[tq % P_], G.HC_B)
    # caches: the latents of every row, the pooled keys of complete pools
    ch_all = _cat(_use(st.get("ch")), ch)
    st["ch"] = _keep(ch_all)
    pik, pgl = _cat(_use(st.get("pik")), ik), _cat(_use(st.get("pgl")), gl)   # rows of the open pool, then the new
    while pik.shape[0] >= P_:
        glp = pgl[:P_].unsqueeze(0)
        Mx = glp.max(dim=1, keepdim=True).values
        Ep = tab_cexp(dev)[Mx - glp]
        st["Kp"] = _cat(st.get("Kp"), div_round((Ep * pik[:P_].unsqueeze(0)).sum(dim=1), Ep.sum(dim=1), 1))
        pik, pgl = pik[P_:], pgl[P_:]
    st["pik"], st["pgl"] = _keep(pik), _keep(pgl)
    T_all = t0 + T
    st["n"] = T_all
    npool = T_all // P_
    Kp = st.get("Kp", torch.zeros((0, ihd), dtype=torch.int64, device=dev))
    I = torch.empty((T, npool), dtype=torch.int64, device=dev)
    tb = max(1, (1 << 26) // max(1, iq.shape[1] * npool))
    for r0 in range(0, T, tb):
        rs = slice(r0, min(T, r0 + tb))
        cs = gsr(ieinsum("thc,pc->thp", iq[rs], Kp), 10)
        I[rs] = ieinsum("th,thp->tp", iw[rs], cs.clamp(min=0))
        del cs
    nvis = (tq + 1) // P_
    valid = torch.arange(npool, device=dev).unsqueeze(0) < nvis.unsqueeze(1)
    kp = cfg.topk // P_
    key = torch.where(valid, I * (npool + 1) + (npool - torch.arange(npool, device=dev)).unsqueeze(0),
                      torch.full_like(I, -(1 << 62)))
    kk = min(kp, npool)
    sel = torch.zeros((T, npool), dtype=torch.bool, device=dev)
    if kk:
        top = torch.topk(key, kk, dim=-1).indices
        sel.scatter_(1, top, True)
        sel &= valid
    mask = sel.repeat_interleave(P_, dim=1)
    if mask.shape[1] < T_all:
        mask = torch.cat([mask, torch.zeros((T, T_all - mask.shape[1]), dtype=torch.bool, device=dev)], dim=1)
    tail = (tq + 1) % P_
    rows = torch.arange(T, device=dev)
    for j in range(P_ - 1):
        ok = j < tail
        mask[rows[ok], tq[ok] - j] = True
    M.attn_scale = 2.0 ** e_c / math.sqrt(cfg.qk)
    texp = tab_exp(dev, M.E_attn, M.attn_scale)
    Dd = torch.empty((nh, T), dtype=torch.int64, device=dev)
    N = torch.empty((T, nh, kvr), dtype=torch.int64, device=dev)
    tb = max(1, (1 << 26) // (nh * T_all))
    for r0 in range(0, T, tb):
        rs = slice(r0, min(T, r0 + tb))
        a_ = ieinsum("thc,jc->htj", qt[rs], ch_all)
        mk = mask[rs].unsqueeze(0)
        mh = torch.where(mk, a_, torch.full_like(a_, -(1 << 40))).max(dim=-1, keepdim=True).values
        xd = (mh - a_).clamp(0, (1 << 24) - 1)
        p_ = torch.where(mk, texp[xd], torch.zeros_like(a_))
        Dd[:, rs] = p_.sum(dim=-1)
        N[rs] = ieinsum("htj,jc->thc", p_, ch_all)
        del a_, mk, mh, xd, p_
    assert bool((N.abs() < 1 << 29).all())
    nq, en = requant(N, B=G.Y_B)
    E_D = bitlen(Dd).T - 16
    delta = (Dd.T >> E_D.clamp(min=0)) << (-E_D).clamp(min=0)
    recip = fdiv(torch.full_like(delta, 1 << 32), delta)
    ex = en - E_D
    Gt = ex.max(dim=1, keepdim=True).values
    om = gsr(recip, 2 + (Gt - ex))
    r = nq * om.unsqueeze(-1)
    q2, e2 = requant(r.reshape(T, nh * kvr), B=G.Y9_B)
    acco = imm(q2, Ly.Wo)
    y = gsr(acco, -(M.f_h + Ly.eWo + e2 + Gt.squeeze(1) - 30).unsqueeze(1))
    assert bool((y.abs() <= G.AMAX).all()), "MLA output outside A"
    return y


# ------------------------------------------------------------------- layers and sequences
def _ffn(M, Ly, X):
    post, C, x = G.hc_pre(M, Ly.hc[1], X)
    qp, Eh = G.rmsnorm_in(M, x)
    y = G.moe(M, Ly, qp, Eh) if Ly.moe else G.mlp(M, Ly, qp, Eh)
    return G.hc_post(post, C, X, y)


def layer_new(M, Ly, Xs, caches):
    """glm_model.layer_forward_seqs on new rows: Xs the new rows of each sequence, caches their caches
    for this layer (dicts, updated).  A sequence whose values leave F_O's ranges (an AssertionError, as
    the prover's range checks would reject it) becomes ("fail", layer, message); the others go on.  The
    mixer, the only part that updates a cache, runs per sequence, so a failure leaves the others' caches
    as they should be; the row-wise rest runs on the batch, one sequence at a time if the batch fails."""
    out = list(Xs)
    live = [k for k, X in enumerate(Xs) if not isinstance(X, tuple)]
    if not live:
        return out
    X = torch.cat([Xs[k] for k in live])
    post, C, x = G.hc_pre(M, Ly.hc[0], X)
    qp, Eh = G.rmsnorm_in(M, x)
    ys, s, ok = {}, 0, []
    for k in live:
        n = Xs[k].shape[0]
        try:
            ys[k] = (mla_new if Ly.mla else kda_new)(M, Ly, qp[s:s + n], Eh[s:s + n], caches[k])
            ok.append(k)
        except AssertionError as e:
            out[k] = ("fail", Ly.l, str(e))
        s += n
    if not ok:
        return out
    starts = dict(zip(live, torch.tensor([0] + [Xs[k].shape[0] for k in live]).cumsum(0).tolist()))
    rows = torch.cat([torch.arange(starts[k], starts[k] + Xs[k].shape[0], device=X.device) for k in ok])
    X1 = G.hc_post(post[rows], C[rows], X[rows], torch.cat([ys[k] for k in ok]))
    lens = [Xs[k].shape[0] for k in ok]
    try:
        for k, Y in zip(ok, _ffn(M, Ly, X1).split(lens)):
            out[k] = Y
    except AssertionError:
        for k, Xk in zip(ok, X1.split(lens)):
            try:
                out[k] = _ffn(M, Ly, Xk)
            except AssertionError as e:
                out[k] = ("fail", Ly.l, str(e))
    return out


class Decoder:
    """Greedy generation with the whole model in one process (tests, small models): extend(tokens) runs
    new tokens of each sequence and returns the logits of their last rows."""

    def __init__(self, M, nseq):
        self.M = M
        self.caches = [[{} for _ in M.layers] for _ in range(nseq)]

    def extend(self, toks):
        Xs = [G.embed(self.M, t) for t in toks]
        for i, Ly in enumerate(self.M.layers):
            Xs = layer_new(self.M, Ly, Xs, [c[i] for c in self.caches])
        return torch.stack([G.head(self.M, X[-1:])[0] for X in Xs])
