"""Global lookup table of the GLM-5.3-Flash function (glm_model.py): the standard tags of
tables.py (ranges, STAR8, POW, SR, NPOW, RSQ, RECIP; EXPT for sampling) plus the GLM
tables below, in a layout of 2^27 rows.  Rows are selected by v0; two-dimensional tables
carry a combined index in v0 and the coordinates in the next values, so a lookup fixes
both coordinates.

  HSIG   (l + 8191, round(2^14 sigmoid(l / 128)))            |l| <= 8191   mHC pre / post
  CEXP   (d, round(2^13 exp(-d / 128)))                      0 <= d < 16383 mHC comb, pooling
  LAM    (z + 2047, lambda(z))                               KDA log-decay (<= 0)
  SIG8   (z + 2047, round(2^8 sigmoid(z / 128)))             KDA beta
  SIG13  (z + 2047, round(2^13 sigmoid(z / 128)))            KDA output gate
  SILUG  (c + 2^14, SiLU(min(c 2^-9, 10)) 2^11)              MLP / expert gate
  QD     ((D + QD_D) 363 + x + 181, D, x, round(x e^(D 2^-10)))
  DEC    (-D, round(2^13 e^(D 2^-10)))                      -2^20 <= D <= 0
  MUL8   (g 363 + x + 181, g, x, round(x g / 2^13))          0 <= g <= 2^13, |x| <= 181
  EXPA   (x, round(2^10 exp(-x 2^E_attn scale)))             MLA softmax, x < 2^24
  RSIG   (z + 2^15, round(2^16 sigmoid), round(2^12 sigmoid)) router, units 2^-11
  LOGS   (S - 2^13, round(128 ln(S 2^-13)))                  2^13 <= S <= 2^15  mHC row-softmax log normalizer
  SOFTP  (x + 2^14, round(128 ln(1 + e^(x/128))))           -2^14 <= x < 2^11  mHC softmax floor 1e-6
  UNIT181, UNIT126: NormUnit factors (delta - 2^14, mu)
  STAR9W, STAR10, STAR12, STAR14, STAR15: symmetric 9, 10, 12, 14, 15-bit ranges
  EPS_*  (lu + 64, round(n eps 2^-2lu) in [1, 2^29]): the norm epsilons, one tag per site
  SILU16_*: KDA conv output -> SiLU, one tag per (input, output) scale pair"""
import math
import torch
import torch.nn.functional as F
from . import tables as tb
from . import glm_model as G

GLM_DYN0 = 128      # the GLM pipeline's first dynamic tag (tables.Layout dyn0; the Qwen pipeline keeps 64)

_T0 = tb.RTEXP + 1   # the GLM tags follow the standard ones
HSIG, CEXP, LAM, SIG8, SIG13, SILUG, QD, DEC, MUL8, EXPA, RSIG, UNIT181, UNIT126, STAR12, STAR15, STAR14, STAR10, STAR9W, LOGS, SOFTP = range(_T0, _T0 + 20)
EPS0 = _T0 + 20    # 8 EPS tags
SILU0 = EPS0 + 8   # SILU16 tags
EPS_LU = 64
LOG_ROWS = 27

# norm sites: (n, eps)
EPS_SITES = {"hc": None, "x": None, "q_a": None, "kv_a": None, "ik": None, "qk": None, "o": None}


def eps_sites(cfg):
    d = cfg.d
    return {"hc": (cfg.hc * d, cfg.eps), "x": (d, cfg.eps), "q_a": (cfg.q_lora, cfg.eps),
            "kv_a": (cfg.kv_lora, cfg.eps), "ik": (cfg.ihd, 1e-6), "qk": (1, 1e-6),
            "o": (cfg.kd * cfg.kd, cfg.eps)}


def silu_variants(M):
    """Sorted (input exponent, output exponent) pairs of the KDA SiLU tables of model M."""
    out = set()
    for Ly in M.layers:
        if Ly.mla:
            continue
        for nm in "qkv":
            out.add((M.cal.e[(Ly.l, nm, "eK")] + G.KAP_SH, M.cal.e[(Ly.l, nm, "eY")]))
    return sorted(out)


class GTab:
    """The layout and tags of a GLM model's global table."""

    def __init__(self, M):
        self.M = M
        cfg = M.cfg
        self.sites = eps_sites(cfg)
        self.eps_tag = {k: EPS0 + i for i, k in enumerate(self.sites)}
        self.silu = silu_variants(M)
        self.silu_tag = {v: SILU0 + i for i, v in enumerate(self.silu)}
        assert SILU0 + len(self.silu) <= GLM_DYN0
        nqd = (G.QD_D + 1) * (2 * G.QD_X + 1)
        nmul = ((1 << 13) + 1) * (2 * G.QD_X + 1)
        extra = [(HSIG, 0, 2 * G.HC_B + 1), (CEXP, 0, 2 * G.HC_B + 1), (LAM, 0, 2 * G.KZ_B + 1),
                 (SIG8, 0, 2 * G.KZ_B + 1), (SIG13, 0, 2 * G.KZ_B + 1), (SILUG, 0, (1 << 15) + 1),
                 (QD, 0, nqd), (DEC, 0, (1 << 20) + 1), (MUL8, 0, nmul), (EXPA, 0, 1 << 24),
                 (RSIG, 0, (1 << 16) + 1), (UNIT181, 0, (1 << 16) - (1 << 14)),
                 (UNIT126, 0, (1 << 16) - (1 << 14)), (STAR12, 0, 4095), (STAR15, 0, 32767), (STAR14, 0, 16383),
                 (STAR10, 0, 1023), (STAR9W, 0, 511), (LOGS, 0, 3 * (1 << 13) + 1),
                 (SOFTP, 0, G.SP_LO + (1 << 11))]
        extra += [(self.eps_tag[k], 0, 2 * EPS_LU) for k in self.sites]
        extra += [(self.silu_tag[v], 0, (1 << 17) + 1) for v in self.silu]
        self.layout = tb.Layout(sizes={tb.SILU: 0, tb.EXP: 0, tb.RTEXP: 0}, extra=extra, log_rows=LOG_ROWS, dyn0=GLM_DYN0)

    def use(self):
        tb.set_layout(self.layout)

    def values(self, device="cuda", theta=0):
        """tag -> value columns (v0, v1, ...)."""
        M = self.M
        dev = device
        ar = lambda a, b: torch.arange(a, b, device=dev)
        V = {}
        V[tb.STAR8] = [ar(0, 255)]
        V[tb.STAR9] = [ar(0, 361)]
        e = ar(0, 31 + tb.POW_OFF)
        V[tb.POW] = [e, torch.tensor([tb.p2(int(x) - tb.POW_OFF) for x in e], device=dev)]
        rows = torch.tensor([tb.sr_row(k) for k in range(tb.SR_KMIN, tb.SR_KMAX + 1)], device=dev)
        V[tb.SR] = [rows[:, i] for i in range(6)]
        rows = torch.tensor([tb.sra_row(k) for k in range(tb.SR_KMIN, tb.SR_KMAX + 1)], device=dev)
        V[tb.SRA] = [rows[:, i] for i in range(4)]
        rows = torch.tensor([tb.npow_row(E) for E in range(-15, 16)], device=dev)
        V[tb.NPOW] = [rows[:, i] for i in range(6)]
        d = torch.arange(tb.RSQ_LO, 1 << 16, dtype=torch.int64)
        C2 = (127 << 15) ** 2
        V[tb.RSQ] = [(d - tb.RSQ_LO).to(dev), torch.tensor([math.isqrt(C2 // int(x)) for x in d], device=dev)]
        dd = ar(1 << 15, 1 << 16)
        V[tb.RECIP] = [dd - (1 << 15), tb.RECIP_NUM // dd]
        if theta:
            from . import model as mdl
            V[tb.EXPT] = [ar(0, 1 << 24), mdl.samp_table(theta).to(dev)]
        else:
            V[tb.EXPT] = [ar(0, 1 << 24), torch.zeros(1 << 24, dtype=torch.int64, device=dev)]
        l = ar(-G.HC_B, G.HC_B + 1)
        lz = ar(-G.KZ_B, G.KZ_B + 1)
        V[HSIG] = [l + G.HC_B, G.tab_sig(dev, 14)]
        V[CEXP] = [ar(0, 2 * G.HC_B + 1), G.tab_cexp(dev)]
        V[LAM] = [lz + G.KZ_B, G.tab_lam(dev, M.cfg.gate_lb)]
        V[SIG8] = [lz + G.KZ_B, G.tab_sig(dev, 8)]
        V[SIG13] = [lz + G.KZ_B, G.tab_sig(dev, 13)]
        V[SILUG] = [ar(0, (1 << 15) + 1), G.tab_silu_gate(dev)]
        nx = 2 * G.QD_X + 1
        Dl = torch.arange(-G.QD_D, 1, device=dev).repeat_interleave(nx)
        X = torch.arange(-G.QD_X, G.QD_X + 1, device=dev).repeat(G.QD_D + 1)
        V[QD] = [(Dl + G.QD_D) * nx + X + G.QD_X, Dl, X, G.tab_qd(dev).reshape(-1)]
        V[DEC] = [ar(0, (1 << 20) + 1), G.tab_dec(dev)]
        g = torch.arange(0, (1 << 13) + 1, device=dev).repeat_interleave(nx)
        X = torch.arange(-G.QD_X, G.QD_X + 1, device=dev).repeat((1 << 13) + 1)
        V[MUL8] = [g * nx + X + G.QD_X, g, X, G.mul8(g, X)]
        # a model without MLA layers never sets the attention exponent; no lookup reads EXPA then
        V[EXPA] = [ar(0, 1 << 24), G.tab_exp(dev, getattr(M, "E_attn", 0), getattr(M, "attn_scale", 1.0))]
        rs = G.tab_rsig(dev)
        V[RSIG] = [ar(0, (1 << 16) + 1), rs[:, 0], rs[:, 1]]
        dlt = ar(1 << 14, 1 << 16)
        V[UNIT181] = [dlt - (1 << 14), G.unit_table(G.L2C, dev, G.QK_MB)[dlt]]
        V[UNIT126] = [dlt - (1 << 14), G.unit_table(126.5, dev, G.NU_MB)[dlt]]
        V[STAR12] = [ar(0, 4095)]
        V[STAR15] = [ar(0, 32767)]
        V[STAR14] = [ar(0, 16383)]
        V[STAR10] = [ar(0, 1023)]
        V[STAR9W] = [ar(0, 511)]
        V[LOGS] = [ar(0, 3 * (1 << 13) + 1), G.tab_logs(dev)]
        V[SOFTP] = [ar(0, G.SP_LO + (1 << 11)), G.tab_softp(dev)]
        lu = ar(-EPS_LU, EPS_LU)
        for k, (n, eps) in self.sites.items():
            V[self.eps_tag[k]] = [lu + EPS_LU, G.eps_int(n, eps, lu)]
        for (eK, eY), tag in self.silu_tag.items():
            V[tag] = [ar(0, (1 << 17) + 1), G.tab_silu16(dev, eK, eY, B=G.U_B)]
        return V

    def columns(self, device="cuda", theta=0):
        self.use()
        return tb.build_columns(self.values(device, theta), device)
