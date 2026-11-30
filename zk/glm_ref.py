"""Float reference of the GLM-5.3-Flash text model (glm5_next), and its checkpoint reader.

This is the yardstick the integer function F_O (glm_model.py) is measured against: an fp32
transcription of transformers' modeling_glm5_next.py (5.19) with the per-token KDA
recurrence, no fp8 activation quantization and no bf16 casts.

Architecture (per layer l, residual = 4 streams X (S, 4, d)):
  attn sub-block: (post, comb, x) = HC(X); y = mixer(RMSNorm(x)); X = post (x) y + comb^T X
  ffn  sub-block: same with the MLP / MoE
  mixer: KDA (gated delta rule, channel-wise decay) for l % 4 != 3, else MLA (no RoPE) with
  a k-pool indexer selecting 512 pools of 4 tokens (plus the incomplete tail pool)
  MLP: dense SwiGLU (clamped at 10) for l < 3, else MoE: 288 experts, top-8 by sigmoid +
  bias, 1 shared expert
  head: RMSNorm(mean of the streams) @ lm_head
"""
import json
import math
import os
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F

CKPT = os.environ.get("SABLE_GLM_REF_MODEL", "models/GLM-5.3-Flash")     # the GLM checkpoint directory
PRE = "model.language_model."


@dataclass
class GlmCfg:
    L: int = 45
    d: int = 4096
    hc: int = 4
    V: int = 154880
    eps: float = 1e-5
    sinkhorn: int = 20
    # KDA
    kh: int = 64
    kd: int = 128
    conv: int = 4
    gate_lb: float = -5.0
    # MLA
    nh: int = 64
    q_lora: int = 1536
    kv_lora: int = 512
    qk: int = 256
    vd: int = 256
    # indexer
    ih: int = 32
    ihd: int = 128
    topk: int = 2048
    kpool: int = 4
    # MLP / MoE
    dff: int = 12288
    n_dense: int = 3
    E: int = 288
    topk_e: int = 8
    de: int = 2048
    n_shared: int = 1
    rscale: float = 2.5
    swiglu: float = 10.0
    attn_every: int = 4          # layer l is MLA iff l % attn_every == attn_every - 1

    def is_mla(self, l):
        return l % self.attn_every == self.attn_every - 1

    def is_moe(self, l):
        return l >= self.n_dense


GLM53 = GlmCfg()


# =================================================================== checkpoint
class Ckpt:
    """Reads (and dequantizes) tensors of a safetensors checkpoint: name -> float32 tensor.
    FP8 e4m3 weights carry weight_scale_inv over 128 x 128 blocks."""

    def __init__(self, path=CKPT, device="cpu"):
        from safetensors import safe_open
        self.path, self.device = path, device
        self.map = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self._open = {}
        self._so = safe_open

    def _f(self, fn):
        if fn not in self._open:
            if len(self._open) > 8:
                self._open.pop(next(iter(self._open)))
            self._open[fn] = self._so(os.path.join(self.path, fn), "pt", device=self.device)
        return self._open[fn]

    def has(self, name):
        return name in self.map

    def raw(self, name):
        return self._f(self.map[name]).get_tensor(name)

    def get(self, name):
        t = self.raw(name)
        if t.dtype == torch.float8_e4m3fn:
            s = self.raw(name + "_scale_inv").float()
            o, i = t.shape
            w = t.float()
            w = (w.reshape(s.shape[0], 128, s.shape[1], 128) * s[:, None, :, None]).reshape(o, i) \
                if o % 128 == 0 and i % 128 == 0 else \
                w * s.repeat_interleave(128, 0)[:o].repeat_interleave(128, 1)[:, :i]
            return w
        return t.float()


def ckpt_get(ck, prefix=PRE):
    """name (without the language-model prefix, lm_head as is) -> float32 tensor."""
    def get(name):
        return ck.get(name if name == "lm_head.weight" else prefix + name)
    return get


def random_get(cfg, seed=0, device="cuda"):
    """Random weights with the checkpoint's names and shapes (tests)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = {}

    def r(*shape, s=0.05):
        return (torch.randn(*shape, generator=g) * s).to(device)
    d, n = cfg.d, cfg.hc
    W["embed_tokens.weight"] = r(cfg.V, d, s=0.05)
    W["norm.weight"] = 1 + r(d, s=0.1)
    W["lm_head.weight"] = r(cfg.V, d)
    w = cfg.kh * cfg.kd
    for l in range(cfg.L):
        p = f"layers.{l}."
        for s_ in ("attn", "ffn"):
            W[p + f"hc_{s_}_fn"] = r((2 + n) * n, n * d, s=0.02)
            base = torch.zeros((2 + n) * n)
            base[2 * n:] = (torch.eye(n) * 8 - 8).reshape(-1) + torch.randn(n * n, generator=g) * 0.5
            base[:2 * n] = torch.randn(2 * n, generator=g)
            W[p + f"hc_{s_}_base"] = base.to(device)
            W[p + f"hc_{s_}_scale"] = (0.05 + 0.05 * torch.rand(3, generator=g)).to(device)
        W[p + "input_layernorm.weight"] = 1 + r(d, s=0.1)
        W[p + "post_attention_layernorm.weight"] = 1 + r(d, s=0.1)
        a = p + "self_attn."
        if cfg.is_mla(l):
            W[a + "q_a_proj.weight"] = r(cfg.q_lora, d)
            W[a + "q_a_layernorm.weight"] = 1 + r(cfg.q_lora, s=0.1)
            W[a + "q_b_proj.weight"] = r(cfg.nh * cfg.qk, cfg.q_lora, s=0.2)
            W[a + "kv_a_proj_with_mqa.weight"] = r(cfg.kv_lora, d)
            W[a + "kv_a_layernorm.weight"] = 1 + r(cfg.kv_lora, s=0.1)
            W[a + "kv_b_proj.weight"] = r(cfg.nh * (cfg.qk + cfg.vd), cfg.kv_lora, s=0.2)
            W[a + "o_proj.weight"] = r(d, cfg.nh * cfg.vd)
            x = a + "indexer."
            W[x + "wq_b.weight"] = r(cfg.ih * cfg.ihd, cfg.q_lora, s=0.2)
            W[x + "wk.weight"] = r(cfg.ihd, d)
            W[x + "k_norm.weight"] = 1 + r(cfg.ihd, s=0.1)
            W[x + "k_norm.bias"] = r(cfg.ihd, s=0.1)
            W[x + "weights_proj.weight"] = r(cfg.ih, d)
            W[x + "index_kpool_compress_gate"] = r(cfg.ihd, d)
            W[x + "index_kpool_compress_ape"] = r(cfg.kpool, cfg.ihd, s=0.5)
        else:
            for nm in ("q", "k", "v"):
                W[a + f"{nm}_proj.weight"] = r(w, d)
                W[a + f"{nm}_conv1d.weight"] = r(w, 1, cfg.conv, s=0.4)
            W[a + "f_a_proj.weight"] = r(cfg.kd, d)
            W[a + "f_b_proj.weight"] = r(w, cfg.kd, s=0.2)
            W[a + "dt_bias"] = r(w, s=1.0)
            W[a + "A_log"] = r(cfg.kh, s=0.5)
            W[a + "b_proj.weight"] = r(cfg.kh, d)
            W[a + "g_a_proj.weight"] = r(cfg.kd, d)
            W[a + "g_b_proj.weight"] = r(w, cfg.kd, s=0.2)
            W[a + "o_norm.weight"] = 1 + r(cfg.kd, s=0.1)
            W[a + "o_proj.weight"] = r(d, w)
        m = p + "mlp."
        if cfg.is_moe(l):
            W[m + "gate.weight"] = r(cfg.E, d)
            W[m + "gate.e_score_correction_bias"] = r(cfg.E, s=0.05)
            for e in range(cfg.E):
                for nm, sh in (("gate_proj", (cfg.de, d)), ("up_proj", (cfg.de, d)), ("down_proj", (d, cfg.de))):
                    W[m + f"experts.{e}.{nm}.weight"] = r(*sh)
            for nm, sh in (("gate_proj", (cfg.de, d)), ("up_proj", (cfg.de, d)), ("down_proj", (d, cfg.de))):
                W[m + f"shared_experts.{nm}.weight"] = r(*sh)
        else:
            for nm, sh in (("gate_proj", (cfg.dff, d)), ("up_proj", (cfg.dff, d)), ("down_proj", (d, cfg.dff))):
                W[m + f"{nm}.weight"] = r(*sh)
    return lambda name: W[name]


def tiny_cfg(L=4, d=256, V=1024):
    """A small GLM-5.3-Flash-shaped config: KDA, KDA, MoE layers; layer 3 is MLA."""
    return GlmCfg(L=L, d=d, V=V, kh=2, kd=128, nh=2, q_lora=128, kv_lora=128, qk=64, vd=64,
                  ih=2, ihd=64, topk=32, kpool=4, dff=384, n_dense=1, E=8, topk_e=2, de=128)


# =================================================================== reference forward
def rms(x, w=None, eps=1e-5):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def hc_pre(cfg, X, fn, base, scale):
    """mHC: (post (S, n), comb (S, n, n) [i = source, j = target], collapsed x (S, d))."""
    S, n, d = X.shape
    flat = rms(X.reshape(S, n * d), eps=cfg.eps)
    mix = flat @ fn.T
    pre_w, post_w, comb_w = mix.split([n, n, n * n], dim=-1)
    pre = torch.sigmoid(pre_w * scale[0] + base[:n]) + 1e-6
    post = 2 * torch.sigmoid(post_w * scale[1] + base[n:2 * n])
    comb = torch.softmax(comb_w.view(S, n, n) * scale[2] + base[2 * n:].view(n, n), dim=-1) + 1e-6
    comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
    for _ in range(cfg.sinkhorn - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
    x = (pre.unsqueeze(-1) * X).sum(dim=1)
    return post, comb, x


def hc_post(X, post, comb, y):
    return post.unsqueeze(-1) * y.unsqueeze(1) + torch.einsum("sij,sid->sjd", comb, X)


def swiglu(cfg, x, Wg, Wu, Wd):
    g = (x @ Wg.T).clamp(max=cfg.swiglu)
    u = (x @ Wu.T).clamp(-cfg.swiglu, cfg.swiglu)
    return (F.silu(g) * u) @ Wd.T


def causal_conv(x, w):
    """x (S, C), w (C, 1, K): out[t] = sum_j w[:, j] x[t - K + 1 + j]."""
    K = w.shape[-1]
    xp = F.pad(x.T.unsqueeze(0), (K - 1, 0))
    return F.conv1d(xp, w, groups=x.shape[1])[0].T


def l2n(x, eps=1e-6):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


def kda_recurrent(q, k, v, g, beta):
    """q, k, v (S, H, D) with q, k L2-normalized; g (S, H, D) log-decay; beta (S, H)."""
    S, H, D = q.shape
    q = q * D ** -0.5
    st = torch.zeros(H, D, v.shape[-1], dtype=q.dtype, device=q.device)
    out = torch.empty(S, H, v.shape[-1], dtype=q.dtype, device=q.device)
    for t in range(S):
        st = st * g[t].exp().unsqueeze(-1)
        kv = (st * k[t].unsqueeze(-1)).sum(1)
        dl = (v[t] - kv) * beta[t].unsqueeze(-1)
        st = st + k[t].unsqueeze(-1) * dl.unsqueeze(1)
        out[t] = (st * q[t].unsqueeze(-1)).sum(1)
    return out


def kda_layer(cfg, get, p, x):
    S = x.shape[0]
    H, D = cfg.kh, cfg.kd
    a = p + "self_attn."
    q = F.silu(causal_conv(x @ get(a + "q_proj.weight").T, get(a + "q_conv1d.weight")))
    k = F.silu(causal_conv(x @ get(a + "k_proj.weight").T, get(a + "k_conv1d.weight")))
    v = F.silu(causal_conv(x @ get(a + "v_proj.weight").T, get(a + "v_conv1d.weight")))
    f = (x @ get(a + "f_a_proj.weight").T) @ get(a + "f_b_proj.weight").T + get(a + "dt_bias")
    g = cfg.gate_lb * torch.sigmoid(torch.exp(get(a + "A_log")).view(1, H, 1) * f.view(S, H, D))
    beta = torch.sigmoid(x @ get(a + "b_proj.weight").T)
    o = kda_recurrent(l2n(q.view(S, H, D)), l2n(k.view(S, H, D)), v.view(S, H, D), g, beta)
    gate = (x @ get(a + "g_a_proj.weight").T) @ get(a + "g_b_proj.weight").T
    o = rms(o, get(a + "o_norm.weight"), cfg.eps) * torch.sigmoid(gate.view(S, H, D))
    return o.reshape(S, H * D) @ get(a + "o_proj.weight").T


def pool_select(cfg, S):
    """Public structure of the k-pool selection: number of complete pools visible to query t
    is floor((t + 1) / kpool); the tail is the last (t + 1) % kpool tokens."""
    t = torch.arange(S)
    return (t + 1) // cfg.kpool, (t + 1) % cfg.kpool


# diagnostics: a list collects each MLA call's selected pools (T, npool) bool when set; SEL_OVERRIDE: a list
# whose next entry replaces the call's selection (the float model with another model's choice)
SEL_LOG = None
SEL_OVERRIDE = None


def indexer(cfg, get, p, x, qr):
    """Selected key mask (S, S) of one MLA layer (top-512 pools by index score + tail)."""
    S = x.shape[0]
    xx = p + "self_attn.indexer."
    P_, ih, dh = cfg.kpool, cfg.ih, cfg.ihd
    q = (qr @ get(xx + "wq_b.weight").T).view(S, ih, dh)
    k = F.layer_norm(x @ get(xx + "wk.weight").T, (dh,), get(xx + "k_norm.weight"), get(xx + "k_norm.bias"), 1e-6)
    gs = x @ get(xx + "index_kpool_compress_gate").T
    npool = S // P_
    kk = k[:npool * P_].view(npool, P_, dh)
    lg = gs[:npool * P_].view(npool, P_, dh) + get(xx + "index_kpool_compress_ape").unsqueeze(0)
    pk = (torch.softmax(lg, dim=1) * kk).sum(1)                        # (npool, dh)
    sc = F.relu(torch.einsum("shc,pc->shp", q, pk) * dh ** -0.5)
    w = (x @ get(xx + "weights_proj.weight").T) * ih ** -0.5
    I = torch.einsum("sh,shp->sp", w, sc)
    nvis, tail = pool_select(cfg, S)
    nvis, tail = nvis.to(x.device), tail.to(x.device)
    valid = torch.arange(npool, device=x.device).unsqueeze(0) < nvis.unsqueeze(1)
    I = I.masked_fill(~valid, float("-inf"))
    kp = min(cfg.topk // P_, npool)
    sel = torch.zeros(S, npool, dtype=torch.bool, device=x.device)
    if kp > 0:
        idx = I.topk(kp, dim=-1).indices
        sel.scatter_(1, idx, True)
        sel &= valid
    if SEL_OVERRIDE:
        sel = SEL_OVERRIDE.pop(0).to(sel.device) & valid
    if SEL_LOG is not None:
        SEL_LOG.append(sel.cpu())
    mask = sel.repeat_interleave(P_, dim=1)
    if mask.shape[1] < S:
        mask = torch.cat([mask, torch.zeros(S, S - mask.shape[1], dtype=torch.bool, device=x.device)], dim=1)
    t = torch.arange(S, device=x.device)
    tail_tok = (t.unsqueeze(1) - torch.arange(P_ - 1, device=x.device).unsqueeze(0))     # t, t-1, t-2
    tail_ok = torch.arange(P_ - 1, device=x.device).unsqueeze(0) < tail.unsqueeze(1)
    mask[t.unsqueeze(1).expand_as(tail_tok)[tail_ok], tail_tok[tail_ok]] = True
    return mask, I


def mla_layer(cfg, get, p, x):
    S = x.shape[0]
    a = p + "self_attn."
    nh, qk, vd = cfg.nh, cfg.qk, cfg.vd
    qr = rms(x @ get(a + "q_a_proj.weight").T, get(a + "q_a_layernorm.weight"), cfg.eps)
    Q = (qr @ get(a + "q_b_proj.weight").T).view(S, nh, qk)
    c = rms(x @ get(a + "kv_a_proj_with_mqa.weight").T, get(a + "kv_a_layernorm.weight"), cfg.eps)
    kv = (c @ get(a + "kv_b_proj.weight").T).view(S, nh, qk + vd)
    K, Vv = kv[..., :qk], kv[..., qk:]
    mask, _ = indexer(cfg, get, p, x, qr)
    sc = torch.einsum("shc,jhc->hsj", Q, K) * qk ** -0.5
    sc = sc.masked_fill(~mask.unsqueeze(0), float("-inf"))
    o = torch.einsum("hsj,jhc->shc", torch.softmax(sc, dim=-1), Vv)
    return o.reshape(S, nh * vd) @ get(a + "o_proj.weight").T


def moe(cfg, get, p, x):
    m = p + "mlp."
    logits = x @ get(m + "gate.weight").T
    s = torch.sigmoid(logits)
    idx = torch.topk(s + get(m + "gate.e_score_correction_bias"), cfg.topk_e, dim=-1).indices
    w = s.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * cfg.rscale
    out = swiglu(cfg, x, get(m + "shared_experts.gate_proj.weight"), get(m + "shared_experts.up_proj.weight"),
                 get(m + "shared_experts.down_proj.weight"))
    for e in torch.unique(idx).tolist():
        rows, slot = torch.where(idx == e)
        y = swiglu(cfg, x[rows], get(m + f"experts.{e}.gate_proj.weight"), get(m + f"experts.{e}.up_proj.weight"),
                   get(m + f"experts.{e}.down_proj.weight"))
        out.index_add_(0, rows, y * w[rows, slot].unsqueeze(-1))
    return out, idx


def layer(cfg, get, l, X):
    p = f"layers.{l}."
    post, comb, x = hc_pre(cfg, X, get(p + "hc_attn_fn"), get(p + "hc_attn_base"), get(p + "hc_attn_scale"))
    x = rms(x, get(p + "input_layernorm.weight"), cfg.eps)
    y = mla_layer(cfg, get, p, x) if cfg.is_mla(l) else kda_layer(cfg, get, p, x)
    X = hc_post(X, post, comb, y)
    post, comb, x = hc_pre(cfg, X, get(p + "hc_ffn_fn"), get(p + "hc_ffn_base"), get(p + "hc_ffn_scale"))
    x = rms(x, get(p + "post_attention_layernorm.weight"), cfg.eps)
    if cfg.is_moe(l):
        y, _ = moe(cfg, get, p, x)
    else:
        m = p + "mlp."
        y = swiglu(cfg, x, get(m + "gate_proj.weight"), get(m + "up_proj.weight"), get(m + "down_proj.weight"))
    return hc_post(X, post, comb, y)


def embed(cfg, get, tokens):
    h = get("embed_tokens.weight")[tokens.reshape(-1).to(get("norm.weight").device)]
    return h.unsqueeze(1).expand(-1, cfg.hc, -1).contiguous()


def head(cfg, get, X):
    return rms(X.mean(dim=1), get("norm.weight"), cfg.eps) @ get("lm_head.weight").T


@torch.no_grad()
def forward(cfg, get, tokens, layers=None):
    """tokens (S,) -> logits (S, V) of one sequence; layers: run only these (default all)."""
    X = embed(cfg, get, tokens)
    for l in (range(cfg.L) if layers is None else layers):
        X = layer(cfg, get, l, X)
    return head(cfg, get, X)
