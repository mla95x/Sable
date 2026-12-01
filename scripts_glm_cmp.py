"""Integer F_O vs the float reference, sub-block by sub-block, on real GLM-5.3-Flash weights.

usage: python scripts_glm_cmp.py L S [f_h]
Quantizes layers 0..L-1 (calibrating on the same wikitext window) and prints the cosine of
every sub-block output and of the residual streams, starting each sub-block from the
float model's own input (so errors do not compound) and also end-to-end."""
import sys
import time
import torch
from zk import glm_ref as R
from zk import glm_model as G
from scripts_glm_ref import wiki_tokens


def cs(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm())).item()


def main():
    L, S = int(sys.argv[1]), int(sys.argv[2])
    f_h = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    torch.set_num_threads(96)
    cfg = R.GLM53
    get = R.ckpt_get(R.Ckpt())
    toks = wiki_tokens(S)
    t0 = time.time()
    M = G.quantize(cfg, get, toks, f_h=f_h, layers=range(L), verbose=True)
    print(f"quantize {time.time() - t0:.0f}s", flush=True)
    Qr = G.rot(cfg.d, M.Qr_seed).double()
    deq = lambda X: (X.double() / 2 ** f_h) @ Qr.T
    enq = lambda Xf: torch.round((Xf.double() @ Qr) * 2 ** f_h).clamp(G.AMIN, G.AMAX).to(torch.int64)
    Xf = R.embed(cfg, get, toks)
    Xi = G.embed(M, toks)
    for l, Ly in enumerate(M.layers):
        p = f"layers.{l}."
        for sub in (0, 1):
            nm = ("attn", "ffn")[sub]
            post, comb, x = R.hc_pre(cfg, Xf, get(p + f"hc_{nm}_fn"), get(p + f"hc_{nm}_base"), get(p + f"hc_{nm}_scale"))
            # integer from the float input (local error) and from its own input (end-to-end)
            loc = G.hc_pre(M, Ly.hc[sub], enq(Xf))
            e2e = G.hc_pre(M, Ly.hc[sub], Xi)
            gn = get(p + ("input_layernorm.weight" if sub == 0 else "post_attention_layernorm.weight"))
            xn = R.rms(x, gn, cfg.eps)
            if sub == 0:
                y = R.mla_layer(cfg, get, p, xn) if cfg.is_mla(l) else R.kda_layer(cfg, get, p, xn)
                fi = (lambda qp, Eh: G.mla(M, Ly, qp, Eh)) if Ly.mla else (lambda qp, Eh: G.kda(M, Ly, qp, Eh))
            else:
                if cfg.is_moe(l):
                    y, _ = R.moe(cfg, get, p, xn)
                else:
                    m = p + "mlp."
                    y = R.swiglu(cfg, xn, get(m + "gate_proj.weight"), get(m + "up_proj.weight"), get(m + "down_proj.weight"))
                fi = (lambda qp, Eh: G.moe(M, Ly, qp, Eh)) if Ly.moe else (lambda qp, Eh: G.mlp(M, Ly, qp, Eh))
            yl = fi(*G.rmsnorm_in(M, loc[2]))
            ye = fi(*G.rmsnorm_in(M, e2e[2]))
            Xf = R.hc_post(Xf, post, comb, y)
            Xi = G.hc_post(e2e[0], e2e[1], Xi, ye)
            print(f"{l}.{nm}: comb {cs(loc[1] / 2**13, comb):.6f} x {cs(deq(loc[2]), x):.6f} "
                  f"y local {cs(deq(yl), y):.5f} e2e {cs(deq(ye), y):.5f} | X e2e {cs(deq(Xi), Xf):.6f}  "
                  f"|y| {y.abs().max().item():.3f}", flush=True)


if __name__ == "__main__":
    main()
