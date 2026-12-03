"""Accuracy of F_O (glm_model.py) against the float model on real GLM-5.3-Flash weights (CPU or GPU).

usage: python scripts_glm_ppl.py S [f_h] [layers] [window]     (ZK_THREADS: CPU threads, default 96; ZK_DEV: device, default cpu)
Calibrates the static exponents on wikitext-2 window 0 and evaluates window `window` (default 1; S tokens each),
streaming the layers (one layer's weights in memory).  Prints the next-token NLL / perplexity of
both models, the top-1 agreement of their predictions and the residual cosine per layer."""
import os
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
    S = int(sys.argv[1])
    f_h = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    torch.set_num_threads(int(os.environ.get("ZK_THREADS", 96)))
    cfg = R.GLM53
    nl = int(sys.argv[3]) if len(sys.argv) > 3 else cfg.L
    dev = os.environ.get("ZK_DEV", "cpu")
    get = R.ckpt_get(R.Ckpt(device=dev))
    calib = wiki_tokens(S, 0).to(dev)
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    toks = wiki_tokens(S, w * S).to(dev)
    M = G.GModel(cfg)
    M.f_h = f_h
    Qr = G.rot(cfg.d, 1234, dev)
    M.Qr_seed = 1234
    emb = get("embed_tokens.weight").float()
    M.emb = torch.round((emb @ Qr) * (1 << f_h)).clamp(G.AMIN, G.AMAX).to(torch.int32)
    del emb
    sq = cfg.d ** 0.5 / 127.0
    Xc = G.embed(M, calib)
    Xi = G.embed(M, toks)
    Xf = R.embed(cfg, get, toks)
    Qd = Qr.double()
    t0 = time.time()
    for l in range(nl):
        Ly = G.build_layer(M, get, l, Qr, dev, sq)
        M.cal.on = True
        Xc = G.layer_forward(M, Ly, Xc)
        M.cal.on = False
        Xi = G.layer_forward(M, Ly, Xi)
        Xf = R.layer(cfg, get, l, Xf)
        Xd = (Xi.double() / 2 ** f_h) @ Qd.T
        print(f"layer {l}: X cos {cs(Xd, Xf):.5f} (tokens 1.. {cs(Xd[1:], Xf[1:]):.5f}) max|X| {Xi.abs().max().item() / 2 ** f_h:.2f}"
              f"  {time.time() - t0:.0f}s", flush=True)
        del Ly
    gF = get("norm.weight").float()
    Wlm = G._lin(get, "lm_head.weight", Qr, gF, dev, sq)
    M.Wlm, e_ = G.qcols(Wlm, per_tensor=True)
    M.eWlm = int(e_[0])
    M.Kz = -8 - M.eWlm
    zi = G.head(M, Xi).double() / 256
    zf = R.head(cfg, get, Xf).double()
    ce = torch.nn.functional.cross_entropy
    ni, nf = ce(zi[:-1], toks[1:]).item(), ce(zf[:-1], toks[1:]).item()
    agree = (zi.argmax(1) == zf.argmax(1)).double().mean().item()
    print(f"S={S} window={w} layers={nl}: float nll {nf:.4f} (ppl {torch.tensor(nf).exp():.3f}), "
          f"F_O nll {ni:.4f} (ppl {torch.tensor(ni).exp():.3f}), top-1 agreement {agree:.4f}, "
          f"logit cos {cs(zi - zi.mean(1, keepdim=True), zf - zf.mean(1, keepdim=True)):.4f}")


if __name__ == "__main__":
    main()
