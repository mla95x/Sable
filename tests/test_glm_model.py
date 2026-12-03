"""F_O of a tiny random GLM-5.3-Flash-shaped model against the float reference."""
import sys
import time
import torch
from zk import glm_ref as R
from zk import glm_model as G


def compare(zi, zf):
    zi = zi.double() / 256
    zf = zf.double()
    cos = torch.nn.functional.cosine_similarity(zi - zi.mean(1, keepdim=True), zf - zf.mean(1, keepdim=True), dim=1)
    top = (zi.argmax(1) == zf.argmax(1)).double().mean()
    return cos.mean().item(), cos.min().item(), top.item()


def main():
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    torch.set_num_threads(32)
    cfg = R.tiny_cfg()
    get = R.random_get(cfg, device=dev)
    g = torch.Generator().manual_seed(5)
    calib = torch.randint(0, cfg.V, (S,), generator=g)
    t0 = time.time()
    M = G.quantize(cfg, get, calib, dev=dev, verbose=True)
    print(f"quantize {time.time() - t0:.1f}s E_attn={M.E_attn}")
    toks = torch.randint(0, cfg.V, (S,), generator=g)
    zf = R.forward(cfg, get, toks.to(dev))
    t0 = time.time()
    zi = G.forward(M, toks.to(dev))
    print(f"forward {time.time() - t0:.1f}s")
    cm, cmin, top = compare(zi, zf)
    print("logits cos mean %.4f min %.4f top1 %.3f" % (cm, cmin, top))
    # a regression floor, not a fidelity target: on this random tiny model the MLA indexer's integer
    # scores pick other top-k pools than the float ones on most rows (cos ~0.63, top-1 ~16%)
    assert cm >= 0.5, f"logit cosine {cm:.3f} below the floor 0.5"


if __name__ == "__main__":
    main()
