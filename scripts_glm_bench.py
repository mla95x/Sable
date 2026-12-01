"""Prove (and optionally verify) GLM-5.3-Flash F_O with the GPU PCS (zk/glmproof.py).

usage: python scripts_glm_bench.py {tiny|real} L T ngen [verify]
tiny: the 4-layer random tiny model (L ignored).  real: the first L layers of the checkpoint
(layers 0-2 KDA + dense MLP, 3 MLA + MoE, 4.. KDA + MoE), or a comma-separated layer list such as
0,3 (those layers stacked directly), calibrated on wikitext window 0 and proved on window 1
(T tokens; the last ngen positions are the greedy targets).
ZK_DOMT=1 prints the slowest domains, ZK_SCLOG=1 the slowest sumchecks."""
import os
import sys
import time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from zk import glm_ref as R
from zk import glm_model as G
from zk import gtables as gt
from zk.glmproof import GLMProof
from zk.proto import Ctx
from zk.transcript import Transcript


def build(kind, L, T):
    L = str(L)
    layers = [int(x) for x in L.split(",") if x] if "," in L else list(range(int(L)))   # "3," = layer 3 alone
    if kind == "tiny":
        cfg = R.tiny_cfg()
        get = R.random_get(cfg, seed=0, device="cuda")
        toks = torch.randint(0, cfg.V, (T,), generator=torch.Generator().manual_seed(3))
        return G.quantize(cfg, get, toks.cuda(), dev="cuda", f_h=17), toks, 7
    from scripts_glm_ref import wiki_tokens
    cfg = R.GLM53
    get = R.ckpt_get(R.Ckpt())
    calib, toks = wiki_tokens(T, 0), wiki_tokens(T, T)
    M = G.quantize(cfg, get, calib.cuda(), dev="cuda", f_h=15, layers=layers, verbose=True, host=True)
    return M, toks, 10


def main():
    kind, L, T, ngen = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    do_verify = len(sys.argv) > 5 and sys.argv[5] == "verify"
    t0 = time.time()
    M, toks, cb = build(kind, L, T)
    toks = toks.cuda()
    print(f"quantize {time.time() - t0:.0f}s, {len(M.layers)} layers", flush=True)
    t0 = time.time()
    with torch.no_grad():
        z = G.forward(M, toks)
    targets = z[T - ngen:].argmax(dim=1)
    del z
    print(f"forward {time.time() - t0:.1f}s", flush=True)
    tg = gt.GTab(M)
    tg.use()
    stmt = b"glm-bench"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tr = Transcript(stmt, 4)
    ctx = Ctx("prove", tr, 4)
    pr = GLMProof(ctx, M, tg, toks, targets, cb=cb)
    pr.run()
    proof = tr.proof()
    tp = time.time() - t0
    print(f"{kind} L={len(M.layers)} T={T}: prove {tp:.1f}s ({T / tp:.1f} tok/s), proof {tr.total_bytes() / 2**20:.1f} MiB, "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print({k: round(v, 1) for k, v in sorted(pr.tm.t.items())}, flush=True)
    if os.environ.get("ZK_STEPT") == "1":
        from zk import glm as GL
        for k, v in sorted(GL.STEPT.items(), key=lambda kv: -kv[1])[:30]:
            print(f"  step {k:36s} {v:8.1f}s", flush=True)
    if os.environ.get("ZK_DOMT"):
        from zk import domain as dm
        for (k, what), v in sorted(dm.DOMT.items(), key=lambda kv: -kv[1])[:30]:
            print(f"  dom {k:28s} {what:6s} {v:8.2f}s", flush=True)
    if os.environ.get("ZK_SCLOG"):
        from zk import sumcheck as sc_
        for k, v in sorted(sc_.SCLOG.items(), key=lambda kv: -kv[1][2])[:30]:
            print(f"  sc {k:40s} calls {v[0]:6d} rounds {v[1]:7d} time {v[2]:7.2f}s", flush=True)
    if do_verify:
        t0 = time.time()
        trv = Transcript(stmt, 4, msgs=proof)
        ok = GLMProof(Ctx("verify", trv, 4), M, tg, toks, targets, cb=cb).run()
        print(f"verify {'ok' if ok else 'FAILED'} {time.time() - t0:.1f}s", flush=True)
        bad = targets.clone()
        bad[-1] = (bad[-1] + 1) % M.cfg.V
        try:
            GLMProof(Ctx("verify", Transcript(stmt, 4, msgs=proof), 4), M, tg, toks, bad, cb=cb).run()
        except Exception as e:        # noqa: BLE001
            print("tampered target rejected:", type(e).__name__, str(e)[:100], flush=True)
        else:
            raise SystemExit("tampered target accepted")


if __name__ == "__main__":
    main()
