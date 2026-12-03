"""End-to-end proof of a tiny GLM-5.3-Flash-shaped model (KDA + MLA layers, dense MLP + MoE, mHC,
greedy head): prove, verify, every routed claim checked against the committed data and every lookup
tuple against the GLM table (testctx), plus a tampered target.

usage: python -m tests.test_glm_full [T] [ngen]"""
import sys
import time
import torch
from zk import glm_ref as R
from zk import glm_model as G
from zk import gtables as gt
from zk import tables as tb
from zk.glmproof import GLMProof
from zk.transcript import Transcript
from zk.testctx import MemStore, TCtx, host_columns


def setup(T, seed=0):
    cfg = R.tiny_cfg()
    get = R.random_get(cfg, seed=seed, device="cuda")
    toks = torch.randint(0, cfg.V, (T,), generator=torch.Generator().manual_seed(3))
    M = G.quantize(cfg, get, toks, dev="cuda", f_h=17)
    tg = gt.GTab(M)
    tg.use()
    t0 = time.time()
    tcols = host_columns(tb.build_columns(tg.values("cpu"), "cpu"))
    print(f"table {time.time() - t0:.0f}s", flush=True)
    return M, toks, tg, tcols


def run(T=256, ngen=8, cb=7):
    M, toks, tg, tcols = setup(T)
    z = G.forward(M, toks.cuda())
    targets = z[T - ngen:].argmax(dim=1)
    store = MemStore()

    def go(mode, tr, tg_):
        ctx = TCtx(mode, tr, store, tcols=tcols if mode == "prove" else None, layout=tg.layout)
        pr = GLMProof(ctx, M, tg, toks, tg_, cb=cb)
        pr.run()
        unused = {k: len(v) for k, v in ctx.virt.items() if v}
        left = [k for k, v in ctx.claims.items() if v] + [k for k, v in ctx.wclaims.items() if v]
        if unused or left:
            raise ValueError(f"dangling claims: virtual {unused}, unopened {left}")
        return ctx, pr
    t0 = time.time()
    trp = Transcript(b"glm-full", 4)
    cp, pp = go("prove", trp, targets)
    tp = time.time() - t0
    trv = Transcript(b"glm-full", 4, msgs=trp.proof())
    go("verify", trv, targets)
    print(f"T={T}: prove {tp:.1f}s verify {time.time() - t0 - tp:.1f}s, domains tuple-checked {cp.checked}, "
          f"claims checked {store.nclaims}, {trp.total_bytes() / 2**20:.1f} MiB")
    print({k: round(v, 1) for k, v in sorted(pp.tm.t.items())})
    bad = targets.clone()
    bad[-1] = (bad[-1] + 1) % M.cfg.V
    try:
        go("verify", Transcript(b"glm-full", 4, msgs=trp.proof()), bad)
    except Exception as e:        # noqa: BLE001
        print("tampered target rejected:", type(e).__name__, str(e)[:100])
    else:
        raise SystemExit("tampered target accepted")


if __name__ == "__main__":
    run(*(int(x) for x in sys.argv[1:]))
