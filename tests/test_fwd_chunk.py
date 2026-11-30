"""The chunked forward pass (ZK_FWD_CHUNK; glm_model's KDA / MLA caches, glmdist.fwd_pipeline) against the
whole-sequence forward pass, bit for bit, on the CPU.

1. The tiny quantized GLM (glm_ref.tiny_cfg: KDA + dense MLP, KDA + MoE x 2, MLA + MoE): every layer's output
   and the greedy targets for chunks of 128, 256 and 384 rows (last chunk not a multiple of 128) and uneven
   chunk lists, B = 1 and B = 2; the MLA attention sparse, dense, and both asserted equal (ZK_MLA_CHECK).
2. glm_model.kda_vec (the GPU's recurrence for multiples of 128 rows) carried across chunks from a state,
   alone and mixed with the kda_chunks loop (a partial last chunk), against one call on the whole sequence.
3. Controls: a chunk boundary off the 128-row grid is rejected (KDA), one off the pool grid at an MLA layer is
   rejected, and chunks run without the state hand-off (fresh caches) differ from the whole pass.
4. glmdist.fwd_pipeline with Rank.forward_chunk on CPU ranks behind a fake pool (threads, random delays):
   tasks respect their dependencies, a rank runs one task at a time, ranks overlap, the output equals the
   whole pass, every run's x_in[a] equals the whole pass's input of layer a, and the commit events are set.
5. (argument "real") real layer shapes (d = 4096, KDA 64 x 128, MLA 64 heads, 512 latent, dense MLP 12288;
   top-k 128 so that the sparse attention also runs at small T) on 3 KDA layers and 1 MLA layer.

usage: CUDA_VISIBLE_DEVICES= python -m tests.test_fwd_chunk [real]"""
import dataclasses
import os
import random
import sys
import threading
import time
import torch
from zk import glm_model as G
from zk import glm_ref as R
from zk import glmdist as D


def bounds_of(S, Tc):
    return [(c0, min(S, c0 + Tc)) for c0 in range(0, S, Tc)]


def whole(M, layers, X, B, S):
    """Every layer's output, the whole-sequence pass (glmdist Rank.forward)."""
    outs = []
    for Ly in layers:
        X = G.layer_forward_b(M, Ly, X, S)
        outs.append(X)
    return outs


def chunked(M, layers, X, B, S, bounds, fresh=False):
    """Every layer's output, chunk by chunk with per-layer caches (Rank.forward_chunk's order)."""
    sh = tuple(X.shape[1:])
    caches = [[{} for _ in range(B)] for _ in layers]
    outs = [torch.empty_like(X) for _ in layers]
    for c0, c1 in bounds:
        n = c1 - c0
        Xc = X.view(B, S, *sh)[:, c0:c1].reshape(B * n, *sh)
        for k, Ly in enumerate(layers):
            Xc = G.layer_forward_b(M, Ly, Xc, n, [{} for _ in range(B)] if fresh else caches[k])
            outs[k].view(B, S, *sh)[:, c0:c1] = Xc.view(B, n, *sh)
    return outs


def targets(M, X, B, S, ngen):
    Xs = X.view(B, S, *X.shape[1:])[:, S - ngen:].reshape(B * ngen, *X.shape[1:])
    return G.head(M, Xs).argmax(dim=1)


def check(M, layers, toks, B, S, cases, where, ngen=8):
    X = G.embed(M, toks.reshape(-1))
    t = time.time()
    ref = whole(M, layers, X, B, S)
    tref = targets(M, ref[-1], B, S, ngen) if hasattr(M, "Wlm") else None
    tw = time.time() - t
    for name, bnd in cases:
        t = time.time()
        got = chunked(M, layers, X, B, S, bnd)
        for k, (a, b) in enumerate(zip(ref, got)):
            assert torch.equal(a, b), f"{where} {name}: layer {layers[k].l} differs"
        if tref is not None:
            assert torch.equal(tref, targets(M, got[-1], B, S, ngen)), f"{where} {name}: targets differ"
        print(f"  {where} B={B} S={S} {name} ({len(bnd)} chunks, last {bnd[-1][1] - bnd[-1][0]} rows): every layer "
              f"and the targets identical [{time.time() - t:.1f} s; whole {tw:.1f} s]", flush=True)
    return X, ref


def grid_cases(S, extra=()):
    cs = [(f"chunk {Tc}", bounds_of(S, Tc)) for Tc in (128, 256, 384)]
    for e in extra:
        cs.append(("chunks " + "/".join(str(b - a) for a, b in e), e))
    return cs


def expect_raise(fn, text, where):
    try:
        fn()
    except AssertionError as e:
        assert text in str(e), (where, str(e))
        print(f"  control {where}: rejected ({e})")
        return
    raise AssertionError(f"control {where}: not rejected")


def controls(M, layers, toks, S, where):
    X = G.embed(M, toks.reshape(-1))
    expect_raise(lambda: chunked(M, layers, X, 1, S, [(0, 100), (100, S)]), "off the 128-row", f"{where} 100-row chunk")
    expect_raise(lambda: chunked(M, layers, X, 1, S, [(0, 200), (200, S)]), "off the 128-row", f"{where} 200-row chunk")
    mla = [Ly for Ly in layers if Ly.mla]
    if mla:
        Xm = whole(M, layers[:layers.index(mla[0])], X, 1, S)[-1] if layers.index(mla[0]) else X
        expect_raise(lambda: chunked(M, mla[:1], Xm, 1, S, [(0, 130), (130, S)]), "inside an index pool",
                     f"{where} MLA layer, 130-row chunk")
    ref = whole(M, layers, X, 1, S)
    got = chunked(M, layers, X, 1, S, bounds_of(S, 128), fresh=True)
    diff = [Ly.l for Ly, a, b in zip(layers, ref, got) if not torch.equal(a, b)]
    assert diff and diff[0] == layers[0].l, f"{where}: chunks without the state hand-off not detected"
    print(f"  control {where}: chunks without the state hand-off differ (from layer {diff[0]})")


def kda_vec_case(M, Ly, X, S, where):
    """kda_vec from a state, chunk by chunk, against one call (the inputs of kda_chunks in Ly's forward)."""
    got = {}
    kc = G.kda_chunks

    def spy(*a, **k):
        got.setdefault("args", a[:5])
        return kc(*a, **k)
    G.kda_chunks = spy
    try:
        G.layer_forward_b(M, Ly, X, S)
    finally:
        G.kda_chunks = kc
    a = got["args"]
    T = a[0].shape[0]
    T1 = T - T % G.KDA_C
    a1 = [x[:T1] for x in a]
    z, Hs, ft = G.kda_vec(*a1)
    z2, Hs2, ft2 = G.kda_chunks(*a1)
    assert torch.equal(z, z2) and torch.equal(Hs, Hs2) and torch.equal(ft, ft2), "kda_vec vs kda_chunks"
    zr, Hr, fr = G.kda_chunks(*a)                                   # whole, with a partial last chunk
    for Tc in (128, 256, 384):
        for mixed in (False, True):
            st, zs, fs = {}, [], []
            for c0, c1 in bounds_of(T, Tc):
                sl = [x[c0:c1] for x in a]
                vec = (c1 - c0) % G.KDA_C == 0 and not (mixed and c0 // Tc % 2)
                zc, Hc, fc = (G.kda_vec(*sl, st) if vec else G.kda_chunks(*sl, None, st))
                zs.append(zc)
                fs.append(fc)
            assert torch.equal(torch.cat(zs), zr) and torch.equal(torch.cat(fs), fr), f"kda_vec chunk {Tc} mixed={mixed}"
            assert torch.equal(Hc, Hr)
    print(f"  {where}: kda_vec carried across chunks of 128 / 256 / 384 (alone and mixed with the loop, "
          f"partial last chunk) identical to one call (T={T})")


# ------------------------------------------------------------------- the pipeline with CPU ranks
class FakePool:
    """pool.one on in-process Rank objects, with random delays; records what ran when."""

    def __init__(self, ranks, seed):
        self.ranks, self.rng, self.lock = ranks, random.Random(seed), threading.Lock()
        self.active, self.log, self.overlap = set(), [], 0

    def one(self, r, meth, *args):
        with self.lock:
            assert r not in self.active, f"rank {r} given two tasks at once"
            self.active.add(r)
            self.overlap = max(self.overlap, len(self.active))
            self.log.append(("start", r, args[1], args[3]))
            d = self.rng.random() * 0.02
        time.sleep(d)
        try:
            return getattr(self.ranks[r], meth)(*args)
        finally:
            with self.lock:
                self.active.discard(r)
                self.log.append(("end", r, args[1], args[3]))


def fake_rank(r, M, B, S, runs):
    rk = D.Rank.__new__(D.Rank)
    rk.rank, rk.B, rk.S, rk.M, rk.fdev = r, B, S, M, "cpu"
    rk.full = {pos: M.layers[pos] for a, b in runs for pos in range(a, b)}
    rk.x_in = {}
    rk.memlog = lambda what: None
    rk._fwd_done = {a: threading.Event() for a, b in runs if a > 0}
    return rk


def pipeline_case(M, toks, B, S, Tc, lruns, seed):
    X = G.embed(M, toks.reshape(-1))
    ref = whole(M, M.layers, X, B, S)
    ins = [X] + ref[:-1]
    nw = 1 + max(r for a, b, r in lruns)
    ranks = [fake_rank(r, M, B, S, [(a, b) for a, b, r_ in lruns if r_ == r]) for r in range(nw)]
    pool = FakePool(ranks, seed)
    marks = []
    out = D.fwd_pipeline(pool, lruns, X, B, S, Tc, marks.append)
    assert torch.equal(out.to(torch.int64), ref[-1]), "pipeline output"
    # dependencies: (i, c) starts after (i - 1, c) and (i, c - 1) ended
    runs = [(a, c0) for a, b, r in lruns for c0, c1 in bounds_of(S, Tc)]
    pos = {(e[0], e[2], e[3]): k for k, e in enumerate(pool.log)}
    for i, (a, b, r) in enumerate(lruns):
        for c, (c0, c1) in enumerate(bounds_of(S, Tc)):
            st = pos[("start", a, c0)]
            if i:
                assert pos[("end", lruns[i - 1][0], c0)] < st
            if c:
                assert pos[("end", a, bounds_of(S, Tc)[c - 1][0])] < st
    for a, b, r in lruns:
        xi = ranks[r].x_in[a]
        assert torch.equal(xi.to(torch.int64), ins[a]), f"x_in[{a}]"
        if a:
            assert ranks[r]._fwd_done[a].is_set()
        assert not ranks[r]._fcache and not ranks[r]._fnext
    assert len(pool.log) == 2 * len(runs) and len(marks) == len(lruns)
    print(f"  pipeline B={B} S={S} chunk {Tc}, runs {[(a, b, r) for a, b, r in lruns]}: output, x_in of every run "
          f"and the commit events as the whole pass; order respected; up to {pool.overlap} ranks at once")
    return pool.overlap


def tiny():
    torch.manual_seed(0)
    cfg = R.tiny_cfg()
    get = R.random_get(cfg, device="cpu")
    g = torch.Generator().manual_seed(5)
    M = G.quantize(cfg, get, torch.randint(0, cfg.V, (256,), generator=g), dev="cpu")
    S = 1000
    toks = torch.randint(0, cfg.V, (S,), generator=g)
    uneven = ([(0, 128), (128, 640), (640, 768), (768, 1000)], [(0, 896), (896, 1000)], [(0, 256), (256, 384), (384, 1000)])
    check(M, M.layers, toks, 1, S, grid_cases(S, uneven), "tiny")
    for env in ({"ZK_MLA_SPARSE": "0"}, {"ZK_MLA_CHECK": "1"}):
        os.environ.update(env)
        try:
            check(M, M.layers, toks, 1, S, grid_cases(S)[:1], f"tiny {env}")
        finally:
            for k in env:
                del os.environ[k]
    S2 = 520
    toks2 = torch.randint(0, cfg.V, (2, S2), generator=g)
    check(M, M.layers, toks2, 2, S2, grid_cases(S2, ([(0, 384), (384, 512), (512, 520)],)), "tiny")
    controls(M, M.layers, toks, S, "tiny")
    X = G.embed(M, toks.reshape(-1))
    kda_vec_case(M, M.layers[0], X, S, "tiny layer 0")
    ov = 0
    for k, (B, S_, Tc, lruns) in enumerate([
            (1, 1000, 128, [(0, 1, 0), (1, 2, 1), (2, 3, 0), (3, 4, 2)]),
            (2, 520, 256, [(0, 2, 0), (2, 3, 1), (3, 4, 2)]),
            (1, 1000, 384, [(0, 1, 1), (1, 3, 0), (3, 4, 1)])]):
        tk = torch.randint(0, cfg.V, (B, S_), generator=g)
        ov = max(ov, pipeline_case(M, tk, B, S_, Tc, lruns, k))
    assert ov >= 2, "the pipeline never ran two ranks at once"
    # ZK_FWD_CHUNK parsing
    for v, want in (("", 0), ("0", 0), ("2048", 2048), ("16384", 0), ("4096", 4096)):
        os.environ["ZK_FWD_CHUNK"] = v
        assert D.fwd_chunk_rows(16384) == want, v
    os.environ["ZK_FWD_CHUNK"] = "1000"
    try:
        D.fwd_chunk_rows(16384)
        raise AssertionError("ZK_FWD_CHUNK=1000 accepted")
    except ValueError:
        pass
    del os.environ["ZK_FWD_CHUNK"]
    print("  ZK_FWD_CHUNK: 0 / unset / >= T off, multiples of 128 taken, others refused")


def real():
    cfg = dataclasses.replace(R.GlmCfg(), V=1024, L=4, n_dense=4, topk=128)
    t = time.time()
    get0 = R.random_get(cfg, device="cpu")
    # random weights at d = 4096 give outputs beyond F_O's range A: the output projections scaled down
    get = lambda nm: get0(nm) * (0.1 if nm.endswith(("o_proj.weight", "down_proj.weight")) else 1.0)
    g = torch.Generator().manual_seed(7)
    M = G.quantize(cfg, get, torch.randint(0, cfg.V, (256,), generator=g), dev="cpu", f_h=15)
    del get, get0
    print(f"  real shapes: 3 KDA + 1 MLA layers built and calibrated [{time.time() - t:.0f} s]", flush=True)
    S = 520
    toks = torch.randint(0, cfg.V, (S,), generator=g)
    check(M, M.layers, toks, 1, S, grid_cases(S, ([(0, 512), (512, 520)],)), "real")
    S2 = 264
    toks2 = torch.randint(0, cfg.V, (2, S2), generator=g)
    check(M, M.layers, toks2, 2, S2, [("chunk 128", bounds_of(S2, 128))], "real")
    controls(M, M.layers, toks, S, "real")
    kda_vec_case(M, M.layers[0], G.embed(M, toks), S, "real layer 0")


def main():
    torch.set_num_threads(min(32, os.cpu_count()))
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only"
    t0 = time.time()
    print("tiny model:")
    tiny()
    print(f"[{time.time() - t0:.0f} s]")
    if "real" in sys.argv[1:]:
        print("real layer shapes:")
        real()
        print(f"[{time.time() - t0:.0f} s]")
    print("PASS")


if __name__ == "__main__":
    main()
