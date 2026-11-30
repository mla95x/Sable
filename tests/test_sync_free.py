"""The rank-prove host-sync removals against the synchronous code paths (A/B flags), on the CPU:

1. Witness of every layer of the tiny quantized GLM (the calls of glmproof.layer_wit: hc, MLA / KDA, mix, hc,
   MoE / MLP, mix), synchronous paths (ZK_EXACT_BOUNDS=0, ZK_SYNC_BATCH=0, checks synchronous) against the defaults (host
   bounds, batched reads, checks deferred to one read): every tensor bit for bit.
2. glm_model._exact with host bounds (exact max, loose, int8 128) against no bounds and an int64 reference on the
   einsum equations of the KDA / MLA witnesses, over magnitudes reaching its float32, limb and float64 paths;
   _imm_i8 with loose bounds.
3. Deferred witness checks: a failing requant / satshift / qd / sat_sr / p2_dev check raises the same message
   synchronously and at the flush (deferred_checks exit, glmdist._flush_wit); the state is per thread.
4. glm._field_range / _minmax_host / p2_dev against the unbatched reads.
5. sumcheck: Prog.key memo, _get_kernel returns the same kernel object without regenerating its source, and
   _prefetch_rounds hands kern.prefetch the same sources once per structure (compilation stubbed).

usage: CUDA_VISIBLE_DEVICES= python -m tests.test_sync_free"""
import os
import threading
import time
import torch
from zk import glm_model as G
from zk import glm_ref as R
from zk import glm as GL
from zk import gadgets as gd
from zk import model as mdl
from zk import glmdist as GD
from zk import sumcheck as sc
from zk.field import P
from tests.test_moe_fast import same


def flags(new):
    G.EXACT_BOUNDS = new
    GL.SYNC_BATCH = new


def layer_wits(M, X, cb, S):
    """glmproof.layer_wit's calls for every layer (X: the input of layer 0); [witness dict per layer]."""
    out = []
    for Ly in M.layers:
        w = {}
        hca = GL.hc_wit(M, Ly.hc[0], X, cb)
        qp, Eh, post, C = hca["n2"]["qp"], hca["n2"]["Eh"], hca["posth"], hca["C"][-1]
        w["hca"] = hca
        mixer = GL.mla_wit(M, Ly, qp, Eh, S=S) if Ly.mla else GL.kda_wit(M, Ly, qp, Eh, cb, S=S)
        w["mixer"] = mixer
        mixa = GL.mix_wit(2 * post, C, X, mixer["y"])
        X1 = mixa["X"]
        w["mixa"] = mixa
        hcf = GL.hc_wit(M, Ly.hc[1], X1, cb)
        qp, Eh, post, C = hcf["n2"]["qp"], hcf["n2"]["Eh"], hcf["posth"], hcf["C"][-1]
        w["hcf"] = hcf
        mlp = GL.moe_wit(M, Ly, qp, Eh, cb) if Ly.moe else GL.mlp_wit(M, Ly, qp, Eh, cb)
        w["mlp"] = mlp
        w["mixf"] = GL.mix_wit(2 * post, C, X1, mlp["y"])
        X = w["mixf"]["X"]
        out.append(w)
    return out


def witness_ab():
    torch.manual_seed(0)
    cfg = R.tiny_cfg()
    get = R.random_get(cfg, device="cpu")
    g = torch.Generator().manual_seed(5)
    M = G.quantize(cfg, get, torch.randint(0, cfg.V, (64,), generator=g), dev="cpu")
    for T, B in ((128, 1), (256, 2)):
        toks = torch.randint(0, cfg.V, (T,), generator=g)
        X = G.embed(M, toks)
        flags(False)
        old = layer_wits(M, X, 7, T // B)
        flags(True)
        with mdl.deferred_checks():
            new = layer_wits(M, X, 7, T // B)
            assert len(mdl._PENDING) > 0
        assert len(mdl._PENDING) == 0
        same(new, old, f"tiny witness T={T}")
        # the GPU's product paths (_exact, int8) on the CPU, every host bound checked against the data
        G.EXACT_CPU = G.BOUND_CHECK = True
        try:
            flags(False)
            old_g = layer_wits(M, X, 7, T // B)
            flags(True)
            with mdl.deferred_checks():
                new_g = layer_wits(M, X, 7, T // B)
        finally:
            G.EXACT_CPU = G.BOUND_CHECK = False
        same(old_g, old, f"tiny witness T={T}, GPU product paths (old)")
        same(new_g, old, f"tiny witness T={T}, GPU product paths with host bounds")
        if T == 128:                       # control: halved host bounds are caught by the bound check
            amax_host = G.amax_host
            G.amax_host = lambda *xs: [v // 2 for v in amax_host(*xs)]
            G.EXACT_CPU = G.BOUND_CHECK = True
            try:
                layer_wits(M, X, 7, T // B)
                raise RuntimeError("control: halved bounds not detected")
            except AssertionError as e:
                assert e.args and e.args[0][0] == "host bound", e
            finally:
                G.amax_host = amax_host
                G.EXACT_CPU = G.BOUND_CHECK = False
        n = sum(1 for w in old for _ in _tensors(w))
        print(f"  tiny GLM T={T} B={B}: {len(old)} layer witnesses identical ({n} tensors), also on the GPU "
              f"product paths with every host bound checked")


def _tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _tensors(v)


def exact_bounds():
    g = torch.Generator().manual_seed(1)
    eqs = [("thc,hcj->thj", (6, 3, 16), (3, 16, 16)), ("shc,shj->hcj", (16, 3, 8), (16, 3, 8)),
           ("thc,tiuc->thiu", (4, 2, 32), (4, 5, 4, 32)), ("thiu,tiuc->thc", (4, 2, 5, 4), (4, 5, 4, 32)),
           ("jabhd,jbhd->jhab", (2, 8, 8, 2, 16), (2, 8, 2, 16)), ("thc,pc->thp", (8, 2, 32), (16, 32)),
           ("th,thp->tp", (8, 2), (8, 2, 16))]
    paths = set()
    n = 0
    for eq, sa, sb in eqs:
        ins, out = eq.split("->")
        sz = {}
        for term, s_ in zip(ins.split(","), (sa, sb)):
            sz.update(zip(term, s_))
        K = 1
        for c in set(ins.replace(",", "")) - set(out):
            K *= sz[c]
        for ba, bb in ((7, 7), (127, 181), (1 << 12, 127), (1 << 15, 1 << 13), (1 << 20, 1 << 9), (1 << 24, 1 << 20)):
            a = torch.randint(-ba, ba + 1, sa, generator=g)
            b = torch.randint(-bb, bb + 1, sb, generator=g)
            ref = torch.einsum(eq, a, b)
            fn = lambda x, y: torch.einsum(eq, x, y)
            ma, mb = G._amax(a), G._amax(b)
            base = G._exact(fn, a, b, K)
            assert torch.equal(base, ref), (eq, ba, bb)
            for bnd in ((ma, mb), (ba, bb), (ma + 1, mb), (2 * ba + 3, 5 * bb), (ma, 128 if mb <= 128 else mb),
                        (ma << 6, mb << 6)):
                if bnd[0] * bnd[1] * K >= 1 << 53 and ma * mb * K < 1 << 53:
                    pass                                    # float64 for a valid bound: exact as well
                got = G._exact(fn, a, b, K, ma=bnd[0], mb=bnd[1])
                assert torch.equal(got, ref), (eq, ba, bb, bnd)
                p = "f64" if bnd[0] * bnd[1] * K >= 1 << 53 else ("f32" if bnd[0] * bnd[1] * K < G.F32_EXACT else "limbs")
                paths.add(p)
                n += 1
            G.EXACT_BOUNDS = False
            assert torch.equal(G._exact(fn, a, b, K, ma=0, mb=0), ref)      # bounds ignored when off
            G.EXACT_BOUNDS = True
    assert paths == {"f32", "limbs", "f64"}, paths
    # _imm_i8 with loose bounds (the int8 path imm takes with a host bound)
    for ba, mas in ((100, (100, 127, 128, 1000, 1 << 19)), (127, (127, 300, 1 << 15)), (5000, (5000, 1 << 16))):
        a = torch.randint(-ba, ba + 1, (40, 64), generator=g)
        W = torch.randint(-127, 128, (64, 24), generator=g).to(torch.int8)
        ref = a @ W.to(torch.int64)
        for m in mas:
            if m <= 127 or G._i8_limbs_ok(a, m):
                assert torch.equal(G._imm_i8(a, W, m), ref), (ba, m)
                n += 1
    print(f"  _exact / _imm_i8: {n} bounded products identical to the int64 reference (paths {sorted(paths)})")


def deferred():
    cases = [
        ("requant", lambda: G.requant(torch.tensor([[1 << 30, 3]]), 0, 17), "requant: exponent above 17"),
        ("satshift k", lambda: gd.satshift_pack(torch.tensor([[5, 6]]), torch.tensor([[0, 1]]), torch.zeros(1, 2,
                                                dtype=torch.int64), 127), "satshift: shift out of range"),
        # (indices of failing table reads chosen in range: past a deferred check the read itself would fail)
        ("qd", lambda: G.qd(torch.tensor([-G.QD_D - 1, 0]), torch.tensor([3, 4])), "tau_qd: Delta out of range"),
        ("dec", lambda: G.dec(torch.tensor([1, 0])), "tau_dec: Delta out of range"),
        ("sat_sr", lambda: gd.sat_sr_pack(torch.tensor([[1 << 40]]), torch.tensor([1]), 64),
         "sat_sr: saturation witness range"),
        ("p2_dev", lambda: GL.p2_dev(torch.tensor([3, 200]), "cpu"), "p2_dev: exponent outside [-128, 128]"),
    ]
    for name, fn, msg in cases:
        try:                                            # synchronous (outside deferred_checks)
            fn()
            raise RuntimeError(f"{name}: no raise")
        except AssertionError as e:
            assert isinstance(e, mdl.WitnessError) and str(e) == msg, (name, str(e))
        try:                                            # deferred: raises at the exit, same message
            with mdl.deferred_checks():
                reached = False
                fn()
                reached = True
            raise RuntimeError(f"{name}: no raise at flush")
        except mdl.WitnessError as e:
            assert reached and str(e) == msg, (name, str(e))
    # glmdist: the per-fork flush raises before the result; DEFER_WIT=0: synchronous
    try:
        with GD._wit_checks():
            G.requant(torch.tensor([[1 << 30]]), 0, 17)
            try:
                GD._flush_wit()
                raise RuntimeError("no raise at the fork flush")
            except mdl.WitnessError as e:
                assert str(e) == "requant: exponent above 17"
    except mdl.WitnessError:
        raise RuntimeError("pending check survived the flush")
    GD.DEFER_WIT = False
    try:
        with GD._wit_checks():
            G.requant(torch.tensor([[1 << 30]]), 0, 17)
        raise RuntimeError("DEFER_WIT=0: no raise")
    except mdl.WitnessError:
        pass
    GD.DEFER_WIT = True
    # per thread: a thread deferring does not defer this thread's checks
    ev, done = threading.Event(), threading.Event()

    def other():
        with mdl.deferred_checks():
            ev.set()
            done.wait()
    th = threading.Thread(target=other)
    th.start()
    ev.wait()
    try:
        G.requant(torch.tensor([[1 << 30]]), 0, 17)
        raise RuntimeError("check deferred by another thread")
    except mdl.WitnessError:
        pass
    finally:
        done.set()
        th.join()
    print(f"  deferred checks: {len(cases)} failing checks raise the same messages, synchronously and at the flush;"
          " per-thread state")


def reads():
    g = torch.Generator().manual_seed(2)
    for n, lo, hi in ((0, 0, 0), (100, -5, 7), (1000, 0, 30000), (5000, -40000, 3), (3000, -(1 << 29), 1 << 29)):
        v = torch.randint(lo, hi + 1, (n,), generator=g)
        f = torch.where(v < 0, v + P, v).to(torch.int32)
        r = []
        for new in (False, True):
            GL.SYNC_BATCH = new
            r.append((GL._field_range(f, step=257), GL._field_range(f), GL._minmax_host(v) if n else None))
        assert r[0] == r[1], (n, r)
    k = torch.arange(-128, 129)
    GL.SYNC_BATCH = False
    old = GL.p2_dev(k, "cpu")
    GL.SYNC_BATCH = True
    new = GL.p2_dev(k, "cpu")
    assert old.dtype == new.dtype and torch.equal(old, new)
    print("  _field_range / _minmax_host / p2_dev: identical to the old reads")


def kernels():
    from zk.poly import Poly
    gens = [0]
    real_gen = sc._gen_kernel

    def gen(*a, **k):
        gens[0] += 1
        return real_gen(*a, **k)
    built, pf = {}, []

    class Mod:
        def __init__(self, src):
            self.src = src

        def get_function(self, name):
            return built.setdefault(self.src, types_ns(src=self.src))
    sc._gen_kernel = gen
    ck, cp = sc.kern.compile_module, sc.kern.prefetch
    sc.kern.compile_module = lambda src, D, fast=False: Mod(src)
    sc.kern.prefetch = lambda items: pf.append([s for s, _, _ in items])
    try:
        polys = [Poly.var(0) * Poly.var(1) + Poly.var(2), Poly.var(1) * Poly.var(2)]
        prog = sc.Prog(polys, ("+", ("p", 0), ("*", ("c", 0), ("p", 1))), [None])
        k0 = prog.key()
        assert k0 == (tuple(tuple(sorted(p.t.items())) for p in polys), repr(prog.expr)) and prog.key() is k0
        st = ["raw_b", "raw_b", ("vary", "b")]
        res = {}
        for new in (False, True):
            sc.SC_KEYMEMO = new
            sc._KCACHE.clear(), sc._SCACHE.clear(), sc._PFSEEN.clear()
            gens[0] = 0
            f1 = sc._get_kernel(4, None, [0, 0, 1], st, 3, True, prog)
            g1 = gens[0]
            f2 = sc._get_kernel(4, None, [0, 0, 1], list(st), 3, True, prog)
            assert f1 is f2
            res[new] = (f1.src, g1, gens[0] - g1)
        assert res[False][0] == res[True][0]
        assert res[False][2] == 1 and res[True][2] == 0, res      # without the memo the source is regenerated
        # _prefetch_rounds: same sources handed over, once per structure with SC_KEYMEMO

        class Tab:
            def __init__(self, kind, c, dim):
                self.kind, self.c, self.d = kind, c, dim
        tables = [Tab(sc.FULL, 0, 1), Tab(sc.FULL, 0, 1), Tab(sc.ROW, 3, 1), Tab(sc.COL, 2, 1)]
        cur = [torch.zeros(4) for _ in tables]
        fst = [["raw_b"] * 2, ["fold_b"] * 2, ["fold_e"] * 2, ["fold_e"] * 2]
        args = (4, 7, 1, tables, cur, [0, 1], [2, 3], fst, ((0, 1), (2, 3)), [t.kind for t in tables], 3, True, None,
                0, False)
        out = {}
        for new in (False, True):
            sc.SC_KEYMEMO = new
            sc._KCACHE.clear(), sc._SCACHE.clear(), sc._PFSEEN.clear()
            pf.clear()
            sc._prefetch_rounds(*args)
            first = list(pf)
            gens[0] = 0
            sc._prefetch_rounds(*args)
            out[new] = (first, pf[len(first):], gens[0])
        assert out[False][0] == out[True][0] and len(out[True][0]) == 1 and len(out[True][0][0]) >= 2
        assert out[True][1] == [] and out[True][2] == 0                  # seen structure: nothing regenerated
    finally:
        sc._gen_kernel = real_gen
        sc.kern.compile_module, sc.kern.prefetch = ck, cp
        sc.SC_KEYMEMO = True
        sc._KCACHE.clear(), sc._SCACHE.clear(), sc._PFSEEN.clear()
    print(f"  sumcheck kernels: same kernel and sources; repeat lookups regenerate {res[False][2]} (old) / "
          f"{res[True][2]} (new) sources; prefetch {len(out[True][0][0])} sources once per structure")


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def main():
    torch.set_num_threads(min(32, os.cpu_count()))
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only"
    t0 = time.time()
    exact_bounds()
    deferred()
    reads()
    kernels()
    witness_ab()
    flags(True)
    print(f"[{time.time() - t0:.0f} s]\nPASS")


if __name__ == "__main__":
    main()
