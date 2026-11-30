"""glm_model.moe (experts grouped by one sort, no per-expert host syncs) against the per-expert reference loop
(ZK_MOE_OLD=1, glm_model._moe_old): every output bit for bit, on the CPU.

1. Synthetic MoE layers at the tiny shapes (E = 8, k = 2, d = 256, de = 128) and at the real layer's shapes
   (E = 288, k = 8, d = 4096, de = 2048, small T): random inputs and adversarial ones (all tokens on the same
   experts with every other expert empty, all-tie routing, saturating gate / up / MoE output, T below and
   above 32, B > 1 sequences stacked), each once with imm's CPU path (float64) and once with the int8 path
   the GPU takes (torch._int_mm on the CPU: padding of groups below 32 rows, 7-bit limbs for |q2| > 127).
   Every case also with small chunks of expert-sorted pairs (ZK_MOE_CHUNK=5000: experts split across chunks).
   Compared: y, the wit side products (moe_idx, moe_w) and the outcome when F_O's range checks fail.
2. glm.moe_wit (the proof's MoE witness) both ways: every recorded tensor, and MOE_SHIFT_MAX.
3. The tiny quantized GLM (glm_ref.tiny_cfg): the full forward pass, layer_forward_seqs with B = 2, and
   the witness of every layer, both ways.

usage: CUDA_VISIBLE_DEVICES= python -m tests.test_moe_fast [real]"""
import os
import sys
import time
import types
import torch
from zk import glm_model as G
from zk import glm_ref as R
from zk import glm as GL


def run(fn, old):
    """fn() under ZK_MOE_OLD=old: its value, or ("raise", message)."""
    prev = os.environ.get("ZK_MOE_OLD")
    os.environ["ZK_MOE_OLD"] = "1" if old else "0"
    try:
        return fn()
    except AssertionError as e:
        return ("raise", str(e))
    finally:
        if prev is None:
            del os.environ["ZK_MOE_OLD"]
        else:
            os.environ["ZK_MOE_OLD"] = prev


def same(a, b, where=""):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    else:
        assert a == b, (where, a, b)


def ab(fn, where):
    """fn under both implementations (and both imm paths): identical results.  Returns the outcome."""
    outs = []
    for i8 in (False, True):
        G.IMM_I8_CPU = i8
        try:
            o_new, o_old = run(fn, False), run(fn, True)
            os.environ["ZK_MOE_CHUNK"] = "5000"         # chunks of 39 (tiny) / 2 (real) pairs: experts split
            try:
                o_chk = run(fn, False)
            finally:
                del os.environ["ZK_MOE_CHUNK"]
        finally:
            G.IMM_I8_CPU = False
        same(o_new, o_old, f"{where} (i8={i8})")
        same(o_chk, o_old, f"{where} (i8={i8}, small chunks)")
        outs.append(o_new)
    same(outs[0], outs[1], f"{where} (cpu vs i8 path)")
    return outs[0]


def synth(cfg, seed):
    g = torch.Generator().manual_seed(seed)
    E, d, de = cfg.E, cfg.d, cfg.de
    ri8 = lambda *s: torch.randint(-127, 128, s, generator=g, dtype=torch.int8)
    Ly = types.SimpleNamespace()
    Ly.Wr = ri8(d, E)
    Ly.eWr = torch.randint(-14, -11, (E,), generator=g)
    Ly.rbias = torch.randint(-(1 << 10), 1 << 10, (E,), generator=g)
    Ly.Wge, Ly.Wue, Ly.Wde = ri8(E + 1, d, de), ri8(E + 1, d, de), ri8(E + 1, de, d)
    Ly.eWge = torch.randint(-13, -9, (E + 1,), generator=g)
    Ly.eWue = torch.randint(-15, -11, (E + 1,), generator=g)
    Ly.eWde = torch.randint(-18, -14, (E + 1,), generator=g)
    Ly.eWdc = 0
    M = types.SimpleNamespace(cfg=cfg, f_h=20)
    return M, Ly, g


def inputs(cfg, T, g, eh=(0, 4)):
    qp = torch.randint(-127, 128, (T, cfg.d), generator=g)
    Eh = torch.randint(eh[0], eh[1], (T,), generator=g)
    return qp, Eh


def moe_case(M, Ly, qp, Eh, where):
    def f():
        wit = {}
        y = G.moe(M, Ly, qp, Eh, wit)
        return y, wit
    o = ab(f, where)
    st = "raise " + o[1] if o[0] == "raise" else f"ok, saturated {int((o[0].abs() >= G.AMAX).sum())}"
    print(f"  {where}: identical ({st})")
    return o


def wit_case(M, Ly, qp, Eh, cb, where):
    def f():
        GL.MOE_SHIFT_MAX[0] = 0
        w = GL.moe_wit(M, Ly, qp, Eh, cb)
        return w, GL.MOE_SHIFT_MAX[0]
    o = ab(f, where)
    print(f"  {where}: moe_wit identical ({'raise ' + o[1] if o[0] == 'raise' else f'{len(o[0])} tensors, shift max {o[1]}'})")


def synthetic(cfg, Ts, seed, cb):
    M, Ly, g = synth(cfg, seed)
    E, k = cfg.E, cfg.topk_e
    for T in Ts:
        qp, Eh = inputs(cfg, T, g)
        moe_case(M, Ly, qp, Eh, f"random T={T}")
    T = max(Ts)
    qp, Eh = inputs(cfg, T, g)
    wit_case(M, Ly, qp, Eh, cb, f"random T={T}")
    # all tokens on experts 3..3+k-1, every other routed expert empty
    L2 = types.SimpleNamespace(**vars(Ly))
    L2.rbias = Ly.rbias.clone()
    L2.rbias[3:3 + k] = 1 << 20
    moe_case(M, L2, qp, Eh, f"one group, T={T}")
    wit_case(M, L2, qp, Eh, cb, f"one group, T={T}")
    # all ties: zero router, zero bias: experts 0..k-1 by the tie rule
    L3 = types.SimpleNamespace(**vars(Ly))
    L3.Wr = torch.zeros_like(Ly.Wr)
    L3.rbias = torch.zeros_like(Ly.rbias)
    moe_case(M, L3, qp, Eh, f"all ties, T={T}")
    # saturating gate / up inputs (small shifts: the satshifts clamp most entries)
    L5 = types.SimpleNamespace(**vars(Ly))
    L5.eWge, L5.eWue = torch.full_like(Ly.eWge, -10), torch.full_like(Ly.eWue, -12)
    qs, Es = inputs(cfg, T, g, eh=(0, 1))
    moe_case(M, L5, qs, Es, f"gate/up saturation, T={T}")
    wit_case(M, L5, qs, Es, cb, f"gate/up saturation, T={T}")
    # Eh outside the shifts' ranges: both must raise the same way
    moe_case(M, Ly, qp, Eh - 40, f"shifts out of range, T={T}")
    # MoE output saturation (moe_sat): down exponents raised; also beyond kmax (both must raise)
    for de_shift in (4, 6, 14):
        L4 = types.SimpleNamespace(**vars(Ly))
        L4.eWde = Ly.eWde + de_shift
        moe_case(M, L4, qp, Eh, f"down exponents +{de_shift}, T={T}")
        wit_case(M, L4, qp, Eh, cb, f"down exponents +{de_shift}, T={T}")
    # a saturation beyond the provable shift: both raise (kmax lowered for the test)
    kmax = G.moe_sat_kmax
    G.moe_sat_kmax = lambda cfg: -64
    try:
        o = moe_case(M, L4, qp, Eh, f"saturation beyond kmax, T={T}")
        assert o[0] == "raise"
    finally:
        G.moe_sat_kmax = kmax
    # B > 1: two sequences stacked (layer_forward_seqs runs the MoE on all rows at once)
    qa, Ea = inputs(cfg, 5, g)
    moe_case(M, Ly, torch.cat([qa, qp]), torch.cat([Ea, Eh]), f"B=2 (5 + {T} rows)")


def control(cfg):
    """The comparison catches a one-unit change in one expert's product (the fast path mutated)."""
    M, Ly, g = synth(cfg, 3)
    qp, Eh = inputs(cfg, 40, g)
    imm_b = G.imm_b
    def bad(a, W, ma):
        r = imm_b(a, W, ma)
        if W.shape[1] == cfg.d and W.data_ptr() == Ly.Wde[cfg.E].data_ptr():   # the shared expert's down
            r[0, 0] += 1
        return r
    G.imm_b = bad
    try:
        ab(lambda: G.moe(M, Ly, qp, Eh), "control")
    except AssertionError:
        print("  control: a one-unit change in the shared expert's down product is detected")
        return
    finally:
        G.imm_b = imm_b
    raise AssertionError("control: the mutated fast path was not detected")


def tiny_model():
    torch.manual_seed(0)
    cfg = R.tiny_cfg()
    get = R.random_get(cfg, device="cpu")
    g = torch.Generator().manual_seed(5)
    calib = torch.randint(0, cfg.V, (64,), generator=g)
    M = G.quantize(cfg, get, calib, dev="cpu")
    return cfg, M, g


def tiny_glm():
    cfg, M, g = tiny_model()
    toks = [torch.randint(0, cfg.V, (n,), generator=g) for n in (48, 40)]
    ab(lambda: G.forward(M, toks[0]), "tiny forward")
    print("  tiny GLM: forward logits identical")
    for Ly in M.layers:
        if not Ly.moe:
            continue
        X = torch.randint(-(1 << 18), 1 << 18, (2 * 40, 4, cfg.d), generator=g)
        ab(lambda: G.layer_forward_seqs(M, Ly, list(X.split(40))), f"layer {Ly.l} B=2")
        post, C, x = G.hc_pre(M, Ly.hc[1], X)
        qp, Eh = G.rmsnorm_in(M, x)
        wit_case(M, Ly, qp, Eh, 7, f"tiny layer {Ly.l}")
    print("  tiny GLM: layer_forward_seqs (B = 2) and moe_wit identical on every MoE layer")


def main():
    torch.set_num_threads(min(32, os.cpu_count()))
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only"
    t0 = time.time()
    print("tiny shapes:")
    synthetic(R.tiny_cfg(), [1, 3, 31, 33, 100], 1, 7)
    control(R.tiny_cfg())
    tiny_glm()
    print(f"[{time.time() - t0:.0f} s]")
    if "real" in sys.argv[1:]:
        print("real layer shapes (E = 288, k = 8, d = 4096, de = 2048):")
        synthetic(R.GlmCfg(), [7, 40], 2, 10)
        print(f"[{time.time() - t0:.0f} s]")
    print("PASS")


if __name__ == "__main__":
    main()
