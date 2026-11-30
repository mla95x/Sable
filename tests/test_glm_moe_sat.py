"""The MoE output's saturation (gadgets.sat_sr_elem):
y = clamp(ShiftRound(accd, kd), AMIN, AMAX) over A = [-2^23, 2^23 - 1], the range hc_post clamps to.
1. Its lookups over F_p with the real SR / SRA rows: for every shift k up to moe_sat_kmax and sampled
   accumulators |acc| <= Y9_B x 127 x 9 x 2048 (and values around both saturation thresholds), only the honest
   (y, o) passes; beyond kmax the tR lookup rejects a saturation, without which a forged one would pass.
2. A tiny-model MoE whose output saturates (the down exponents raised), proved and verified (test_glm_sub,
   whose test context checks lookups only on the prover's side).
3. The distributed tiny proof (real LogUp against the table side, 2 GPUs) with saturating MoE outputs
   verifies; with one element inside A flagged as saturated (o = 1, best witness, y and so every later value
   unchanged; the prover's own out-of-table check switched off) the verifier rejects it.

usage: python -m tests.test_glm_moe_sat"""
import copy
import os
import random
import torch
from zk.field import P
from zk import glm_model as G
from zk import glm_ref as R
from zk import tables as tb

INV2 = (P + 1) // 2
AMAX = G.AMAX


def in_range(t, v):
    return 0 <= v % P < (1 << t)


def accepts(acc, k, y, o, kmax, check_kmax=True):
    """sat_sr_elem's relations for the claim (y, o) at shift k, with the prover's best wh."""
    _, s, Rr, tR, tB, oB = tb.sr_row(k)
    _, tA, oA, f = tb.sra_row(k)
    if not -(1 << G.A_BITS) <= y < (1 << G.A_BITS):            # the limbs of y
        return False
    if o == 0:
        return in_range(tR, acc + Rr - s * y) and in_range(tB, y + oB) and in_range(tA, f * acc + oA)
    if y != (AMAX if o == 1 else G.AMIN) or (check_kmax and not in_range(5, kmax - tR)):
        return False
    w = (o * (acc + Rr) - (1 << G.A_BITS) * s - (1 if o == -1 else 0)) % P
    wh = w >> 15
    return wh < (1 << 15) and in_range(15, w - (wh << 15))


def honest(acc, k):
    c = (acc + (1 << (k - 1))) >> k if k >= 1 else acc << -k
    y = max(G.AMIN, min(AMAX, c))
    return y, (c > y) - (c < y)


def relation():
    cfg = R.GlmCfg()
    kmax = G.moe_sat_kmax(cfg)
    amax_acc = G.Y9_B * 127 * (cfg.topk_e + cfg.n_shared) * cfg.de
    rng = random.Random(5)
    checked = 0
    for k in range(tb.SR_KMIN, kmax + 1):
        th = (1 << (G.A_BITS + k)) - (1 << (k - 1)) if k >= 1 else 1 << (G.A_BITS + k)       # c = 2^23 from here
        accs = [rng.randrange(-amax_acc, amax_acc + 1) for _ in range(64)] + [amax_acc, -amax_acc, 0]
        thn = -(1 << (G.A_BITS + k)) - (1 << (k - 1) if k >= 1 else 0) - 1                       # c < -2^23 from here down
        accs += [a for t in (th, thn) for a in (t - 2, t - 1, t, t + 1, t + 2) if abs(a) <= amax_acc]
        for acc in accs:
            hy, ho = honest(acc, k)
            assert accepts(acc, k, hy, ho, kmax), (acc, k, hy, ho)
            cands = {(hy + d, 0) for d in (-2, -1, 1, 2)} | {(AMAX, 1), (G.AMIN, -1), (AMAX, 0), (G.AMIN, 0)}
            for y, o in cands - {(hy, ho)}:
                assert not accepts(acc, k, y, o, kmax), (acc, k, y, o)
            checked += 1
    print(f"k in [{tb.SR_KMIN}, {kmax}]: {checked} accumulators (thresholds, +-max, sampled), only the honest claim passes")
    # just beyond kmax: a forged saturation (true y inside A) passes without the tR bound, and is rejected with it
    k = kmax + 1
    forged = [a for a in range(-amax_acc, amax_acc + 1, 1 << 12)
              if any(honest(a, k)[1] == 0 and accepts(a, k, y, o, kmax, False) for y, o in ((AMAX, 1), (G.AMIN, -1)))]
    assert forged, "expected a wrapping forgery beyond kmax"
    assert not any(accepts(a, k, y, o, kmax) for a in forged for y, o in ((AMAX, 1), (G.AMIN, -1)))
    print(f"k = {k} > {kmax}: {len(forged)} sampled accumulators admit a forged saturation (wrap mod p); "
          f"the tR <= kmax lookup rejects them")


def forge_wit(w, keep_y=False):
    """o = 1 at the unsaturated element nearest the threshold, with the best ywh, and y = AMAX (or, keep_y,
    its true value: the layer's output and everything after it stay the same)"""
    acc = torch.where(w["yo"] == 0, w["accd"], torch.full_like(w["accd"], -(1 << 40)))
    t, j = divmod(int(acc.argmax()), acc.shape[1])
    k = int(w["kd"][t])
    Rr = 1 << (k - 1) if k >= 1 else 0
    wf = (int(w["accd"][t, j]) + Rr - (1 << G.A_BITS) * tb.p2(k)) % P
    w["yo"][t, j], w["ywh"][t, j] = 1, wf >> 15
    if keep_y:
        return w
    w["y"][t, j] = AMAX
    w["yh"], w["yl"] = G.fdiv(w["y"], 1 << 12), w["y"] - (G.fdiv(w["y"], 1 << 12) << 12)
    return w


def protocol():
    from tests import test_glm_sub as S
    from zk import glm as GL
    M, toks, tg, tcols = S.model(64)
    Ly = M.layers[1]
    assert Ly.moe
    e0, orig = Ly.eWde.clone(), GL.moe_wit
    seen = {}

    def wit(*a):
        w = orig(*a)
        seen.update(n=int((w["yo"] != 0).sum()), neg=int((w["yo"] == -1).sum()), left=int((w["kd"] <= 0).sum()))
        return w
    try:
        Ly.eWde = e0 + 6                    # every slot 2^6 larger (the slot shifts Et - es unchanged)
        GL.moe_wit = wit
        S.run("moe")
        assert 0 < seen["n"] < 64 * M.cfg.d, seen
        print(f"tiny MoE with {seen['n']} saturated outputs ({seen['neg']} at AMIN; {seen['left']} rows with a "
              f"left shift): proved and verified")
        GL.moe_wit = lambda *a: forge_wit(orig(*a))
        try:
            S.run("moe")
        except ValueError as e:
            assert "not in table" in str(e), e
            print(f"forged saturation fails the prover's tuple check: {str(e)[:100]}")
        else:
            raise AssertionError("a forged saturation passed the prover's tuple check")
    finally:
        Ly.eWde, GL.moe_wit = e0, orig


# 3. the distributed proof, run as a subprocess (python -m tests.test_glm_moe_sat dist [forge]) with SAT_DIST
# set: its ranks are spawned and import this module as __mp_main__, so the patches below (a model with
# saturating MoE outputs; with SAT_FORGE a forged witness and no out-of-table check, as a cheating prover
# would run) apply to them as to the coordinator, which builds the verifier's model the same way.
SPEC = dict(kind="tiny", L="4", T=256, ngen=8)
if os.environ.get("SAT_DIST"):
    from zk import glmdist as GD, glm as GL
    _bm = GD.build_model

    def _build(spec):
        M, toks, targets, cb = _bm(spec)
        M.layers[1].eWde = M.layers[1].eWde + 6
        targets = G.forward(M, toks)[spec["T"] - spec["ngen"]:].argmax(dim=1)     # the changed model's greedy
        return M, toks, targets, cb
    GD.build_model = _build
    if os.environ.get("SAT_FORGE"):
        _mw = GL.moe_wit
        GL.moe_wit = lambda *a: forge_wit(_mw(*a), keep_y=True)       # downstream unchanged: no boundary mismatch
        tb.check_counts = lambda: None


def dist_run():
    from zk import glmdist as GD
    proof = GD.prove(SPEC, 2, [0, 1])[0]
    try:
        ok = GD.verify(SPEC, copy.deepcopy(proof))
    except ValueError as e:
        ok = False
        print(f"verifier: {str(e)[:120]}")
    print("DIST_RESULT", bool(ok), flush=True)


def dist(forge):
    import subprocess
    import sys
    env = dict(os.environ, SAT_DIST="1", **({"SAT_FORGE": "1"} if forge else {}))
    out = subprocess.run([sys.executable, "-m", "tests.test_glm_moe_sat", "dist"], env=env, capture_output=True,
                         text=True).stdout
    res = [l for l in out.splitlines() if l.startswith(("DIST_RESULT", "verifier:"))]
    assert any(l.startswith("DIST_RESULT") for l in res), out[-2000:]
    return res


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["dist"]:
        dist_run()
        raise SystemExit
    relation()
    protocol()
    r = dist(False)
    assert r[-1] == "DIST_RESULT True", r
    print("distributed tiny proof with saturating MoE outputs: verified")
    r = dist(True)
    assert r[-1] == "DIST_RESULT False", r
    print(f"distributed proof with a forged saturation (prover's out-of-table check off): rejected; {r[0]}")
