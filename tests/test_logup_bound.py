"""LogUp tuple-compression bound of the recursion layers (docs/zk/commitment-unique-decoding.md): each layer
counts the terms D of its LogUp identity and refuses log2|F_q| - 1 - log2 D + grind < 103.45.  At the GLM 45-layer
16K projection D ~ 2^34.8 a 14-bit grinding gives 102.15 bits (refused); the GLM layers grind 16 bits
(104.15).  The label binds the grind (lg16).  CPU only (no column data)."""
import math
import pytest


def _doms(log2_terms):
    from zk.domain import Domain
    d = Domain("big", 30, K=1)
    nl = 2 ** (log2_terms - 30)                    # lookups of 2^30 rows each
    for _ in range(int(round(nl))):
        d.lookup(1, 0)
    return [d]


def test_logup_bound():
    from zk.recur_glm import layer
    assert layer.LOGUP_GRIND == 16 and b"|lg16|" in layer.label(b"layer1")
    doms = _doms(35)                               # 2^35 terms (GLM 16K layer 1 is projected at 2^34.8)
    n, bits = layer.check_logup(doms)              # 16 bits: 123.955 - 1 - 35 + 16 = 103.955
    assert n == 2 ** 35 and bits >= 103.45
    with pytest.raises(ValueError):
        layer.check_logup(doms, grind=14)          # the Qwen-sized grinding: 101.955 < 103.45
    with pytest.raises(ValueError):
        layer.check_logup(_doms(36))               # beyond 2^35.5 even 16 bits are not enough
    assert abs(layer.LOG2_FQ - 4 * math.log2(2 ** 31 - 2 ** 24 + 1)) < 1e-3


def test_label_refuses_unbound_parameters():
    from zk.recur_glm import layer
    with pytest.raises(ValueError):
        layer.label(b"layer1", foo=1)
    assert layer.label(b"layer1", ranks=8).endswith(b"|rk8")
    assert layer.label(b"layer1", ranks=8) != layer.label(b"layer1", ranks=1)


def test_sumcheck_budget():
    """GLM note D3: a sumcheck of degree above 2^10 or over more than 48 variables is refused before any round."""
    from zk import sumcheck as sc
    from zk.ext import Ext
    with pytest.raises(ValueError):
        sc.verify(None, Ext(4), 4, (1 << 10) + 1, None)
    with pytest.raises(ValueError):
        sc.verify(None, Ext(4), 49, 3, None)


def test_dynamic_set_limit():
    """GLM note D2: the verifier counts each dynamic LogUp set's terms and refuses one above GLM_DYN_LIMIT."""
    from zk import logup
    from zk.proto import Ctx
    from zk.fe import fe
    from zk.domain import Domain
    ctx = object.__new__(Ctx)                        # the LogUp-set bookkeeping only (Ctx() needs a card)
    ctx.F, ctx.lu_limit, ctx.assign = fe(4), logup.GLM_LIMIT, {}
    ctx.csum, ctx.ccount, ctx.dsum, ctx.seen = {}, {}, {}, set()
    ctx.dcount = {}
    ctx.dyn_limit = logup.GLM_DYN_LIMIT
    assert logup.GLM_DYN_LIMIT == int(2 ** 31.5)
    d = Domain("dyn", 31, K=2)                       # 2^32 terms > 2^31.5
    d.lookup(7, 0, dynamic=True)
    pq = (ctx.F.zero, ctx.F.one)                     # (numerator 0: the set sums to zero)
    ctx._root(d, 0, pq)
    with pytest.raises(ValueError):
        ctx.check_sets()
    ctx.dyn_limit = None                             # without the bound it passes
    ctx.check_sets()
