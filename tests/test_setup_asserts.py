"""Setup- and verifier-time checks of two soundness inputs (docs/spec-2026-11-30-setup-asserts.md), on the host:

  logup        the LogUp tuple bound of the budget (paper-zk tab:budget): layer.setup refuses a layer whose LogUp
               identity has more than LOGUP_D_MAX = 2^33.48 lookup slots (or fewer than 103.4 bits with this
               process's grinding); zkl.setup refuses a final layer with D >= 2^26; scripts/outer_cached._setup runs
               the check before reusing a kept layer key
  gp           the commitment properties (GP1)-(GP4) of paper-zk app-proofs ("Mixed lengths"): an opening with final
               level L_f < 2 or a class entering above L_f is refused by layer.setup and by GPCS.finish (prover and
               verifier) before any message; a unit opened before its commitment, opened twice, a commitment or
               opening after the global opening started, or a global opening with an unopened unit is refused; the
               fold plan (oracle levels, class entry levels) is checked by gpcs.check_fold_plan, and zkpcs's
               single-length openings by the same function

Forged circuits are shape-only domains (no witness data: the checks read shapes and lookups only).  layer.setup on a
domain with only witness columns commits nothing, so the code before the change returns a key on the CPU; zkl.setup
is run with the commitment and the writer check stubbed (they need a GPU or witness data), so the code before the
change returns a key there too.  Control: copy this file into a worktree of 2ac8796 and run it; every test fails.

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=. ZK_HASH=poseidon2 python tests/test_setup_asserts.py"""
import os
import pickle
import sys
import tempfile
import traceback
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zk import gpcs                                  # noqa: E402
from zk.sumcheck import FULL                          # noqa: E402
from zk.recur import layer, zkl, writers, zkpcs       # noqa: E402
from zk.transcript import Transcript                  # noqa: E402


class _Patch:
    """Set attributes for the duration of a block."""

    def __init__(self, *triples):
        self.t = triples

    def __enter__(self):
        self.old = [(o, a, getattr(o, a)) for o, a, _ in self.t]
        for o, a, v in self.t:
            setattr(o, a, v)

    def __exit__(self, *e):
        for o, a, v in self.old:
            setattr(o, a, v)


def _refused(f, words):
    """f() must raise a ValueError whose message contains every word; returns the message."""
    try:
        f()
    except ValueError as e:
        msg = str(e)
        assert all(w in msg for w in words), f"refused with another reason: {msg}"
        return msg
    raise AssertionError("accepted")


class _Poly:
    def __init__(self, c):
        self.t = {(): c}

    def degree(self):
        return 0


def _dom(name, n, nlook, K=1, extra_cols=()):
    """A shape-only domain: one witness column of 2^n rows (plus extra (name, c) ROW/COL-free FULL columns of
    another domain size are not possible: extra domains are separate), nlook lookups (constant tag, read)."""
    cols = [NS(name="w", kind=FULL, role="witness", c=0, shared=False, data=None)]
    return NS(name=name, n=n, K=K, merge=False, cols=cols, constraints=[], lookups=[(_Poly(7), [], None)] * nlook,
              dyn=[False] * nlook, arity=lambda: 1)


def _log(lines):
    return lambda m: lines.append(m)


# --------------------------------------------------------------------------------------------- LogUp bound
def test_logup_layer():
    lines = []
    # forged: 6 lookups on 2^31 rows: D = 6 2^31 = 2^33.585 > 2^33.48
    m = _refused(lambda: layer.setup([_dom("big", 31, 6)], writer_check=False), ["LogUp", "lookup slots"])
    print("  layer, D = 6 * 2^31 = 2^33.585:", m)
    # K blocks count: 8 blocks of 2^28 rows, 6 lookups: D = 2^33.585
    m = _refused(lambda: layer.setup([_dom("blk", 28, 6, K=8)], writer_check=False), ["LogUp", "lookup slots"])
    print("  layer, K = 8 blocks of 2^28, 6 lookups:", m)
    # split over two domains (one identity): 3 + 3 lookups on 2^31 rows each
    m = _refused(lambda: layer.setup([_dom("a", 31, 3), _dom("b", 31, 3)], writer_check=False), ["lookup slots"])
    print("  layer, two domains of 3 * 2^31:", m)
    # below the bound: 5 lookups on 2^31 rows (2^33.32) passes the check, D logged
    D, bits = layer.check_shape([_dom("ok", 31, 5)], log=_log(lines))
    assert D == 5 << 31 and bits >= layer.LOGUP_TARGET and layer.LOGUP_LAST[0] == (D, bits), (D, bits)
    print("  layer, D = 5 * 2^31: accepted;", lines[-1])
    # exact boundary of the constant
    layer.check_logup_bound(layer.LOGUP_D_MAX, layer.LOGUP_D_MAX, layer.LOGUP_TARGET, 14, "boundary")
    _refused(lambda: layer.check_logup_bound(layer.LOGUP_D_MAX + 1, layer.LOGUP_D_MAX, layer.LOGUP_TARGET, 14, "b"),
             ["lookup slots"])
    # less grinding than the budget row assumes: 13 bits at D = 5 2^31 give 102.6 < 103.4
    with _Patch((layer, "LOGUP_GRIND", 13)):
        m = _refused(lambda: layer.check_shape([_dom("ok", 31, 5)]), ["grinding", "103.4"])
    print("  layer, 13-bit grinding at D = 5 * 2^31:", m)
    assert abs(layer.LOGUP_D_MAX - 2 ** 33.48) < 1 and layer.logup_bits(layer.LOGUP_D_MAX, 14) >= 103.4


def _zkl_setup(doms):
    """zkl.setup with the writer check and the fixed-vector commitment stubbed (witness data, GPU)."""
    with _Patch((writers, "check", lambda *a, **k: {}),
                (zkpcs.PointPCS, "commit", lambda self, *a, **k: b"\0" * 32)):
        return zkl.setup(doms, hash="poseidon2")


def test_logup_final():
    # forged: 64 lookups on a domain extended to 2^20 rows: D = 2^26
    m = _refused(lambda: _zkl_setup([_dom("fbig", 19, 64)]), ["final layer", "lookup slots"])
    print("  final layer, D = 64 * 2^20 = 2^26:", m)
    vk = _zkl_setup([_dom("fok", 19, 63)])
    assert vk["fcap"] is not None and zkl.LOGUP_LAST[0][0] == 63 << 20, zkl.LOGUP_LAST
    print(f"  final layer, D = 63 * 2^20: accepted ({zkl.LOGUP_LAST[0][1]:.3f} bits)")


def test_logup_kept():
    """scripts/outer_cached._setup with a kept layer key checks the bound before reusing it."""
    from scripts import outer_cached as oc
    from zk.recur import codeid
    with tempfile.TemporaryDirectory() as d:
        vkp = os.path.join(d, "vk.pkl")
        pickle.dump((codeid.code_id(), {}, "digest"), open(vkp, "wb"))
        m = _refused(lambda: oc._setup([_dom("big", 31, 6)], vkp=vkp), ["LogUp", "lookup slots"])
        print("  kept layer key, D = 2^33.585:", m)
        vk, how = oc._setup([_dom("ok", 31, 5)], vkp=vkp)
        assert how == "kept"


# --------------------------------------------------------------------------------------------- GP1-GP4
def test_gp_layout():
    m = _refused(lambda: gpcs.check_layout([5, 6]), ["L_f", "GP4"])
    print("  classes {5, 6} (NV = 6, L_f = 1):", m)
    m = _refused(lambda: gpcs.check_layout([4, 10]), ["GP2"])
    print("  class 4 under NV = 10 (enters at level 6 > L_f = 5):", m)
    assert gpcs.check_layout([5, 7]) == (7, 2) and gpcs.check_layout([23, 5]) == (23, 18)


def test_gp_setup():
    # prover setup: a layer whose proof opens columns of at most 2^6 entries
    m = _refused(lambda: layer.setup([_dom("tiny", 6, 0)], writer_check=False), ["L_f", "GP4"])
    print("  layer.setup, one domain of 2^6 rows:", m)
    # prover setup: a class below FLOG (CMIN lowered to 3) next to a 2^10 column
    with _Patch((gpcs, "CMIN", 3)):
        m = _refused(lambda: layer.setup([_dom("big", 10, 0), _dom("sm", 3, 0)], writer_check=False), ["GP2"])
    print("  layer.setup, CMIN = 3, classes {3, 10}:", m)


def test_gp_plan():
    NV, cl = 12, [5, 9, 12]
    FL = NV - gpcs.FLOG
    join = {NV - c: [c] for c in cl}
    gpcs.check_fold_plan(NV, cl, FL, gpcs.oracle_levels(FL), join)
    bad = [("an odd oracle level", dict(olv=[2, 3, 4, 6]), "GP4"),
           ("an oracle at L_f", dict(olv=[2, 4, 6, 7]), "GP4"),
           ("a missing oracle", dict(olv=[2, 6]), "GP4"),
           ("a class never added", dict(join={NV - c: [c] for c in cl[1:]}), "GP2"),
           ("a class added twice", dict(join={**join, 1: [9]}), "GP2"),
           ("a class at the wrong level", dict(join={0: [12], 4: [9], 7: [5]}), "GP2"),
           ("a final level below NV - FLOG", dict(FL=FL - 1), "GP4")]
    for what, kw, gp in bad:
        a = dict(NV=NV, classes=cl, FL=FL, olv=gpcs.oracle_levels(FL), join=join)
        a.update(kw)
        if "FL" in kw and "olv" not in kw:
            a["olv"] = gpcs.oracle_levels(a["FL"])
        _refused(lambda: gpcs.check_fold_plan(a["NV"], a["classes"], a["FL"], a["olv"], a["join"]), [gp])
        print(f"  fold plan with {what}: refused")
    # zkpcs single-length openings: L_f = L - FLOG >= 2 and above the start level (Libra: 1)
    gpcs.check_fold_plan(10, [], 5, gpcs.oracle_levels(5, 1), {}, start=1, flog=zkpcs.FLOG)
    _refused(lambda: gpcs.check_fold_plan(6, [], 1, [], {}, start=0, flog=zkpcs.FLOG), ["GP4"])
    _refused(lambda: gpcs.check_fold_plan(10, [], 5, [2], {}, start=1, flog=zkpcs.FLOG), ["GP4"])
    print("  zkpcs: L = 6 (L_f = 1) and a missing oracle: refused")


def _ver(units, caps=1):
    """A GPCS verifier over units {name: items} on a transcript holding fake cap messages."""
    tv = Transcript(b"gpcs", 4, msgs=[b"\0" * 32 * 4] * (caps * len(units)))
    pv = gpcs.GPCS(tv, False, cmax=10, queries=4, grind=0)
    for u, it in units.items():
        pv.declare(u, it)
    return pv


def test_gp_verifier():
    claims = []
    # GP1: opened before its commitment
    pv = _ver({"u": [("a", 1, 9)]})
    m = _refused(lambda: pv.open("u", claims), ["GP1"])
    print("  open before commit:", m)
    # GP1: a second opening (the first one's record in place)
    pv = _ver({"u": [("a", 1, 9)]})
    pv.commit("u")
    pv.ucs[("u", 9)] = NS()
    m = _refused(lambda: pv.open("u", claims), ["GP1", "second"])
    print("  second open:", m)
    # GP1: the global opening with a unit not opened (was an assert, dropped by python -O)
    pv = _ver({"u": [("a", 1, 9)], "v": [("b", 1, 8)]})
    pv.commit("u")
    pv.commit("v")
    pv.ucs[("u", 9)] = NS()
    m = _refused(lambda: pv.finish(), ["GP1"])
    print("  finish with an unopened unit:", m)
    # GP4: the verifier's global opening over columns of at most 2^6 entries, before any message is read
    pv = _ver({"u": [("a", 1, 6)]})
    pv.commit("u")
    pv.ucs[("u", 6)] = NS()
    pos = pv.tr.pos
    m = _refused(lambda: pv.finish(), ["L_f", "GP4"])
    assert pv.tr.pos == pos
    print("  verifier finish with NV = 6:", m)
    # GP2: a commitment or an opening after the global opening started
    pv = _ver({"u": [("a", 1, 9)], "v": [("b", 1, 8)]})
    pv.commit("u")
    pv.final = True
    m = _refused(lambda: pv.commit("v"), ["GP2"])
    print("  commit after finish started:", m)
    m = _refused(lambda: pv.open("u", claims), ["GP2"])
    print("  open after finish started:", m)
    # GP1: a second commitment (caps replaced after they were sent)
    pv = _ver({"u": [("a", 1, 9)]}, caps=2)
    pv.commit("u")
    m = _refused(lambda: pv.commit("u"), ["GP1", "second commitment"])
    print("  second commit:", m)
    # GP1: a member of a merged set opened before the set's last member is committed (its caps not yet sent)
    pv = _ver({"u": [("a", 1, 9)], "v": [("b", 1, 8)]})
    pv.merge(["u", "v"])
    pv.commit("u")
    m = _refused(lambda: pv.open("u", claims), ["GP1", "before its commitment"])
    print("  merged set, open before the last member's commit:", m)
    # GP1: a segment closed twice
    pv = _ver({"u": [("a", 1, 9)]})
    pv.segment_decl(["u"])
    pv.commit("u")
    pv.ucs[("u", 9)] = NS()
    pv.segs.append(gpcs.SEG(["u"], [("u", 9)]))
    m = _refused(lambda: pv.segment(0), ["GP1", "twice"])
    print("  segment closed twice:", m)


def test_logup_verifiers():
    """The verifiers check the bound themselves (a key from an unchecked setup): layer.verify and zkl.verify refuse
    before reading any message."""
    tv = Transcript(b"t", 4, msgs=[])
    m = _refused(lambda: layer.verify(tv, [_dom("big", 31, 6)], {}, {}), ["LogUp", "lookup slots"])
    print("  layer.verify, D = 2^33.585:", m)
    doms = [_dom("fbig", 19, 64)]
    vk = {"ext": [True], "fcap": b"\0" * 32, "hash": "poseidon2", "params": zkl._params({}),
          "struct": zkl.structure(doms, {})}
    tv = Transcript(b"t", 4, msgs=[])
    m = _refused(lambda: zkl.verify(tv, doms, vk, {}), ["final layer", "lookup slots"])
    print("  zkl.verify, D = 2^26:", m)


if __name__ == "__main__":
    res = {}
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            print(name, flush=True)
            try:
                f()
                res[name] = "PASS"
            except Exception as e:          # noqa: BLE001 (the control run reports every failure)
                res[name] = "FAIL"
                print("  FAIL:", "".join(traceback.format_exception_only(type(e), e)).strip()[:400], flush=True)
    print("RESULT", res)
    sys.exit(0 if all(v == "PASS" for v in res.values()) else 1)
