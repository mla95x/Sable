"""Per-tuple bound of the GLM main proof's dynamic LogUp sets: a structural check on the verifier's side of the
tiny-model MoE and MLA sub-blocks.

The no-wrap condition of the per-tuple LogUp lemma needs every tuple's read and write counts below p.  A dynamic set
may hold more than p lookups in total (the verifier allows 2^31.5), so the bound must be per tuple.  It holds by
construction when (a) the first component of every dynamic lookup is a ROW column named ti whose evaluation the
verifier computes itself (an R_pub route), so only the rows of token t name tuples whose first component is t, and
(b) every numerator is 1, a public column, or minus a column the domain forces Boolean (b (1 - b) = 0).  Then a tuple
is read at most (rows of one token) times and written at most once, far below p (tiny: at most 2^c rows per token,
logged; full model: k = 8 for the MoE, kp = 512 for the MLA pools).

For every dynamic lookup the verifier proves (TCtx._root with dom.dyn[l], verify mode), this test checks (a) and (b)
and logs the rows per token.  Control (DYN_CONTROL=1): the ti column of every MoE and MLA domain is built with a route
that does not evaluate it (as if it were a committed column): the proofs still verify (the prover is honest), and the
structural check refuses (a), which is what the check is for: without (a) a prover could put any token index on any
row and read one tuple up to the whole set's size.

usage: python -m tests.test_glm_dynsets [moe mla]   (2 GPUs not needed: one card)"""
import os
import sys
from zk.field import P

CONTROL = os.environ.get("DYN_CONTROL") == "1"


def install():
    from zk import glm as GL, llm
    from zk.testctx import TCtx
    seen = []
    pub_routes = set()
    orig_rpub = GL.R_pub

    def rpub(ctx, fn):
        f = orig_rpub(ctx, fn)
        pub_routes.add(f)
        return f
    GL.R_pub = rpub

    if CONTROL:                                   # ti built with a route that evaluates nothing (a committed column)
        for cls in (GL.MoE, GL.MLA):
            orig = cls._pubcol

            def pubcol(self, db, name, *a, _orig=orig, **k):
                if name != "ti":
                    return _orig(self, db, name, *a, **k)
                GL.R_pub = lambda ctx, fn: llm.R_none
                try:
                    return _orig(self, db, name, *a, **k)
                finally:
                    GL.R_pub = rpub
            cls._pubcol = pubcol

    orig_run, orig_root = TCtx.run_domain, TCtx._root

    def run_domain(self, dom, routes):
        self._dyn_routes = getattr(self, "_dyn_routes", {})
        self._dyn_routes[id(dom)] = routes
        return orig_run(self, dom, routes)

    from zk import domain as dm, tables as tb

    def root(self, dom, l, pq):
        tv = dm.tag_value(dom.lookups[l][0])
        # a dynamic set: readers (dynamic=True, or a numerator) and writers (a numerator) under a tag >= DYN0
        if self.mode == "verify" and tv is not None and tv >= tb.DYN0:
            seen.append(check_lookup(dom, l, self._dyn_routes.get(id(dom), {}), pub_routes))
        return orig_root(self, dom, l, pq)
    TCtx.run_domain, TCtx._root = run_domain, root
    return seen


def _single(poly):
    """(column index, coefficient) if poly is c * x_k, else None."""
    if len(poly.t) != 1:
        return None
    (mono, c), = poly.t.items()
    return (mono[0], c) if len(mono) == 1 else None


def _boolean(dom, k):
    """Whether some constraint of dom is +-(x_k - x_k^2), i.e. x_k (1 - x_k) = 0."""
    for z in dom.constraints:
        t = z.t
        if set(t) == {(k,), (k, k)} and (t[(k,)] + t[(k, k)]) % P == 0:
            return True
    return False


def check_lookup(dom, l, routes, pub_routes):
    """(domain, lookup, problems, rows per token) for one dynamic lookup."""
    from zk.domain import ROW
    tag, vals, num = dom.lookups[l]
    bad = []
    s = _single(vals[0]) if vals else None
    if s is None or s[1] != 1:
        bad.append("first component is not a single column")
        rows = None
    else:
        col = dom.cols[s[0]]
        if col.name.split(".")[-1] != "ti" or col.kind != ROW:
            bad.append(f"first component is {col.name} (kind {col.kind}), not the ROW column ti")
        if routes.get(col.name) not in pub_routes:
            bad.append(f"first component {col.name} is not evaluated by the verifier (no R_pub route)")
        rows = 1 << col.c                                       # rows of one token in a ROW c column
    if num is not None:
        c = num.t.get((), None) if set(num.t) <= {()} else None
        sn = _single(num)
        if c is not None:
            if c % P not in (0, 1):
                bad.append(f"numerator constant {c}")
        elif sn is None:
            bad.append("numerator is not 1, a public column or minus a Boolean column")
        else:
            k, coef = sn
            nm = dom.cols[k].name
            if coef == 1 and routes.get(nm) in pub_routes:
                pass                                            # a public 0/1 column (nu)
            elif coef % P == P - 1 and _boolean(dom, k):
                pass                                            # - sel, sel Boolean
            else:
                bad.append(f"numerator {coef} * {nm}: neither public nor minus a Boolean column")
    return dom.name, l, bad, rows


def main(kinds):
    seen = install()
    from tests import test_glm_sub as S
    for kind in kinds:
        n0 = len(seen)
        S.run(kind)
        part = seen[n0:]
        assert part, f"{kind}: no dynamic lookup reached the verifier"
        for name, l, bad, rows in part:
            print(f"{kind}: {name} lookup {l}: rows per token {rows}: {'OK' if not bad else 'REFUSED: ' + '; '.join(bad)}")
        nbad = sum(1 for *_, b, _ in part if b)
        if CONTROL:
            assert nbad == len(part), f"{kind}: the control (ti not evaluated) passed the structural check"
            print(f"{kind} CONTROL: the structural check refuses all {nbad} dynamic lookups (proof verified)")
        else:
            assert nbad == 0, f"{kind}: {nbad} dynamic lookups fail the structural check"
            print(f"{kind}: all {len(part)} dynamic lookups bounded per tuple by construction")


def test_glm_dynsets():
    import subprocess
    for ctl in ("0", "1"):
        subprocess.run([sys.executable, "-m", "tests.test_glm_dynsets", "moe", "mla"], check=True,
                       env=dict(os.environ, DYN_CONTROL=ctl))


if __name__ == "__main__":
    main(sys.argv[1:] or ["moe", "mla"])
