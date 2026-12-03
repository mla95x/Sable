"""Test contexts for sub-protocols: an in-memory commitment that checks every opened claim
against the committed data (instead of the PCS), and a context whose LogUp bookkeeping
only checks lookup tuples against the global table on the host (instead of chunks and the
table side).  Prover and verifier share the MemStore, which stands in for the PCS."""
import hashlib
import numpy as np
import torch
from .field import P, Ext
from .proto import Ctx
from . import tables as tb


class MemStore:
    def __init__(self):
        self.data = {}           # group -> {name: flat int32 tensor (host)}
        self.items = {}
        self.nclaims = 0


class MemPCS:
    def __init__(self, tr, prover, store, cmax=23):
        self.tr, self.prover, self.store, self.cmax = tr, prover, store, cmax

    def declare(self, name, items):
        self.store.items[name] = items

    def _digest(self, name):
        h = hashlib.sha256(name.encode())
        for k in sorted(self.store.data[name]):
            h.update(self.store.data[name][k].numpy().tobytes())
        return h.digest()

    def commit(self, name, tensors=None):
        if self.prover:
            self.store.data[name] = {k: (v.detach().reshape(-1).to(torch.int64) % P).to(torch.int32).cpu()
                                     for k, v in tensors.items()}
        self.tr.absorb(self._digest(name))

    def cap_bytes(self, name):
        return [self._digest(name)]

    def commit_caps(self, name, caps):
        self.tr.absorb(caps[0])

    def open(self, name, claims, tensors=None):
        """claims: [(tensor, pt (D, c), {block: weight (D,)}, value (D,))].  The prover's openings
        carry no values (proto.Ctx.open): every claim is checked at the verifier's opening."""
        E = None
        items = {it[0]: it for it in self.store.items[name]}
        for tname, pt, wb, val in claims:
            if val is None:
                continue
            _, K, c = items[tname][:3]
            data = self.store.data[name][tname].to(torch.int64).numpy() % P
            D = pt.shape[0]
            E = E or Ext(D)
            tot = np.zeros(D, dtype=np.int64)
            for b, w in wb.items():
                blk = data[b << c:(b + 1) << c]
                if blk.size < (1 << c):
                    blk = np.concatenate([blk, np.zeros((1 << c) - blk.size, dtype=np.int64)])
                v = E.mle_eval(blk, pt)
                tot = np.asarray(E.add(tot, E.mul(np.asarray(w, dtype=np.int64) % P, v))) % P
            if not np.array_equal(tot % P, np.asarray(val, dtype=np.int64) % P):
                raise ValueError(f"claim on {name}/{tname} does not match the committed data")
            self.store.nclaims += 1

    def finish(self, provider=None):
        pass


class TCtx(Ctx):
    """Ctx with MemPCS; static lookups are checked against host table columns (tcols, prover)
    and their LogUp sums are not balanced against a table side."""

    def __init__(self, mode, tr, store, D=4, tcols=None, layout=None):
        super().__init__(mode, tr, D)
        self.pcs = MemPCS(tr, mode != "verify", store)
        self.tcols = tcols
        self.layout = layout
        self.assign = {}
        self.checked = 0

    def _root(self, dom, l, pq):
        tag, _, num = dom.lookups[l]
        if dom.dyn[l] or num is not None:
            return super()._root(dom, l, pq)

    def check_sets(self):
        for sid, s in self.dsum.items():
            if s != self.F.zero:
                raise ValueError(f"LogUp: dynamic set {sid} does not sum to zero")

    def run_domain(self, dom, routes):
        if self.mode == "prove" and self.tcols is not None:
            check_tuples(dom, self.tcols, self.layout)
            self.checked += 1
        return super().run_domain(dom, routes)


def _ev(poly, dom, e):
    """Poly over dom's columns at flat entries e (host int64)."""
    n = dom.n
    b, idx = e >> n, e & ((1 << n) - 1)
    out = np.zeros(e.shape, dtype=object) if False else np.zeros(e.shape, dtype=np.int64)
    for mono, c in poly.t.items():
        term = np.full(e.shape, int(c) % P, dtype=np.int64)
        for v in mono:
            col = dom.cols[v]
            data = col.data.cpu().numpy().astype(np.int64) % P if torch.is_tensor(col.data) else col.data
            if col.kind == 0:          # FULL
                ix = e
            elif col.kind == 1:        # ROW
                ix = (idx >> col.c) + (0 if col.shared else (b << (n - col.c)))
            else:                      # COL
                ix = (idx & ((1 << col.c) - 1)) + (0 if col.shared else (b << col.c))
            term = (term * data[ix]) % P
        out = (out + term) % P
    return out


def check_tuples(dom, tcols, layout):
    """Every static lookup tuple of dom (with data) is a row of the table (host columns)."""
    from .sumcheck import FULL, ROW, COL
    assert (FULL, ROW, COL) == (0, 1, 2)
    N = dom.K << dom.n
    e = np.arange(N, dtype=np.int64)
    for li, ((tag, vals, num), dy) in enumerate(zip(dom.lookups, dom.dyn)):
        if dy or num is not None:
            continue
        tg = _ev(tag, dom, e)
        v0 = _ev(vals[0], dom, e)
        bad = np.zeros(N, dtype=bool)
        row = np.zeros(N, dtype=np.int64)
        for t in np.unique(tg):
            m = tg == t
            if int(t) not in layout.ent:
                bad |= m
                continue
            base, lo, size = layout.ent[int(t)]
            r = v0[m] - lo
            ok = (r >= 0) & (r < size)
            bad[m] |= ~ok
            row[m] = np.where(ok, base + r, 0)
        ok = ~bad & (tcols[0][row] == tg)
        for j, vp in enumerate(vals[1:], 1):
            ok &= tcols[1 + j][row] == _ev(vp, dom, e)
        if not ok.all():
            w = int(np.nonzero(~ok)[0][0])
            raise ValueError(f"domain {dom.name}: lookup {li} entry {w} (block {w >> dom.n}) not in table: "
                             f"tag {int(tg[w])} values {[int(_ev(vp, dom, e)[w]) for vp in vals]}")


def host_columns(cols):
    return [c.cpu().numpy().astype(np.int64) % P for c in cols]
