"""Proof of F_O for GLM-5.3-Flash (glm_model.py).

Per layer l the units are the two mHC sub-blocks (s = 'a' for the token mixer, 'f' for the
MLP / MoE), each with
  hc   mHC pre: Requant8 + NormScale of the 4 flattened streams, 24 logits (12-bit SatShift),
       pre / post (sigmoid table), comb (exp table, row max by a product constraint),
       40 Sinkhorn stages (Div), the collapse x = round(sum_i pre_i X_i / 2^14) on 12-bit
       limbs, and the sub-block's RMSNorm of x                                       G_{p}hc
  ...  the mixer (KDA / MLA) or the MLP / MoE, ending in the output y as 12-bit limbs
  mix  X'_j = sat(round((sum_i 2 C_ij X_i + post_j y) / 2^14)) on limbs               G_{p}mix
Streams are committed as 12-bit limbs (Xh, Xl) of a (T x 4d) row-major tensor; the first
sub-block reads the embedding (one committed high limb, the low limb is virtual).
The prove pass visits units in reverse forward order (llm.py)."""
import functools
import itertools
import math
import numpy as np
import torch
from .field import P, fred
from .poly import Poly
from .sumcheck import Tab, FULL, ROW, COL, Prog
from .proto import nbits, const_pt, cat, eq_point
from . import tables as tb
from . import gtables as gt
from . import glm_model as G
from . import gadgets as gd
from . import glmpub
import os
from . import llm as _llm
from .domain import Domain
from .llm import (domain_batch, R_blk, R_virt, R_pub, f32, rm, INV2, matmul, combine_blocks, check_eq,
                  oh_check, mle_host, mle_pub, log2, sr_pack, SR_F, SRA_F, SRX_F, RQ_F)

HALF = INV2
SK_BATCH = 8            # Sinkhorn stages per merged domain (24 lookups)
# witnesses of long sequences: the largest tensors are built in blocks and parked in pinned host memory
# (glmproof sets PARK when layer witnesses live on the host); self-checks against glm_model above CHECK_T
PARK = False
CHECK_T = 4096


class HostPool:
    """Pinned host memory handed out in order and reset as a whole (chunks are kept, so later
    layers allocate no pinned memory).  WITPOOL holds a layer's witness (reset per layer), TENPOOL a
    unit's committed tensors (reset per tensors() call: no caller keeps them)."""
    CHUNK = 8 << 30

    def __init__(self):
        self.chunks, self.offs = [], []
        self._res = None

    def reserve(self, nbytes):
        """Allocate chunks for nbytes in a background thread (pinning is slow: ~5 GB/s); take() waits for it."""
        import threading
        dev = torch.cuda.current_device()

        def run():
            torch.cuda.set_device(dev)
            while sum(c.numel() for c in self.chunks) < nbytes:
                self.chunks.append(G.pinned_empty((self.CHUNK,), torch.uint8))
                self.offs.append(0)
        self._res = threading.Thread(target=run, daemon=True)
        self._res.start()

    def _wait(self):
        if self._res is not None:
            self._res.join()
            self._res = None

    def reset(self):
        self._wait()
        self.offs = [0] * len(self.chunks)

    def take(self, nbytes):
        """First fit over the chunks (a large request does not strand the rest of a chunk)."""
        self._wait()
        nbytes = (nbytes + 255) & ~255
        for i, ch in enumerate(self.chunks):
            if self.offs[i] + nbytes <= ch.numel():
                v = ch[self.offs[i]:self.offs[i] + nbytes]
                self.offs[i] += nbytes
                return v
        self.chunks.append(G.pinned_empty((max(self.CHUNK, nbytes),), torch.uint8))
        self.offs.append(nbytes)
        return self.chunks[-1][:nbytes]

    def release(self):
        """Drop the chunks (unregistered and returned to the system once collected): a long-running prover
        lends the host memory to other work between proofs; reserve() again before the next proof."""
        self._wait()
        self.chunks, self.offs = [], []

    def tensor(self, shape, dtype):
        n = 1
        for x in shape:
            n *= x
        nb = n * torch.empty((), dtype=dtype).element_size()
        return self.take(nb)[:nb].view(dtype).view(shape)


WITPOOL, TENPOOL = HostPool(), HostPool()



def _same_point(a, b):
    """Two claim points the verifier took from its own accumulators are the same point (a check of the verifier's
    bookkeeping: the coordinates are its challenge draws and fixed bits, not prover messages); compared as host ints,
    outside the recorder's array_equal hook, which would equate plain copies."""
    return [int(x) for x in np.ravel(np.asarray(a))] == [int(x) for x in np.ravel(np.asarray(b))]

def reserve_pools(T):
    """Start allocating the host pools a layer of a T-token proof needs (measured at T = 16384: witness
    ~72 GiB, committed tensors ~24 GiB; ZK_POOL_GB='wit,ten' overrides), in the background."""
    env = os.environ.get("ZK_POOL_GB")
    w, t = (float(x) for x in env.split(",")) if env else (72 * T / 16384, 24 * T / 16384)
    WITPOOL.reserve(int(w * 2 ** 30))
    TENPOOL.reserve(int(t * 2 ** 30))
SPLITPOOL = TENPOOL     # DB._split_data's slices live within one domain run, committed tensors between a
                        # unit's tensors() and its commit / open: never at once


_INTS = (torch.int8, torch.int16, torch.int32)
# fewer host reads in witness building with the same values (_minmax_host, _field_range, p2_dev,
# eq_pair_weights' index upload).  ZK_SYNC_BATCH=0: one read per value (A/B).
SYNC_BATCH = os.environ.get("ZK_SYNC_BATCH", "1") != "0"


def _narrow(lo, hi):
    """The narrowest of int8 / int16 / int32 holding [lo, hi] (None: none does)."""
    for st in _INTS:
        ii = torch.iinfo(st)
        if ii.min <= lo and hi <= ii.max:
            return st
    return None


class HostT:
    """A witness tensor in pinned host memory (HostPool), integer values stored in the narrowest of
    int8 / int16 / int32 that holds them; glmproof.HostWit returns it on the GPU in its dtype."""
    __slots__ = ("t", "dt")

    def __init__(self, t, dt=torch.int64):
        self.t, self.dt = t, dt

    @staticmethod
    def empty(shape, st=torch.int32):
        return HostT(WITPOOL.tensor(shape, st))

    @staticmethod
    def of(x):
        """A host copy of the GPU tensor x (asynchronous; synchronize before the pool is reused)."""
        st = x.dtype
        if st in (torch.int64, torch.int32, torch.int16) and x.numel():
            lo, hi = _minmax_host(x)
            st = _narrow(lo, hi) or st
        h = WITPOOL.tensor(tuple(x.shape), st)
        h.copy_(x.to(st) if st != x.dtype else x, non_blocking=True)
        return HostT(h, x.dtype)

    def put(self, sl, x):
        """Store the GPU block x at index sl, the host tensor widened first when x does not fit it."""
        lo, hi = _minmax_host(x)
        st = _narrow(lo, hi)
        assert st is not None, (lo, hi)
        if torch.iinfo(st).bits > torch.iinfo(self.t.dtype).bits:
            torch.cuda.current_stream().synchronize()
            t = WITPOOL.tensor(tuple(self.t.shape), st)
            t.copy_(self.t)
            self.t = t
        self.t[sl].copy_(x.to(self.t.dtype))


def _minmax_host(x):
    """(min, max) of the tensor x as host ints, in one device-to-host read."""
    if not SYNC_BATCH:
        return tuple(int(v) for v in torch.aminmax(x))
    lo, hi = torch.aminmax(x)
    return tuple(torch.stack([lo, hi]).tolist())


def _field_range(f, step=1 << 28):
    """(lo, hi) of the signed representatives of the int32 field values f (flat), at least (0, 0), by chunks of
    step entries with one device-to-host read for all chunks (SYNC_BATCH; else two per chunk)."""
    H = P // 2
    if not SYNC_BATCH:
        lo, hi = 0, 0
        for i in range(0, f.numel(), step):
            b = f[i:i + step]
            hi = max(hi, int(torch.where(b <= H, b, 0).max()))
            lo = min(lo, int(torch.where(b > H, b, P).min()) - P)
        return lo, hi
    hs, ls = [], []
    for i in range(0, f.numel(), step):
        b = f[i:i + step]
        hs.append(torch.where(b <= H, b, 0).max().to(torch.int64))
        ls.append(torch.where(b > H, b, P).min().to(torch.int64))
    if not hs:
        return 0, 0
    v = torch.stack(hs + ls).tolist()
    n = len(hs)
    return min([0] + [x - P for x in v[n:]]), max([0] + v[:n])


def big_buffer(shape, dev, st=torch.int32):
    """A whole-T witness tensor filled block by block: parked on the host (stored as st, widened
    if a block needs it), or on the GPU."""
    return HostT.empty(shape, st) if PARK else torch.empty(shape, dtype=torch.int64, device=dev)


def put_block(buf, sl, x):
    if isinstance(buf, HostT):
        buf.put(sl, x)
    else:
        buf[sl] = x


SMALL = int(os.environ.get("ZK_SMALL", str(1 << 20)))   # tensors below this many bytes stay on the GPU when parked


def park_value(x):
    """x (a witness entry: tensor, dict, list) with its large GPU tensors copied to host memory."""
    if torch.is_tensor(x):
        return HostT.of(x) if x.is_cuda and x.numel() * x.element_size() >= SMALL else x
    if isinstance(x, dict):
        return type(x)({k: park_value(v) for k, v in dict.items(x)})
    if isinstance(x, (list, tuple)):
        return type(x)(park_value(v) for v in x)
    return x


def park(W, *keys):
    """With PARK: move the witness entries W[k] to host memory.  Their GPU memory is freed once no
    local variable refers to the tensors any more."""
    if PARK:
        for k in keys:
            W[k] = park_value(W[k])
        torch.cuda.current_stream().synchronize()


# a unit's committed tensors stay on the GPU up to this many bytes per tensors() call (and the room left
# less TEN_MARGIN): the PCS reads them there, without the round trip through TENPOOL
TEN_GPU = float(os.environ.get("ZK_TEN_GPU_GB", "12")) * 2 ** 30
TEN_MARGIN = float(os.environ.get("ZK_TEN_GPU_MARGIN_GB", "36")) * 2 ** 30   # left for the witness entries tensors() reads
_TEN_KEEP = [0]


def _gpu_room():
    """Bytes this process may still allocate on the GPU (its memory fraction and the device's free memory)."""
    dev = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(dev).total_memory
    frac = torch.cuda.get_per_process_memory_fraction(dev) if hasattr(torch.cuda, "get_per_process_memory_fraction") else 1.0
    alloc = torch.cuda.memory_allocated()
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - alloc
    return min(int(frac * total) - alloc, free)


def _keep_gpu(nbytes):
    """Charge nbytes to the current tensors() call's GPU budget; False when it is spent or the GPU's room
    (now) less TEN_MARGIN does not hold it."""
    if nbytes > _TEN_KEEP[0] or nbytes > _gpu_room() - TEN_MARGIN:
        return False
    _TEN_KEEP[0] -= nbytes
    return True


def tcat(xs):
    """torch.cat of a committed tensor's pieces (some may be kept on the GPU, the rest in TENPOOL): mixed
    pieces are all moved to TENPOOL first."""
    if len(set(x.is_cuda for x in xs)) > 1:
        xs = [to_pool(x, TENPOOL) if x.is_cuda else x for x in xs]
    if xs and not xs[0].is_cuda and _SPEC["on"]:
        torch.cuda.current_stream().synchronize()     # the pieces' copies to TENPOOL are asynchronous
    if xs and not xs[0].is_cuda:
        # into TENPOOL: a plain torch.cat is pageable memory, which the PCS then copies at a fraction of the speed
        dt = functools.reduce(torch.promote_types, (x.dtype for x in xs))
        out = TENPOOL.tensor((sum(x.shape[0] for x in xs),) + tuple(xs[0].shape[1:]), dt)
        return torch.cat(xs, out=out)
    return torch.cat(xs)


def _to_tenpool(t):
    """A committed tensor (int32 field layout) moved to TENPOOL when large (synchronous: the unit's
    host-side code may read it at once), as int8 / int16 signed representatives when they fit
    (gpcs.on_dev maps them back to field values); kept on the GPU within the budget (_keep_gpu)."""
    if not (torch.is_tensor(t) and t.is_cuda and t.numel() * t.element_size() >= SMALL):
        return t
    if _keep_gpu(t.numel() * t.element_size()):
        return t
    return to_pool(t, TENPOOL, spec=True)


_INT_TYPES = (torch.int64, torch.int32, torch.int16, torch.int8)


def _host_ints(x):
    """f32(x) as a TENPOOL tensor of small signed integers (row-major x, flat) when x is a large integer
    GPU tensor that fits int16: one range check and one narrowing copy, no field pass (gpcs.on_dev
    reduces mod P).  None otherwise."""
    if not (x.is_cuda and x.dtype in _INT_TYPES and x.numel() * 4 >= SMALL):
        return None
    key = _spec_key("ints", x)
    _SPEC["last"] = key                         # to_pool of this piece (its int32 path) keys on it
    st = _SPEC["types"].get(key, False) if key is not None else False
    if st is False:                             # not seen: read the range (a sync)
        lo, hi = _minmax_host(x)
        st = _narrow(lo, hi)
        if st not in (torch.int8, torch.int16):
            st = None
        if key is not None:
            _SPEC["types"][key] = st
        spec = False
    else:
        spec = True
    if st is None:                              # stored int32 means field values (gpcs.on_dev passes them)
        return None
    d = torch.empty(tuple(x.shape), dtype=st, device=x.device)
    d.copy_(x)
    if spec:                                    # checked once, at the end of the tensors() call
        _SPEC["checks"].append((key, (d == x).all().reshape(1)))
    if _keep_gpu(d.numel() * d.element_size()):
        return d.view(-1)
    h = TENPOOL.tensor((x.numel(),), st)
    h.copy_(d.view(-1), non_blocking=spec)
    return h


def _pool_slices(v, pool):
    """Pinned host copies of the slices v[:, j] (a domain column's sub-domain slices) in pool, all in
    the storage type of the whole column (to_pool's narrowing, one range read per column instead of
    one per slice; the copies are asynchronous: readers go through the stream)."""
    st = v.dtype
    H, f = P // 2, v.reshape(-1)
    if st == torch.int32:
        lo, hi = _field_range(f)
        st = _narrow(lo, hi) or st
    out = []
    for j in range(v.shape[1]):
        x = v[:, j]
        h = pool.tensor(tuple(x.shape), st)
        h.copy_(x if st == v.dtype else torch.where(x > H, x - P, x).to(st), non_blocking=True)
        out.append(h.view(-1) if x.dim() == 1 else h)
    return out


def to_pool(t, pool, spec=False):
    """A pinned host copy of the GPU tensor t in pool; int32 field values as int8 / int16 signed
    representatives when they fit (f32 maps them back).  spec: the piece of the last _host_ints call
    (its storage type may be guessed, see _SPEC)."""
    st = t.dtype
    key = ("pool", _SPEC.get("last"), tuple(t.shape), t.dtype) if spec and _SPEC["on"] and _SPEC.get("last") else None
    spec = key is not None and key in _SPEC["types"]
    if spec:
        st = _SPEC["types"][key]
    elif st == torch.int32:
        lo, hi = _field_range(t.reshape(-1))
        st = _narrow(lo, hi) or st
        if key is not None:
            _SPEC["types"][key] = st
    h = pool.tensor(tuple(t.shape), st)
    if st == t.dtype:
        h.copy_(t, non_blocking=spec)
    else:
        f, hf, H, step = t.reshape(-1), h.reshape(-1), P // 2, 1 << 28
        for i in range(0, f.numel(), step):
            b = f[i:i + step]
            n = torch.where(b > H, b - P, b)
            d = n.to(st)
            if spec:                            # the field values fit st (checked at the end of tensors())
                _SPEC["checks"].append((key, (d == n).all().reshape(1)))
            hf[i:i + step].copy_(d, non_blocking=spec)
    return h


# Speculative narrowing inside host_tensors: a committed tensor's piece gets the storage type its key
# (unit class, position in the tensors() call, shape, dtype) had the last time, without reading its
# range (a sync per piece); every guess is checked on the GPU and read once when tensors() ends, and
# a call with a wrong guess is redone without guesses.  ZK_SPEC_NARROW=0: off.
SPEC_NARROW = bool(int(os.environ.get("ZK_SPEC_NARROW", "1")))
_SPEC = {"on": False, "prefix": None, "k": 0, "types": {}, "checks": [], "last": None}


_WIDER = {torch.int8: torch.int16, torch.int16: None}       # _host_ints: None = int32 field values
_WIDER_POOL = {torch.int8: torch.int16, torch.int16: torch.int32}


def _spec_key(kind, x):
    if not _SPEC["on"]:
        return None
    _SPEC["k"] += 1
    return (_SPEC["prefix"], kind, _SPEC["k"], tuple(x.shape), x.dtype)


def host_tensors(fn):
    """Decorates a unit's tensors(): with PARK its committed tensors are produced one by one, kept on the
    GPU while they fit TEN_GPU, then into pinned host memory (the PCS streams their columns to the GPU)."""
    def wrapper(self):
        if not PARK:
            return fn(self)
        g = globals()
        r0, f0 = g["rm"], g["f32"]
        TENPOOL.reset()
        _TEN_KEEP[0] = max(0, min(TEN_GPU, _gpu_room() - TEN_MARGIN))

        def rm_(X, cb):
            T_, N = X.shape
            h = _host_ints(X.reshape(T_, N >> cb, 1 << cb).permute(1, 0, 2))
            return _to_tenpool(r0(X, cb)) if h is None else h

        def f32_(x):
            h = _host_ints(x)
            return _to_tenpool(f0(x)) if h is None else h
        g["rm"], g["f32"] = rm_, f32_
        try:
            for attempt in range(2):
                unit = getattr(self, "p", "").split(".", 1)[-1]           # e.g. "a." / "f.": the layer number dropped
                _SPEC.update(on=SPEC_NARROW and attempt == 0, prefix=(type(self).__name__, unit, fn.__name__), k=0,
                             checks=[], last=None)
                out = fn(self)
                checks, _SPEC["checks"] = _SPEC["checks"], []
                if not checks:
                    return out
                ok = torch.cat([c for _, c in checks]).cpu()       # one sync for the call
                if bool(ok.all()):
                    return out
                bad = [key for (key, _), v in zip(checks, ok.tolist()) if not v]
                print(f"[spec] {type(self).__name__}.{fn.__name__}: {len(bad)} narrowing guesses wrong, redone",
                      flush=True)
                for key in bad:                     # widen the wrong guesses (a wider type always holds), redo
                    cur = _SPEC["types"].get(key)
                    _SPEC["types"][key] = (_WIDER_POOL.get(cur, torch.int32) if key[0] == "pool" else _WIDER.get(cur))
                del out
                TENPOOL.reset()
                _TEN_KEEP[0] = max(0, min(TEN_GPU, _gpu_room() - TEN_MARGIN))
        finally:
            _SPEC.update(on=False, checks=[])
            g["rm"], g["f32"] = r0, f0
            _TEN_KEEP[0] = 0
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


def self_check(T):
    return T <= CHECK_T or os.environ.get("ZK_CHECK") == "1"
# per-domain memory budget: a larger unmerged domain is proved as 2^s sub-domains over the top s bits
# of its in-block index (LogUp-GKR ~64 B per lookup entry, columns 4 B per entry)
DOM_BUDGET = float(os.environ.get("ZK_DOM_GB", "24")) * 2 ** 30
# commit pass: a split domain's counted columns are cut into sub-domains on the GPU when they fit this
COUNT_BUDGET = float(os.environ.get("ZK_COUNT_GB", "16")) * 2 ** 30


class DB(_llm.DB):
    """llm.DB that splits an oversized domain into sub-domains (same columns and relations; sub-domain
    j holds the entries whose top s in-block index bits are j, and its claims are routed at points
    extended by those bits).  The split depends on the shape only, so prover and verifier agree.
    Column data is produced when the domain runs; a split domain's columns are produced one at a
    time and parked in host memory as sub-domain slices."""

    def __init__(self, ctx, name, n, K=1, merge=False):
        super().__init__(ctx, name, n, K, merge)
        self._data = {}

    def lazy(self):
        """Large domains (which may split) produce their columns at run(); others at col(), as llm.DB.
        ZK_DB_LAZY=1 makes every domain lazy (a test that no column data depends on later state)."""
        if os.environ.get("ZK_DB_LAZY") == "1":
            return True
        return 64 * (self.dom.K << self.dom.n) * 8 >= DOM_BUDGET

    def count_only(self):
        """The commit pass only counts the static lookups: their columns alone are produced (at run())."""
        return self.ctx.P and self.ctx.mode == "commit" and not os.environ.get("ZK_DEBUG")

    def col(self, name, data, route, kind=FULL, c=0, shared=False):
        if not (self.ctx.P and (self.lazy() or self.count_only())):
            return super().col(name, data, route, kind, c, shared)
        v = self.dom.col(name, None, kind, c, shared)
        self.routes[name] = route
        self._data[len(self.dom.cols) - 1] = data
        return v

    def _materialize(self):
        for i, data in self._data.items():
            self.dom.cols[i].data = data() if callable(data) else data
        self._data = {}

    def split_bits(self):
        dom = self.dom
        if dom.merge:
            return 0
        N = dom.K << dom.n
        need = 64 * max(1, len(dom.lookups)) * N + 4 * len(dom.cols) * N
        s = 0
        while need > DOM_BUDGET * (1 << s):
            s += 1
        if s == 0:
            return 0
        cmax = max([c.c for c in dom.cols if c.kind in (ROW, COL)] + [0])
        return max(0, min(s, dom.n - max(cmax, 2)))

    def run(self):
        s = self.split_bits()
        if self.count_only():
            used = tb.count_cols(self.dom)
            self._data = {i: d for i, d in self._data.items() if i in used}
            if s == 0:                     # tables.count produces the columns it reads
                for i, d in self._data.items():
                    self.dom.cols[i].data = d
                self._data = {}
                return super().run()
            if 4 * (self.dom.K << self.dom.n) * len(self._data) <= COUNT_BUDGET:
                parts = self._split_dev(s)
                for j in range(1 << s):
                    sub, routes = self.subdomain(j, s, parts)
                    self.ctx.run_domain(sub, routes)
                    del sub
                return
        elif s == 0:
            self._materialize()
            return super().run()
        parts = self._split_data(s) if self._data or self.count_only() else self._eager_parts(s)
        for j in range(1 << s):            # sub-domains run at once (a domain batch would merge them back)
            sub, routes = self.subdomain(j, s, parts)
            self.ctx.run_domain(sub, routes)
            del sub

    def _split_data(self, s):
        """Per column: the 2^s sub-domain slices (host copies for full / row columns), produced one
        column at a time."""
        dom = self.dom
        n2 = dom.n - s
        parts = {}
        torch.cuda.current_stream().synchronize()        # the previous split's uploads are done
        SPLITPOOL.reset()
        for i, data in self._data.items():
            col = dom.cols[i]
            d = data() if callable(data) else data
            if col.kind in (FULL, ROW):
                w = n2 - (col.c if col.kind == ROW else 0)
                parts[i] = _pool_slices(d.reshape(-1, 1 << s, 1 << w), SPLITPOOL)
            else:
                parts[i] = d
            del d
        self._data = {}
        return parts

    def _split_dev(self, s):
        """_split_data with the sub-domain slices as GPU views (columns produced at once)."""
        n2 = self.dom.n - s
        parts = {}
        for i, data in self._data.items():
            col = self.dom.cols[i]
            d = data() if callable(data) else data
            if col.kind in (FULL, ROW):
                w = n2 - (col.c if col.kind == ROW else 0)
                v = d.reshape(-1, 1 << s, 1 << w)
                parts[i] = [v[:, j] for j in range(1 << s)]
            else:
                parts[i] = d
        self._data = {}
        return parts

    def _eager_parts(self, s):
        """_split_data for columns already produced (a domain that was not lazy)."""
        self._data = {i: col.data for i, col in enumerate(self.dom.cols) if col.data is not None}
        for col in self.dom.cols:
            col.data = None
        return self._split_data(s)

    def subdomain(self, j, s, parts):
        dom, ctx = self.dom, self.ctx
        n2 = dom.n - s
        sub = Domain(f"{dom.name}#s{j}", n2, dom.K, dom.merge)
        bits = [(j >> i) & 1 for i in range(s)]
        routes = {}
        for i, col in enumerate(dom.cols):
            d = parts.get(i)
            if isinstance(d, list):
                d = d[j].cuda(non_blocking=True).reshape(-1)
                if d.dtype != torch.int32:                  # narrowed by to_pool
                    d = f32(d)
            sub.col(col.name, d, col.kind, col.c, col.shared, col.role)
            r = self.routes[col.name]
            if col.kind == COL:
                routes[col.name] = r
            else:
                routes[col.name] = (lambda pt, vals, r=r: r(cat(pt, const_pt(ctx.D, bits)), vals))
        sub.lookups = list(dom.lookups)
        sub.dyn = list(dom.dyn)
        sub.constraints = list(dom.constraints)
        return sub, routes


# =================================================================== helpers
def wl(Wn, cbi, cbo):
    """Weight (Nin x Nout) -> blocks (tb, ob), in-block (o' low, t' high) (llm.weight_tensors)."""
    Nin, Nout = Wn.shape
    Ki, Ko = Nin >> cbi, Nout >> cbo
    return f32(Wn.reshape(Ki, 1 << cbi, Ko, 1 << cbo).permute(0, 2, 1, 3))


KC_PAD = 1     # SatShift shift of the 8 padding logit columns (zero accumulators: any k >= 1 holds;
               # kc + Eh must stay within the 24-bit range tables)


def hc32(X, fill=0):
    """mHC columns (24: pre, post, comb) -> 32: pre, post at 0..7, comb at 16..31 (aligned)."""
    out = torch.full((X.shape[0], 32), fill, dtype=X.dtype, device=X.device)
    out[:, :8] = X[:, :8]
    out[:, 16:32] = X[:, 8:24]
    return out


def pad_cols(X, n):
    """(T, m) -> (T, n) zero padded."""
    if X.shape[1] == n:
        return X
    out = torch.zeros((X.shape[0], n), dtype=X.dtype, device=X.device)
    out[:, :X.shape[1]] = X
    return out


def half_pt(D, k):
    """k coordinates equal to 1/2 (a sum over k Boolean variables is 2^k times the MLE there)."""
    return const_pt(D, [HALF] * k)


class BlockVals(np.ndarray):
    """Claimed values (D, K) of which only blocks [k0, k1) are claimed (the others are zeros); routes and
    consumers that see one restrict themselves to those blocks."""

    @staticmethod
    def of(vals_g, k0, K):
        out = np.zeros((vals_g.shape[0], K), dtype=np.int64)
        out[:, k0:k0 + vals_g.shape[1]] = np.asarray(vals_g, dtype=np.int64)
        out = out.view(BlockVals)
        out.blocks = (k0, k0 + vals_g.shape[1])
        out.src = vals_g                 # the claimed blocks themselves (a recorded verifier keeps their provenance)
        return out


# a one-hot gather over more entries is proved by aligned groups of blocks (gather_split)
GATHER_ELEMS = int(os.environ.get("ZK_GATHER_ELEMS", str(1 << 28)))


def gather_rowsum(ctx, label, n_rows, rowpt, K, cb, cols, h, qi, asel, sq, jb_name, getbits, split=None):
    """sum_{m,x} eq(r, m) [OH(m, x) h(m, x) + gamma q(m, x)^2] = asel(r) + gamma sq(r) over a
    row-major (rows x K 2^cb) domain; cols [(name, data_fn, route)], h(polys) -> Poly, qi the
    index of q in cols (or None: no row sum).
    split = (group_data, gathered): for a linear gather of one column (h = c[0], qi None) whose domain
    exceeds GATHER_ELEMS, group_data(k0, k1) gives blocks [k0, k1) of the column and gathered() the
    per-row selected values; see gather_split."""
    if split is not None and (K << (cb + n_rows)) > GATHER_ELEMS:
        assert qi is None and len(cols) == 1
        return gather_split(ctx, label, n_rows, rowpt, K, cb, cols[0], asel, jb_name, getbits, *split)
    F = ctx.F
    n = cb + n_rows
    gam = ctx.chal()
    claim = F.c(asel)
    if qi is not None:
        claim = F.add(claim, F.mul(F.c(gam), F.c(sq)))
    nc = len(cols)
    polys = [Poly.var(1) * h([Poly.var(2 + i) for i in range(nc)]), Poly.var(0)]
    expr = ("*", ("p", 1), ("p", 0))
    coefs = []
    if qi is not None:
        qv = Poly.var(2 + qi)
        polys.append(qv * qv)
        coefs.append(np.asarray(gam, dtype=np.int64))
        expr = ("*", ("p", 1), ("+", ("p", 0), ("*", ("c", 0), ("p", 2))))
    prog = Prog(polys, expr, coefs)
    shapes = [(ROW, cb), (FULL, 0)] + [(FULL, 0)] * nc

    def tabs():
        Gx = ctx.G
        eqr = Gx.eq_table(rowpt)
        bits = getbits()
        j = torch.zeros_like(bits[0])
        for i, b in enumerate(bits):
            j = j | (b << i)
        OH = torch.zeros((K, 1 << n_rows, 1 << cb), dtype=torch.int32, device="cuda")
        m = torch.arange(1 << n_rows, device="cuda")
        OH[j >> cb, m, j & ((1 << cb) - 1)] = 1
        return [Tab(eqr, ROW, cb, shared=True), Tab(OH.reshape(-1), FULL)] + [Tab(f(), FULL) for _, f, _ in cols]
    rho, fin = ctx.sumcheck(label, n, K, shapes, np.array(claim), tabs=tabs if ctx.proving else None, prog=prog)
    check_eq(ctx, label, fin[0], rowpt, rho[:, cb:])
    for i, (name, _, route) in enumerate(cols):
        route(rho, fin[2 + i])
    oh_check_m(ctx, label, jb_name, (cb, nbits(K)), rho, fin[1], n_rows, getbits)


def gather_split(ctx, label, n_rows, rowpt, K, cb, col, asel, jb_name, getbits, group_data, gathered):
    """gather_rowsum by aligned groups of 2^q blocks: the prover sends each group's part of the row
    sum (the verifier checks they add up), then each group is its own gather over its blocks, with a
    one-hot check whose block point has the group index as its high bits."""
    F, D = ctx.F, ctx.D
    nbk = nbits(K)
    q = 0
    while ((1 << (q + 1)) << (cb + n_rows)) <= GATHER_ELEMS and q + 1 <= nbk:
        q += 1
    groups = [(k0, min(K, k0 + (1 << q))) for k0 in range(0, K, 1 << q)]
    name, data_fn, route = col
    parts = None
    if ctx.P:
        Gx = ctx.G
        e = Gx.eq_table(rowpt)
        gv = f32(gathered())                                     # (rows,) the selected values
        bits = getbits()
        j = torch.zeros_like(bits[0])
        for i, b in enumerate(bits):
            j = j | (b << i)
        g_of = (j >> cb) >> q
        parts = np.stack([np.asarray(Gx.dot(Gx.from_base(torch.where(g_of == g, gv, torch.zeros_like(gv))), e),
                                     dtype=np.int64) for g in range(len(groups))], axis=1)
    parts = ctx.send_vals(parts, (D, len(groups)))
    tot = F.zero
    for g in range(len(groups)):
        tot = F.add(tot, F.c(parts[:, g]))
    if tot != F.c(asel):
        raise ValueError(f"{label}: group parts")
    for g, (k0, k1) in enumerate(groups):
        Kg = k1 - k0
        n = cb + n_rows
        polys = [Poly.var(1) * Poly.var(2), Poly.var(0)]
        prog = Prog(polys, ("*", ("p", 1), ("p", 0)), [])
        shapes = [(ROW, cb), (FULL, 0), (FULL, 0)]

        def tabs(k0=k0, Kg=Kg):
            Gx = ctx.G
            bits = getbits()
            jj = torch.zeros_like(bits[0])
            for i, b in enumerate(bits):
                jj = jj | (b << i)
            OH = torch.zeros((Kg, 1 << n_rows, 1 << cb), dtype=torch.int32, device="cuda")
            m = torch.arange(1 << n_rows, device="cuda")
            blk = jj >> cb
            sel = (blk >= k0) & (blk < k0 + Kg)
            OH[(blk - k0)[sel], m[sel], (jj & ((1 << cb) - 1))[sel]] = 1
            return [Tab(Gx.eq_table(rowpt), ROW, cb, shared=True), Tab(OH.reshape(-1), FULL),
                    Tab(f32(group_data(k0, k0 + Kg)).reshape(-1), FULL)]
        lab = label + b"#%d" % g
        rho, fin = ctx.sumcheck(lab, n, Kg, shapes, np.array(parts[:, g]), tabs=tabs if ctx.proving else None,
                                prog=prog)
        check_eq(ctx, lab, fin[0], rowpt, rho[:, cb:])
        route(rho, BlockVals.of(fin[2], k0, K))
        oh_check_m(ctx, lab, jb_name, (cb, nbk), rho, fin[1], n_rows, getbits, hi=(q, g))


def oh_check_m(ctx, label, jb_name, nbit, pt, vals, t, data_bits, hi=None):
    """llm.oh_check for one claim; jb_name may be a _JbSlot (bit i of slot s is block i K1 + s).
    hi = (q, g): vals are the 2^q blocks of group g, whose block index bits above q are those of g."""
    F = ctx.F
    cb, nbk = nbit
    if hi is None:
        tv = ctx.chal(nbk) if nbk else np.zeros((ctx.D, 0), dtype=np.int64)
        claim = ctx.blockcomb(tv, vals)
    else:
        q, g = hi
        tlo = ctx.chal(q) if q else np.zeros((ctx.D, 0), dtype=np.int64)
        claim = ctx.blockcomb(tlo, vals)
        tv = cat(tlo, const_pt(ctx.D, [(g >> i) & 1 for i in range(nbk - q)]))
    pj, pm = pt[:, :cb], pt[:, cb:]
    nb = cb + nbk
    coefs, polys, expr = [], [], None
    xs = [pj[:, i] for i in range(cb)] + [tv[:, i] for i in range(nbk)]
    for i, x in enumerate(xs):
        coefs += [np.array(F.sub(F.add(F.c(x), F.c(x)), F.one), dtype=np.int64), np.array(F.sub(F.one, F.c(x)), dtype=np.int64)]
        polys.append(Poly.var(i))
        e = ("+", ("*", ("c", 2 * i), ("p", i)), ("c", 2 * i + 1))
        expr = e if expr is None else ("*", expr, e)
    prog = Prog(polys, expr, coefs)
    rho, fin = ctx.sumcheck(label + b"-oh", t, 1, [(FULL, 0)] * nb, claim,
                            tabs=(lambda: [Tab(f32(b), FULL) for b in data_bits()]) if ctx.proving else None,
                            prog=prog, eq_r=pm)
    if isinstance(jb_name, _JbSlot):
        ctx.claim(str(jb_name), rho, {i * jb_name.K1 + jb_name.s: fin[i][:, 0] for i in range(nb)})
    else:
        ctx.claim(jb_name, rho, {i: fin[i][:, 0] for i in range(nb)})


class Src:
    """The streams entering a sub-block, as 12-bit limbs of a (T x n d) tensor.
    Committed limbs (names xh, xl) or, for the first sub-block, the embedding: a committed
    high limb xh of the (T x d) embedding rows and the virtual rows h0 (claims routed to the
    embedding sumcheck); every stream is the same row."""

    def __init__(self, ctx, xh, xl=None, emb=False, data=None, Kd=None):
        self.ctx, self.xh, self.xl, self.emb, self.data, self.Kd = ctx, xh, xl, emb, data, Kd

    def flat_cols(self, db, cb, n):
        """(Xh, Xl) Polys over a flat (T x n d) domain."""
        ctx = self.ctx
        if not self.emb:
            h = db.col(self.xh, lambda: rm(self.data()[0], cb), R_blk(ctx, self.xh))
            l = db.col(self.xl, lambda: rm(self.data()[1], cb), R_blk(ctx, self.xl))
            return h, l
        Kd = self.Kd
        rep = lambda X: rm(X.repeat(1, n), cb)
        h = db.col(self.xh, lambda: rep(self.data()[0]), R_blk(ctx, self.xh, bmap=lambda b: b % Kd))
        x0 = db.col("h0", lambda: rep(self.data()[2]), R_emb(ctx, Kd))
        return h, x0 - (1 << 12) * h

    def stream_cols(self, db, cb, i, tag=""):
        """(Xh_i, Xl_i) Polys over a (T x d) domain (stream i)."""
        ctx, Kd = self.ctx, self.Kd
        if not self.emb:
            sl = lambda X: rm(X[:, i * (Kd << cb):(i + 1) * (Kd << cb)], cb)
            h = db.col(f"{self.xh}{i}{tag}", lambda: sl(self.data()[0]), R_blk(ctx, self.xh, bmap=lambda b: i * Kd + b))
            l = db.col(f"{self.xl}{i}{tag}", lambda: sl(self.data()[1]), R_blk(ctx, self.xl, bmap=lambda b: i * Kd + b))
            return h, l
        if i == 0:
            self._e = (db.col(self.xh + tag, lambda: rm(self.data()[0], cb), R_blk(ctx, self.xh)),
                       db.col("h0" + tag, lambda: rm(self.data()[2], cb), R_emb(ctx, Kd)))
        h, x0 = self._e
        return h, x0 - (1 << 12) * h


def R_emb(ctx, Kd):
    """Claims on the embedding rows h0 (any number of blocks: block b is embedding block b % Kd)."""
    def f(pt, vals):
        ctx.put("h0", (pt, {b: vals[:, b] for b in range(vals.shape[1])}, Kd))
    return f


# =================================================================== mHC witness
def hc_wit(M, hw, X, cb):
    """All values of an mHC pre sub-block (exactly glm_model.hc_pre + rmsnorm_in)."""
    cfg = M.cfg
    T, n, d = X.shape
    w = {}
    r = gd.rq_pack(X.reshape(T, n * d), cb)
    eps = G.eps_int(n * d, cfg.eps, r["e"] - M.f_h)
    ns = gd.ns_pack(r["q"], eps)
    acc = hc32(G.imm(ns["qp"], hw["W"]))
    kc = hc32(hw["kc"].unsqueeze(0), KC_PAD)[0]
    bias = hc32(hw["bias"].unsqueeze(0))[0]
    sat = gd.satshift_pack(acc, kc.unsqueeze(0) + ns["Eh"].unsqueeze(1), bias.unsqueeze(0), G.HC_B)
    l = sat["q"]
    ts = G.tab_sig(X.device, 14)
    pre = ts[l[:, :n] + G.HC_B]
    posth = ts[l[:, n:2 * n] + G.HC_B]
    L = l[:, 16:32].reshape(T, n, n)
    Mx, E, lse, g, Mc, Fm, Fv, C = G.comb_first(L, X.device)
    Mx, lse, Mc, Fv = Mx[..., 0], lse[..., 0], Mc[:, 0], Fv[:, 0]
    Cs = [C]
    for k in range(1, 2 * cfg.sinkhorn - 1):
        if k % 2:
            C = gd.div_pack(C, C.sum(dim=-1, keepdim=True) + 1, 1 << 13)
        else:
            C = gd.div_pack(C, C.sum(dim=-2, keepdim=True) + 1, 1 << 13)
        Cs.append(C)
    Xh, Xl = gd.limbs(X)
    Hl = (pre.unsqueeze(-1) * Xl).sum(dim=1)
    Hh = (pre.unsqueeze(-1) * Xh).sum(dim=1)
    ct = G.fdiv(Hl, 1 << 12)
    x = G.fdiv(Hh + ct + 2, 4)
    assert torch.equal(x, G.fdiv((pre.unsqueeze(-1) * X).sum(dim=1) + (1 << 13), 1 << 14))
    r2 = gd.rq_pack(x, cb, 0, 19)
    eps2 = G.eps_int(d, cfg.eps, r2["e"] - M.f_h)
    n2 = gd.ns_pack(r2["q"], eps2)
    w.update(r=r, n=ns, acc=acc, kc=kc, bias=bias, l=l, lo=sat["o"], lwh=sat["wh"], pre=pre, posth=posth,
             Mx=Mx, L=L, E=E, lse=lse, g=g, Mc=Mc, Fm=Fm, Fv=Fv, C=Cs, ct=ct, x=x, r2=r2, n2=n2)
    return w


def stage_layout(k):
    """Layout of Sinkhorn stage k's (T, 4, 4) [i, j] tensor: 'C' (i low) for column stages (even k:
    stage 0 is the log-domain first column normalization), 'R' (j low) for row stages (odd k)."""
    return "C" if k % 2 == 0 else "R"


def n_stages(cfg):
    return 2 * cfg.sinkhorn - 1


def lay(C, L):
    """(T, 4, 4) [i, j] -> (T, 16) in layout L ('R': index 4 i + j; 'C': index 4 j + i)."""
    return C.reshape(C.shape[0], 16) if L == "R" else C.transpose(1, 2).reshape(C.shape[0], 16)


def mix_wit(post, C, X, y):
    """X'_j = sat(round((sum_i 2 C_ij X_i + post_j y) / 2^14)) with limbs (glm_model.hc_post)."""
    Xh, Xl = gd.limbs(X)                                   # (T, n, d)
    yh, yl = gd.limbs(y)                                   # (T, d)
    Hh = (2 * C.unsqueeze(-1) * Xh.unsqueeze(2)).sum(dim=1) + post.unsqueeze(-1) * yh.unsqueeze(1)
    Hl = (2 * C.unsqueeze(-1) * Xl.unsqueeze(2)).sum(dim=1) + post.unsqueeze(-1) * yl.unsqueeze(1)
    t = G.fdiv(Hl, 1 << 12)
    H = Hh + t
    s = G.fdiv(H + 2, 4)
    Xn = s.clamp(G.AMIN, G.AMAX)
    o = torch.sign(s - Xn)
    w = torch.where(o != 0, o * (H + 2) - (1 << 25) - (o == -1).to(torch.int64), torch.zeros_like(H))
    G._check(((w >= 0) & (w < 1 << 30)).all(), "")
    assert torch.equal(Xn, G.hc_post(post, C, X, y))
    nh, nl = gd.limbs(Xn)
    return dict(X=Xn, Xh=nh, Xl=nl, t=t, o=o, wh=w >> 15)


# =================================================================== mHC protocol
class HC:
    """mHC of one sub-block: declarations, tensors and prove-pass steps.
    p: name prefix ('{l}.a.' / '{l}.f.'); hw: the sub-block's mHC weights; src: input streams;
    getw: () -> hc_wit dict (prover)."""

    def __init__(self, gp, p, hw, src, getw):
        self.gp, self.p, self.hw, self.src, self.getw = gp, p, hw, src, getw

    # ------------------------------------------------------------ declarations
    def declare(self):
        gp, p = self.gp, self.p
        ctx, cb, t, Kd, n = gp.ctx, gp.cb, gp.t, gp.Kd, gp.n
        Kf = n * Kd
        rows = lambda pre, fields: [(pre + f, 1, t) for f in fields]
        nbf = cb + nbits(Kf)
        nbx = cb + nbits(Kd)
        items = [(p + "q", Kf, cb + t), (p + "qp", Kf, cb + t)] + rows(p + "r.", RQ_F) + [(p + "r.jb", nbf, t)] \
            + rows(p + "n.", gd.NS_F) + [(p + "l", 1, 5 + t), (p + "lo", 1, 5 + t), (p + "lwh", 1, 5 + t),
                                         (p + "pre", 1, 2 + t), (p + "posth", 1, 2 + t), (p + "Mx", 1, 2 + t),
                                         (p + "E", 1, 4 + t), (p + "lse", 1, 2 + t), (p + "g", 1, 4 + t),
                                         (p + "Mc", 1, 2 + t), (p + "Fm", 1, 4 + t), (p + "Fv", 1, 2 + t)] \
            + [(p + f"C{k}", 1, 4 + t) for k in range(n_stages(gp.M.cfg))] \
            + [(p + "ct", Kd, cb + t), (p + "x", Kd, cb + t), (p + "q2", Kd, cb + t), (p + "qp2", Kd, cb + t)] \
            + rows(p + "r2.", RQ_F) + [(p + "r2.jb", nbx, t)] + rows(p + "n2.", gd.NS_F)
        ctx.group(p + "hc", items)

    @host_tensors
    def tensors(self):
        p, cb = self.p, self.gp.cb
        w = self.getw()
        out = {p + "q": rm(w["r"]["q"], cb), p + "qp": rm(w["n"]["qp"], cb)}
        for f in RQ_F:
            out[p + "r." + f] = f32(w["r"][f])
            out[p + "r2." + f] = f32(w["r2"][f])
        out[p + "r.jb"] = tcat([f32(b) for b in w["r"]["jb"]])
        out[p + "r2.jb"] = tcat([f32(b) for b in w["r2"]["jb"]])
        for f in gd.NS_F:
            out[p + "n." + f] = f32(w["n"][f])
            out[p + "n2." + f] = f32(w["n2"][f])
        out[p + "l"], out[p + "lo"], out[p + "lwh"] = rm(w["l"], 5), rm(w["lo"], 5), rm(w["lwh"], 5)
        out[p + "pre"], out[p + "posth"], out[p + "Mx"] = rm(w["pre"], 2), rm(w["posth"], 2), rm(w["Mx"], 2)
        out[p + "E"] = rm(lay(w["E"], "R"), 4)
        out[p + "lse"], out[p + "Mc"], out[p + "Fv"] = rm(w["lse"], 2), rm(w["Mc"], 2), rm(w["Fv"], 2)
        out[p + "g"], out[p + "Fm"] = rm(lay(w["g"], "R"), 4), rm(lay(w["Fm"], "C"), 4)
        for k, C in enumerate(w["C"]):
            out[p + f"C{k}"] = rm(lay(C, stage_layout(k)), 4)
        out[p + "ct"], out[p + "x"] = rm(w["ct"], cb), rm(w["x"], cb)
        out[p + "q2"], out[p + "qp2"] = rm(w["r2"]["q"], cb), rm(w["n2"]["qp"], cb)
        return out

    def weight_items(self):
        p, gp = self.p, self.gp
        return [(p + "Wfn", gp.n * gp.Kd, gp.cb + 5, (gp.n * gp.Kd, 1))]

    def weight_tensors(self):
        return {self.p + "Wfn": wl(self.w32(), self.gp.cb, 5)}

    def w32(self):
        return hc32(self.hw["W"])             # int8: the matmul kernels read int8 or field int32

    # ------------------------------------------------------------ prove pass
    def steps(self):
        """Every hc relation; the sub-block's consumers have already claimed qp2."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, t, Kd, n, T = gp.cb, gp.t, gp.Kd, gp.n, gp.T
        Kf = n * Kd
        P_ = ctx.P
        W = self.getw if P_ else None
        cfg = gp.M.cfg
        # ---- collapse + RMSNorm of x over (T x d)
        db = DB(ctx, p + "col", cb + t, Kd)
        rowc = lambda name, fn: db.col(name, fn, R_blk(ctx, name), kind=ROW, c=cb, shared=True)
        Xs = [self.src.stream_cols(db, cb, i) for i in range(n)]
        pres = [db.col(p + f"pre{i}", lambda i=i: f32(W()["pre"][:, i]), self._r_pre(i), kind=ROW, c=cb, shared=True)
                for i in range(n)]
        ct = db.col(p + "ct", lambda: rm(W()["ct"], cb), R_blk(ctx, p + "ct"))
        x = db.col(p + "x", lambda: rm(W()["x"], cb), R_blk(ctx, p + "x"))
        Hl = sum((pres[i] * Xs[i][1] for i in range(n)), Poly.const(0))
        Hh = sum((pres[i] * Xs[i][0] for i in range(n)), Poly.const(0))
        d = db.dom
        d.lookup(12, Hl - (1 << 12) * ct)
        d.lookup(17, ct)
        d.lookup(2, Hh + ct + 2 - 4 * x)
        q2 = db.col(p + "q2", lambda: rm(W()["r2"]["q"], cb), R_blk(ctx, p + "q2"))
        qp2 = db.col(p + "qp2", lambda: rm(W()["n2"]["qp"], cb), R_blk(ctx, p + "qp2"))
        e2, s2, mu2 = (rowc(p + nm, (lambda nm=nm, k=k, f=f: f32(W()[k][f]))) for nm, k, f in
                       (("r2.e", "r2", "e"), ("r2.s", "r2", "s"), ("n2.mu", "n2", "mu")))
        gd.rq_elem(db, x, q2, e2, s2)
        gd.ns_elem(db, q2, qp2, mu2)
        db.run()
        # ---- per-row Requant8 / NormScale of x
        db = DB(ctx, p + "col.rows", t)
        r2 = gd.rq_rows(ctx, db, p + "r2.", lambda: W()["r2"], Kd, cb, (p, "asel2"), 0, 19)
        gd.ns_rows(ctx, db, p + "n2.", lambda: W()["n2"], (p, "sq2"), gp.gtab.eps_tag["x"], r2["e"] - gp.M.f_h)
        db.run()
        if ctx.active:
            (pa, va), = ctx.take((p, "asel2"))
            (ps, vs), = ctx.take((p, "sq2"))
            assert _same_point(pa, ps)
            gather_rowsum(ctx, b"hc-x-g", t, pa, Kd, cb,
                          [(p + "x", lambda: rm(W()["x"], cb), R_blk(ctx, p + "x")),
                           (p + "q2", lambda: rm(W()["r2"]["q"], cb), R_blk(ctx, p + "q2"))],
                          lambda c: c[0], 1, va[:, 0], vs[:, 0], p + "r2.jb", lambda: W()["r2"]["jb"])
        # ---- Sinkhorn stages (one merged domain over (4 + t) x 1)
        self.sinkhorn()
        # ---- pre / post / comb logits: lookups over (2 + t) and (4 + t)
        self.small_tables()
        # ---- logits: SatShift (12-bit) over (5 + t)
        db = DB(ctx, p + "logits", 5 + t, 1)
        acc = db.col("hacc", lambda: rm(W()["acc"], 5), R_virt(ctx, (p, "hacc")))
        lq = db.col(p + "l", lambda: rm(W()["l"], 5), R_blk(ctx, p + "l"))
        lo = db.col(p + "lo", lambda: rm(W()["lo"], 5), R_blk(ctx, p + "lo"))
        lwh = db.col(p + "lwh", lambda: rm(W()["lwh"], 5), R_blk(ctx, p + "lwh"))
        Eh = db.col(p + "n.Eh", lambda: f32(W()["n"]["Eh"]), R_blk(ctx, p + "n.Eh"), kind=ROW, c=5, shared=True)
        pEh = db.col(p + "n.pEh", lambda: f32(W()["n"]["pEh"]), R_blk(ctx, p + "n.pEh"), kind=ROW, c=5, shared=True)
        kcv = self._kc32()
        pkv = [tb.p2(int(k)) for k in kcv]
        bsv = self._bias32()
        kc = db.col("hkc", lambda: f32(torch.tensor(kcv, device="cuda")), R_pub(ctx, self._pubvec(kcv)), kind=COL, c=5,
                    shared=True)
        pk = db.col("hpk", lambda: f32(torch.tensor(pkv, device="cuda")), R_pub(ctx, self._pubvec(pkv)), kind=COL, c=5,
                    shared=True)
        bi = db.col("hbias", lambda: f32(torch.tensor(bsv, device="cuda")), R_pub(ctx, self._pubvec(bsv)), kind=COL,
                    c=5, shared=True)
        gd.satshift_elem(db, acc, lq, lo, lwh, kc + Eh, pk * pEh, bi, G.HC_B)
        db.run()
        if ctx.active:
            cl = [(pt[:, :5], pt[:, 5:], vals[:, 0]) for pt, vals in ctx.take((p, "hacc"))]
            matmul(ctx, b"hc-mix", p + "qp", (lambda: rm(W()["n"]["qp"], cb)) if P_ else None, Kf, T,
                   p + "Wfn", self.w32() if P_ else None, 1, cb, cl, cbo=5)
        # ---- Requant8 + NormScale of the flat streams over (T x n d)
        db = DB(ctx, p + "flat", cb + t, Kf)
        Xh, Xl = self.src.flat_cols(db, cb, n)
        Xv = (1 << 12) * Xh + Xl
        q = db.col(p + "q", lambda: rm(W()["r"]["q"], cb), R_blk(ctx, p + "q"))
        qp = db.col(p + "qp", lambda: rm(W()["n"]["qp"], cb), R_blk(ctx, p + "qp"))
        rowc = lambda name, fn: db.col(name, fn, R_blk(ctx, name), kind=ROW, c=cb, shared=True)
        e, s, mu = (rowc(p + nm, (lambda nm=nm, k=k, f=f: f32(W()[k][f]))) for nm, k, f in
                    (("r.e", "r", "e"), ("r.s", "r", "s"), ("n.mu", "n", "mu")))
        gd.rq_elem(db, Xv, q, e, s)
        gd.ns_elem(db, q, qp, mu)
        db.run()
        db = DB(ctx, p + "flat.rows", t)
        r = gd.rq_rows(ctx, db, p + "r.", lambda: W()["r"], Kf, cb, (p, "asel"), 0, 17)
        gd.ns_rows(ctx, db, p + "n.", lambda: W()["n"], (p, "sq"), gp.gtab.eps_tag["hc"], r["e"] - gp.M.f_h)
        db.run()
        if ctx.active:
            (pa, va), = ctx.take((p, "asel"))
            (ps, vs), = ctx.take((p, "sq"))
            src = self.src
            if src.emb:
                Kd_ = Kd
                cols = [(src.xh, lambda: rm(src.data()[0].repeat(1, n), cb), R_blk(ctx, src.xh, bmap=lambda b: b % Kd_)),
                        ("h0", lambda: rm(src.data()[2].repeat(1, n), cb), R_emb(ctx, Kd_)),
                        (p + "q", lambda: rm(W()["r"]["q"], cb), R_blk(ctx, p + "q"))]
                hfun = lambda c: c[1]
            else:
                cols = [(src.xh, lambda: rm(src.data()[0], cb), R_blk(ctx, src.xh)),
                        (src.xl, lambda: rm(src.data()[1], cb), R_blk(ctx, src.xl)),
                        (p + "q", lambda: rm(W()["r"]["q"], cb), R_blk(ctx, p + "q"))]
                hfun = lambda c: (1 << 12) * c[0] + c[1]
            gather_rowsum(ctx, b"hc-flat-g", t, pa, Kf, cb, cols, hfun, 2, va[:, 0], vs[:, 0], p + "r.jb",
                          lambda: W()["r"]["jb"])

    def _kc32(self):
        return [int(v) for v in hc32(self.hw["kc"].unsqueeze(0), KC_PAD)[0].tolist()]

    def _bias32(self):
        return [int(v) for v in hc32(self.hw["bias"].unsqueeze(0))[0].tolist()]

    def _pubvec(self, vals):
        ctx = self.gp.ctx

        def fn(pt):
            return mle_host(ctx, torch.tensor(vals, dtype=torch.int64, device="cuda"), pt).reshape(-1, 1)
        return fn

    def _r_pre(self, i):
        """pre_i as a per-row column: a claim on pre at (bits(i), row point)."""
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals):
            ctx.claim(p + "pre", cat(const_pt(ctx.D, [i & 1, i >> 1]), pt), {0: vals[:, 0]})
        return f

    def r_post(self, j):
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals):
            ctx.claim(p + "posth", cat(const_pt(ctx.D, [j & 1, j >> 1]), pt), {0: vals[:, 0]})
        return f

    def r_comb(self, i, j):
        """C_ij of the last stage (layout C: index 4 j + i) as a per-row column."""
        ctx, p = self.gp.ctx, self.p
        last = n_stages(self.gp.M.cfg) - 1

        def f(pt, vals):
            ctx.claim(p + f"C{last}", cat(const_pt(ctx.D, [i & 1, i >> 1, j & 1, j >> 1]), pt), {0: vals[:, 0]})
        return f

    def small_tables(self):
        """pre_i = HSIG(l_i), posth_j = HSIG(l_{4+j}) over (2 + t); M_i, E_ij = CEXP(M_i - L_ij) and
        prod_j (M_i - L_ij) = 0 over (4 + t) (layout R: E index 4 i + j, L = l[8 + 4 i + j])."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        with domain_batch(ctx):
            db = DB(ctx, p + "pp", 2 + t, 1)
            lp = db.col("lpre", lambda: rm(W()["l"][:, 0:4], 2), self._r_l(0, 2))
            lq = db.col("lpost", lambda: rm(W()["l"][:, 4:8], 2), self._r_l(4, 2))
            pre = db.col(p + "pre", lambda: rm(W()["pre"], 2), R_blk(ctx, p + "pre"))
            ph = db.col(p + "posth", lambda: rm(W()["posth"], 2), R_blk(ctx, p + "posth"))
            db.dom.lookup(gt.HSIG, lp + G.HC_B, pre)
            db.dom.lookup(gt.HSIG, lq + G.HC_B, ph)
            db.run()
            db = DB(ctx, p + "comb", 4 + t, 1)
            L = db.col("lcomb", lambda: rm(W()["l"][:, 16:32], 4), self._r_l(16, 4))
            Mx = db.col(p + "Mx", lambda: rm(W()["Mx"], 2), self._r_mx(), kind=ROW, c=2)
            E = db.col(p + "E", lambda: rm(lay(W()["E"], "R"), 4), R_blk(ctx, p + "E"))
            db.dom.lookup(gt.CEXP, Mx - L, E)
            db.run()
            # the row max is attained: prod_j (M_i - L_ij) = 0, over (2 + t) with 4 columns
            db = DB(ctx, p + "mx", 2 + t, 1)
            Mi = db.col(p + "Mx", lambda: rm(W()["Mx"], 2), R_blk(ctx, p + "Mx"))
            Lj = [db.col(f"lc{j}", lambda j=j: rm(W()["L"][:, :, j], 2), self._r_lc(j)) for j in range(4)]
            db.dom.zero((Mi - Lj[0]) * (Mi - Lj[1]) * (Mi - Lj[2]) * (Mi - Lj[3]))
            db.run()
            # lse_i = M_i + LOGS(S_i), S_i = sum_j E_ij (virtual: 4 E(1/2, 1/2, i, t), layout R)
            db = DB(ctx, p + "lse", 2 + t, 1)
            Mi = db.col(p + "Mx", lambda: rm(W()["Mx"], 2), R_blk(ctx, p + "Mx"))
            ls = db.col(p + "lse", lambda: rm(W()["lse"], 2), R_blk(ctx, p + "lse"))
            Sv = db.col("Ssum", lambda: rm(W()["E"].sum(-1), 2), self._r_quarter(p + "E", True))
            db.dom.lookup(gt.LOGS, Sv - (1 << 13), ls - Mi)
            db.run()
            # g_ij = SOFTP(L_ij - lse_i - b) over (4 + t), layout R
            db = DB(ctx, p + "g", 4 + t, 1)
            L = db.col("lcomb", lambda: rm(W()["l"][:, 16:32], 4), self._r_l(16, 4))
            ls = db.col(p + "lse", lambda: rm(W()["lse"], 2), self._r_row(p + "lse"), kind=ROW, c=2)
            g = db.col(p + "g", lambda: rm(lay(W()["g"], "R"), 4), R_blk(ctx, p + "g"))
            db.dom.lookup(gt.SOFTP, L - ls - G.HC_LB + G.SP_LO, g)
            db.run()
            # column j (layout C): F_ij = CEXP(Mc_j - g_ij), C0 = Div(F, sum_i F + Fv, 2^13)
            db = DB(ctx, p + "sk0", 4 + t, 1)
            gC = db.col("gC", lambda: rm(lay(W()["g"], "C"), 4), self._r_perm(p + "g"))
            Mc = db.col(p + "Mc", lambda: rm(W()["Mc"], 2), self._r_row(p + "Mc"), kind=ROW, c=2)
            Fv = db.col(p + "Fv", lambda: rm(W()["Fv"], 2), self._r_row(p + "Fv"), kind=ROW, c=2)
            Fm = db.col(p + "Fm", lambda: rm(lay(W()["Fm"], "C"), 4), R_blk(ctx, p + "Fm"))
            Fs = db.col("Fsum", lambda: rm(W()["Fm"].sum(-2), 2), self._r_quarter(p + "Fm", True), kind=ROW, c=2)
            c0 = db.col(p + "C0", lambda: rm(lay(W()["C"][0], "C"), 4), R_blk(ctx, p + "C0"))
            db.dom.lookup(gt.CEXP, Mc - gC, Fm)
            gd.div_elem(db, Fm, Fs + Fv, c0, 1 << 13, 14)
            db.run()
            # Fv_j = CEXP(Mc_j); the column max is attained: prod_i (Mc_j - g_ij) = 0, over (2 + t)
            db = DB(ctx, p + "mc", 2 + t, 1)
            Mj = db.col(p + "Mc", lambda: rm(W()["Mc"], 2), R_blk(ctx, p + "Mc"))
            Fvj = db.col(p + "Fv", lambda: rm(W()["Fv"], 2), R_blk(ctx, p + "Fv"))
            gi = [db.col(f"gr{i}", lambda i=i: rm(W()["g"][:, i, :], 2), self._r_gi(i)) for i in range(4)]
            db.dom.lookup(gt.CEXP, Mj, Fvj)
            db.dom.zero((Mj - gi[0]) * (Mj - gi[1]) * (Mj - gi[2]) * (Mj - gi[3]))
            db.run()

    def _r_quarter(self, name, same):
        """A sum over the low index pair of a (4 + t) tensor as a (2 + t) column: 4 x(1/2, 1/2, b, t)."""
        ctx, D = self.gp.ctx, self.gp.ctx.D

        def f(pt, vals):
            ctx.claim(name, cat(half_pt(D, 2), pt), {0: claim_scaled(ctx, vals[:, 0], pow(4, P - 2, P))})
        return f

    def _r_row(self, name):
        """A (2 + t) tensor as a ROW (c = 2) column of a (4 + t) domain: claim at (high pair, t)."""
        ctx = self.gp.ctx

        def f(pt, vals):
            ctx.claim(name, pt, {0: vals[:, 0]})
        return f

    def _r_perm(self, name):
        """A layout-R (4 + t) tensor read in layout C: swap the two index pairs."""
        ctx = self.gp.ctx

        def f(pt, vals):
            ctx.claim(name, cat(pt[:, 2:4], pt[:, 0:2], pt[:, 4:]), {0: vals[:, 0]})
        return f

    def _r_gi(self, i):
        """g_{i j} as a (2 + t) column over (j, t): g (layout R, index 4 i + j) at (j, i, t)."""
        ctx = self.gp.ctx
        p = self.p

        def f(pt, vals):
            ctx.claim(p + "g", cat(pt[:, :2], const_pt(ctx.D, [i & 1, i >> 1]), pt[:, 2:]), {0: vals[:, 0]})
        return f

    def _r_l(self, off, k):
        """Claims on columns off..off + 2^k of l (T x 32, cb 5) from a (k + t) domain."""
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals):
            hi = const_pt(ctx.D, [(off >> (k + i)) & 1 for i in range(5 - k)])
            ctx.claim(p + "l", cat(pt[:, :k], hi, pt[:, k:]), {0: vals[:, 0]})
        return f

    def _r_lc(self, j):
        """L_{i j} as a (2 + t) column over (i, row): l column 8 + 4 i + j."""
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals):
            # l index bits (5): j (2 bits), i (2 bits), 1 (bit 4) -> 16 + 4 i + j
            ctx.claim(p + "l", cat(const_pt(ctx.D, [j & 1, j >> 1]), pt[:, :2], const_pt(ctx.D, [1]), pt[:, 2:]),
                      {0: vals[:, 0]})
        return f

    def _r_mx(self):
        """M as a ROW (c = 2) column of the (4 + t) comb domain: claim on Mx at (i point, rows)."""
        ctx, p = self.gp.ctx, self.p

        def f(pt, vals):
            ctx.claim(p + "Mx", pt, {0: vals[:, 0]})
        return f

    def sinkhorn(self):
        """Stage k >= 1: c_new = Div(c_prev, s_k + 1, 2^13) with s the sum over the stage's low index;
        s is virtual: 4 c_prev(1/2, 1/2, b, t) in the previous layout (stage 0: small_tables)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        D = ctx.D
        nst = n_stages(gp.M.cfg)
        for k0 in range(1, nst, SK_BATCH):
            self._sinkhorn_stages(range(k0, min(nst, k0 + SK_BATCH)))

    def _sinkhorn_stages(self, ks):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        D = ctx.D
        with domain_batch(ctx):
            for k in ks:
                L = stage_layout(k)
                prev = p + f"C{k - 1}"
                same = stage_layout(k - 1) == L

                def prevdata(k=k, L=L):
                    return lay(W()["C"][k - 1], L)

                def r_prev(pt, vals, prev=prev, same=same):
                    pp = pt if same else cat(pt[:, 2:4], pt[:, 0:2], pt[:, 4:])
                    ctx.claim(prev, pp, {0: vals[:, 0]})

                def r_sum(pt, vals, prev=prev, same=same):
                    # s(b, t) = sum_a c_prev(a, b, t) = 4 c_prev~ at a = (1/2, 1/2); pt = (b, t)
                    b, tt = pt[:, 0:2], pt[:, 2:]
                    pp = cat(half_pt(D, 2), b, tt) if same else cat(b, half_pt(D, 2), tt)
                    ctx.claim(prev, pp, {0: claim_scaled(ctx, vals[:, 0], pow(4, P - 2, P))})

                db = DB(ctx, p + f"sk{k}", 4 + t, 1)
                cp = db.col(f"skp{k}", lambda prevdata=prevdata: rm(prevdata(), 4), r_prev)
                sv = db.col(f"sks{k}", lambda prevdata=prevdata: rm(prevdata().reshape(-1, 4, 4).sum(-1), 2),
                            r_sum, kind=ROW, c=2)
                cn = db.col(p + f"C{k}", lambda k=k, L=L: rm(lay(W()["C"][k], L), 4), R_blk(ctx, p + f"C{k}"))
                gd.div_elem(db, cp, sv + 1, cn, 1 << 13, 14)
                db.run()

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.p + "hc", self.tensors() if ctx.P else None)


class Mix:
    """mHC post-mix of a sub-block: X'_j from the input streams, comb, post and the output y
    (limbs yh, yl committed by the sub-block)."""

    def __init__(self, gp, p, hc, src, yh, yl, getw, gety):
        self.gp, self.p, self.hc, self.src, self.yh, self.yl, self.getw, self.gety = gp, p, hc, src, yh, yl, getw, gety

    def declare(self):
        gp, p = self.gp, self.p
        K = gp.n * gp.Kd
        gp.ctx.group(p + "mix", [(p + nm, K, gp.cb + gp.t) for nm in ("Xh", "Xl", "mt", "mo", "mwh")])

    @host_tensors
    def tensors(self):
        p, cb = self.p, self.gp.cb
        w = self.getw()
        T = w["Xh"].shape[0]
        fl = lambda X: rm(X.reshape(T, -1), cb)
        return {p + "Xh": fl(w["Xh"]), p + "Xl": fl(w["Xl"]), p + "mt": fl(w["t"]), p + "mo": fl(w["o"]),
                p + "mwh": fl(w["wh"])}

    def out_src(self):
        return Src(self.gp.ctx, self.p + "Xh", self.p + "Xl", data=lambda: (self.flat(self.getw()["Xh"]),
                                                                            self.flat(self.getw()["Xl"])),
                   Kd=self.gp.Kd)

    @staticmethod
    def flat(X):
        return X.reshape(X.shape[0], -1)

    def steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, t, Kd, n = gp.cb, gp.t, gp.Kd, gp.n
        W = self.getw if ctx.P else None
        hw = self.hc.getw if ctx.P else None
        db = DB(ctx, p + "mix", cb + t, Kd)
        Xs = [self.src.stream_cols(db, cb, i, ".m") for i in range(n)]
        C = [[db.col(p + f"c{i}{j}", lambda i=i, j=j: f32(hw()["C"][-1][:, i, j]), self.hc.r_comb(i, j), kind=ROW, c=cb,
                     shared=True) for j in range(n)] for i in range(n)]
        post = [2 * db.col(p + f"post{j}", lambda j=j: f32(hw()["posth"][:, j]), self.hc.r_post(j), kind=ROW, c=cb,
                           shared=True) for j in range(n)]
        yh = db.col(self.yh, lambda: rm(self.gety()[0], cb), R_blk(ctx, self.yh))
        yl = db.col(self.yl, lambda: rm(self.gety()[1], cb), R_blk(ctx, self.yl))
        d = db.dom
        for j in range(n):
            sl = lambda X, j=j: rm(X[:, j], cb)
            bm = lambda b, j=j: j * Kd + b
            xh = db.col(p + f"Xh{j}", lambda sl=sl: sl(W()["Xh"]), R_blk(ctx, p + "Xh", bmap=bm))
            xl = db.col(p + f"Xl{j}", lambda sl=sl: sl(W()["Xl"]), R_blk(ctx, p + "Xl", bmap=bm))
            tt = db.col(p + f"mt{j}", lambda sl=sl: sl(W()["t"]), R_blk(ctx, p + "mt", bmap=bm))
            o = db.col(p + f"mo{j}", lambda sl=sl: sl(W()["o"]), R_blk(ctx, p + "mo", bmap=bm))
            wh = db.col(p + f"mwh{j}", lambda sl=sl: sl(W()["wh"]), R_blk(ctx, p + "mwh", bmap=bm))
            Hh = sum((2 * C[i][j] * Xs[i][0] for i in range(n)), Poly.const(0)) + post[j] * yh
            Hl = sum((2 * C[i][j] * Xs[i][1] for i in range(n)), Poly.const(0)) + post[j] * yl
            H = Hh + tt
            Xn = (1 << 12) * xh + xl
            o2 = o * o
            u = H + 2 - 4 * Xn
            wv = o * (H + 2) - (1 << 25) * o2 - (o2 - o) * HALF - (1 << 15) * o2 * wh
            d.lookup(12, Hl - (1 << 12) * tt)
            d.lookup(17, tt)
            gd.limb_elem(db, xh, xl)
            d.lookup((1 - o2) * 2 + o2 * 15, (1 - o2) * u + wv)
            d.lookup(15, o2 * wh)
            d.zero(o2 * o - o)
            d.zero(o2 * (Xn - G.AMAX * (o2 + o) * HALF - G.AMIN * (o2 - o) * HALF))
        db.run()

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.p + "mix", self.tensors() if ctx.P else None)


# =================================================================== dense MLP
def mlp_wit(M, Ly, qp, Eh, cb):
    """Values of the dense SwiGLU MLP (exactly glm_model.mlp), with output limbs."""
    accg = G.imm(qp, Ly.Wg)
    kg = (G.EG - Ly.eWg).unsqueeze(0) + Eh.unsqueeze(1)
    sg = gd.satshift_pack(accg, kg, torch.zeros_like(accg), 1 << 14)
    a = G.tab_silu_gate(qp.device)[sg["q"] + (1 << 14)]
    accu = G.imm(qp, Ly.Wu)
    ku = (G.EUP - Ly.eWu).unsqueeze(0) + Eh.unsqueeze(1)
    su = gd.satshift_pack(accu, ku, torch.zeros_like(accu), 10 << -G.EUP)
    ru = gd.rq_pack(su["q"], cb)
    m = a * ru["q"]
    rmq = gd.rq_pack(m, cb, B=G.Y_B)
    accd = G.imm(rmq["q"], Ly.Wd, ma=rmq["B"])                  # Requant output: |q| <= B
    kd = -(Ly.eWd + rmq["e"] + ru["e"] + G.EUP + G.EA + M.f_h)
    y = G.gsr(accd, kd.unsqueeze(1))
    assert torch.equal(y, G.mlp(M, Ly, qp, Eh))
    yh, yl = gd.limbs(y)
    return dict(accg=accg, c=sg["q"], co=sg["o"], cwh=sg["wh"], a=a, accu=accu, u=su["q"], uo=su["o"],
                uwh=su["wh"], ru=ru, m=m, rm=rmq, accd=accd, kd=kd, y=y, yh=yh, yl=yl)


class MLP:
    """Dense SwiGLU MLP of a sub-block: input qp2 / Eh of the sub-block's hc, output y limbs."""
    F_ = ("c", "co", "cwh", "a", "u", "uo", "uwh", "qu", "qm")

    def __init__(self, gp, p, Ly, hc, getw):
        self.gp, self.p, self.Ly, self.hc, self.getw = gp, p, Ly, hc, getw
        self.gname = p + "mlp"
        self.Kf = gp.M.cfg.dff >> gp.cb

    def declare(self):
        gp, p, cb, t = self.gp, self.p, self.gp.cb, self.gp.t
        Kf, Kd = self.Kf, gp.Kd
        nbf = cb + nbits(Kf)
        rows = lambda pre, fields: [(pre + f, 1, t) for f in fields]
        gp.ctx.group(p + "mlp", [(p + f, Kf, cb + t) for f in self.F_] + rows(p + "ru.", RQ_F)
                     + [(p + "ru.jb", nbf, t)] + rows(p + "rm.", RQ_F) + [(p + "rm.jb", nbf, t)]
                     + rows(p + "sd.", SRX_F) + [(p + "yh", Kd, cb + t), (p + "yl", Kd, cb + t)])

    @host_tensors
    def tensors(self):
        p, cb = self.p, self.gp.cb
        w = self.getw()
        out = {p + "c": rm(w["c"], cb), p + "co": rm(w["co"], cb), p + "cwh": rm(w["cwh"], cb), p + "a": rm(w["a"], cb),
               p + "u": rm(w["u"], cb), p + "uo": rm(w["uo"], cb), p + "uwh": rm(w["uwh"], cb),
               p + "qu": rm(w["ru"]["q"], cb), p + "qm": rm(w["rm"]["q"], cb), p + "yh": rm(w["yh"], cb),
               p + "yl": rm(w["yl"], cb)}
        for pre, r in (("ru.", w["ru"]), ("rm.", w["rm"])):
            for f in RQ_F:
                out[p + pre + f] = f32(r[f])
            out[p + pre + "jb"] = tcat([f32(b) for b in r["jb"]])
        sd = sr_pack(w["kd"])
        for f in SRX_F:
            out[p + "sd." + f] = f32(sd[f])
        return out

    def weight_items(self):
        p, gp, cb = self.p, self.gp, self.gp.cb
        Kd, Kf = gp.Kd, self.Kf
        return [(p + "Wg", Kd * Kf, 2 * cb, (Kd, Kf)), (p + "Wu", Kd * Kf, 2 * cb, (Kd, Kf)),
                (p + "Wd", Kf * Kd, 2 * cb, (Kf, Kd))]

    def weight_tensors(self):
        p, cb, Ly = self.p, self.gp.cb, self.Ly
        return {p + "Wg": wl(Ly.Wg, cb, cb), p + "Wu": wl(Ly.Wu, cb, cb), p + "Wd": wl(Ly.Wd, cb, cb)}

    def y_names(self):
        return self.p + "yh", self.p + "yl"

    def gety(self):
        w = self.getw()
        return w["yh"], w["yl"]

    def steps(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        cb, t, Kd, Kf, T = gp.cb, gp.t, gp.Kd, self.Kf, gp.T
        P_ = ctx.P
        W = self.getw if P_ else None
        HW = self.hc.getw if P_ else None
        M = gp.M
        # ---- output: y = ShiftRound(accd, kd) as limbs, over (T x d)
        db = DB(ctx, p + "mlp.out", cb + t, Kd)
        acc = db.col("accd", lambda: rm(W()["accd"], cb), R_virt(ctx, (p, "accd")))
        yh = db.col(p + "yh", lambda: rm(W()["yh"], cb), R_blk(ctx, p + "yh"))
        yl = db.col(p + "yl", lambda: rm(W()["yl"], cb), R_blk(ctx, p + "yl"))
        sr = {f: db.col(p + "sd." + f, (lambda f=f: f32(sr_pack(W()["kd"])[f])), R_blk(ctx, p + "sd." + f),
                        kind=ROW, c=cb, shared=True) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        gd.sr_elem(db, acc, (1 << 12) * yh + yl, sr)
        gd.limb_elem(db, yh, yl)
        db.run()
        # ---- per-row: Requant8 of u and m, the down shift
        db = DB(ctx, p + "mlp.rows", t)
        ru = gd.rq_rows(ctx, db, p + "ru.", lambda: W()["ru"], Kf, cb, (p, "aselu"))
        rmm = gd.rq_rows(ctx, db, p + "rm.", lambda: W()["rm"], Kf, cb, (p, "aselm"), B=G.Y_B)
        Kc = -(Ly.eWd + G.EUP + G.EA + M.f_h)
        gd.sr_tuple_rows(ctx, db, p + "sd.", lambda: W()["kd"], Kc - (rmm["e"] + ru["e"]))
        db.run()
        # ---- elementwise over (T x dff)
        db = DB(ctx, p + "mlp.e", cb + t, Kf)
        accg = db.col("accg", lambda: rm(W()["accg"], cb), R_virt(ctx, (p, "accg")))
        accu = db.col("accu", lambda: rm(W()["accu"], cb), R_virt(ctx, (p, "accu")))
        cc = {f: db.col(p + f, (lambda f=f: rm(W()[f] if f not in ("qu", "qm") else W()["r" + f[1]]["q"], cb)),
                        R_blk(ctx, p + f)) for f in self.F_}
        rowc = lambda name, fn: db.col(name, fn, R_blk(ctx, name), kind=ROW, c=cb, shared=True)
        Eh = rowc(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]))
        pEh = rowc(self.hc.p + "n2.pEh", lambda: f32(HW()["n2"]["pEh"]))
        eu, su, em, sm = (rowc(p + nm, (lambda k=k, f=f: f32(W()[k][f]))) for nm, k, f in
                          (("ru.e", "ru", "e"), ("ru.s", "ru", "s"), ("rm.e", "rm", "e"), ("rm.s", "rm", "s")))
        kgv = (G.EG - Ly.eWg).to(torch.int64)
        kuv = (G.EUP - Ly.eWu).to(torch.int64)
        kg = self._colpub(db, "kgc", kgv)
        pkg = self._colpub(db, "pkg", torch.tensor([tb.p2(int(k)) for k in kgv.tolist()], device="cuda"))
        ku = self._colpub(db, "kuc", kuv)
        pku = self._colpub(db, "pku", torch.tensor([tb.p2(int(k)) for k in kuv.tolist()], device="cuda"))
        d = db.dom
        gd.satshift_elem_ext(db, accg, cc["c"], cc["co"], cc["cwh"], kg + Eh, pkg * pEh, 0, 1 << 14)
        d.lookup(gt.SILUG, cc["c"] + (1 << 14), cc["a"])
        Bu = 10 << -G.EUP
        gd.satshift_elem_ext(db, accu, cc["u"], cc["uo"], cc["uwh"], ku + Eh, pku * pEh, 0, Bu)
        gd.bound_elem(db, cc["u"], Bu)
        gd.rq_elem(db, cc["u"], cc["qu"], eu, su)
        gd.rq_elem(db, cc["a"] * cc["qu"], cc["qm"], em, sm, G.Y_B)
        db.run()
        if not ctx.active:
            return
        # ---- Requant minimality gathers (u, m)
        (pu, vu), = ctx.take((p, "aselu"))
        gather_rowsum(ctx, b"mlp-gu", t, pu, Kf, cb, [(p + "u", lambda: rm(W()["u"], cb), R_blk(ctx, p + "u"))],
                      lambda c: c[0], None, vu[:, 0], None, p + "ru.jb", lambda: W()["ru"]["jb"])
        (pm, vm), = ctx.take((p, "aselm"))
        gather_rowsum(ctx, b"mlp-gm", t, pm, Kf, cb,
                      [(p + "a", lambda: rm(W()["a"], cb), R_blk(ctx, p + "a")),
                       (p + "qu", lambda: rm(W()["ru"]["q"], cb), R_blk(ctx, p + "qu"))],
                      lambda c: c[0] * c[1], None, vm[:, 0], None, p + "rm.jb", lambda: W()["rm"]["jb"])
        # ---- products
        for key, A_name, A_fn, W_name, W_nat, Kin, Kout in (
                ("accd", p + "qm", lambda: rm(W()["rm"]["q"], cb), p + "Wd", Ly.Wd, Kf, Kd),
                ("accg", self.hc.p + "qp2", lambda: rm(HW()["n2"]["qp"], cb), p + "Wg", Ly.Wg, Kd, Kf),
                ("accu", self.hc.p + "qp2", lambda: rm(HW()["n2"]["qp"], cb), p + "Wu", Ly.Wu, Kd, Kf)):
            cl = []
            for pt, vals in ctx.take((p, key)):
                po, v = combine_blocks(ctx, pt[:, :cb], vals, nbits(Kout))
                cl.append((po, pt[:, cb:], v))
            matmul(ctx, b"mlp-" + key.encode(), A_name, A_fn if P_ else None, Kin, T, W_name, W_nat if P_ else None,
                   Kout, cb, cl)

    def _colpub(self, db, name, vec):
        ctx, cb = self.gp.ctx, self.gp.cb
        K = vec.numel() >> cb
        X = lambda: rm(vec.reshape(1, -1).to(torch.int64), cb)

        def fn(pt):
            Xr = X().reshape(K, -1)
            return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
        return db.col(name, X, R_pub(ctx, fn), kind=COL, c=cb)

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.p + "mlp", self.tensors() if ctx.P else None)


# =================================================================== MoE
# the largest MoE slot shift Et - es seen by moe_wit (proofs need <= tb.SR_KMAX; logged by glmdist)
MOE_SHIFT_MAX = [0]

def moe_wit(M, Ly, qp, Eh, cb):
    """Values of the MoE (exactly glm_model.moe), with the top-k and slot witnesses."""
    cfg = M.cfg
    T, dev = qp.shape[0], qp.device
    E, k = cfg.E, cfg.topk_e
    acc_r = G.imm(qp, Ly.Wr)
    kr = (-G.R_E - Ly.eWr).unsqueeze(0) + Eh.unsqueeze(1)
    sz = gd.satshift_pack(acc_r, kr, torch.zeros_like(acc_r), 1 << 15)
    rs = G.tab_rsig(dev)[sz["q"] + (1 << 15)]
    s16, s12 = rs[..., 0], rs[..., 1]
    a = s16 + Ly.rbias.unsqueeze(0)
    key = a * (E + 1) + (E - torch.arange(E, device=dev)).unsqueeze(0)
    idx = torch.topk(key, k, dim=-1).indices                          # (T, k), order of glm_model
    jt = idx[:, -1]                                                    # the k-th: threshold
    th = a.gather(1, jt.unsqueeze(1)).squeeze(1)
    j = torch.arange(E, device=dev).unsqueeze(0)
    sel = (a > th.unsqueeze(1)) | ((a == th.unsqueeze(1)) & (j <= jt.unsqueeze(1)))
    G._check((sel.sum(1) == k).all(), "")
    dfl = (a == th.unsqueeze(1)).to(torch.int64)
    g = s12.gather(1, idx)
    S = g.sum(dim=1, keepdim=True)
    w = gd.div_pack(g * int(round(cfg.rscale * 4)), S + 1, 1 << (G.W_FRAC - 2))
    ids = torch.cat([idx, torch.full((T, 1), E, device=dev, dtype=torch.int64)], dim=1)
    ww = torch.cat([w, torch.full((T, 1), 1 << G.W_FRAC, device=dev, dtype=torch.int64)], dim=1)
    K1, de = k + 1, cfg.de
    xg, xu, xd = Ly.eWge[ids], Ly.eWue[ids], Ly.eWde[ids]               # (T, K1)
    kg = G.EG - xg + Eh.unsqueeze(1)
    ku = G.EUP - xu + Eh.unsqueeze(1)
    old = os.environ.get("ZK_MOE_OLD", "0") != "0"
    if old:
        accg = torch.empty((T, K1, de), dtype=torch.int64, device=dev)
        accu = torch.empty_like(accg)
        for e in torch.unique(ids).tolist():
            rows, slot = torch.where(ids == e)
            accg[rows, slot] = G.imm(qp[rows], Ly.Wge[e])
            accu[rows, slot] = G.imm(qp[rows], Ly.Wue[e])
    else:
        accg = G.moe_expert_mm(qp, ids, Ly.Wge)
        accu = G.moe_expert_mm(qp, ids, Ly.Wue)
    sgt = gd.satshift_pack(accg, kg.unsqueeze(-1), torch.zeros_like(accg), 1 << 14)
    av = G.tab_silu_gate(dev)[sgt["q"] + (1 << 14)]
    sut = gd.satshift_pack(accu, ku.unsqueeze(-1), torch.zeros_like(accu), 10 << -G.EUP)
    ru = gd.rq_pack(sut["q"], cb)                                      # rows (t, slot)
    m = av * ru["q"]
    rmq = gd.rq_pack(m, cb, B=G.Y_B)
    es = rmq["e"] + ru["e"] + xd
    Et = es.max(dim=1).values
    fl = torch.zeros_like(es)
    fl[torch.arange(T, device=dev), es.argmax(dim=1)] = 1
    so = Et.unsqueeze(1) - es
    MOE_SHIFT_MAX[0] = max(MOE_SHIFT_MAX[0], int(so.max()))
    if MOE_SHIFT_MAX[0] > tb.SR_KMAX:
        # the proof fixes the shift as Et - es through the SR table (k <= SR_KMAX); the model clamps it there,
        # which only matters for a slot 25+ binades below the token's largest (omega is 0 from 15 on)
        raise ValueError(f"MoE slot shift beyond {tb.SR_KMAX} (a slot far below the token's largest): not provable")
    om = G.gsr(ww, so)
    r = rmq["q"] * om.unsqueeze(-1)
    r2 = gd.rq_pack(r.reshape(T, K1 * de), cb, B=G.Y9_B)
    q2 = r2["q"].reshape(T, K1, de)
    accd = torch.zeros((T, cfg.d), dtype=torch.int64, device=dev)
    if old:
        for e in torch.unique(ids).tolist():
            rows, slot = torch.where(ids == e)
            accd.index_add_(0, rows, G.imm(q2[rows, slot], Ly.Wde[e]))
    else:
        G.moe_expert_mm(q2, ids, Ly.Wde, out=accd)
    kd = -(Ly.eWdc + r2["e"] + Et + G.EUP + G.EA - G.W_FRAC + M.f_h)
    sy = gd.sat_sr_pack(accd, kd, G.moe_sat_kmax(cfg))
    y = sy["y"]
    assert torch.equal(y, G.moe(M, Ly, qp, Eh))
    yh, yl = gd.limbs(y)
    pk = lambda v: mdl_p2t(v)
    return dict(acc_r=acc_r, z=sz["q"], zo=sz["o"], zwh=sz["wh"], s16=s16, s12=s12, a=a, sel=sel.to(torch.int64),
                dfl=dfl, jt=jt, th=th, idx=idx, ids=ids, g=g, S=S.squeeze(1), w=w, ww=ww, xg=xg, xu=xu, xd=xd,
                kg=kg, ku=ku, pkg=pk(kg), pku=pk(ku), accg=accg, accu=accu, c=sgt["q"], co=sgt["o"],
                cwh=sgt["wh"], av=av, u=sut["q"], uo=sut["o"], uwh=sut["wh"], ru=ru, m=m, rm=rmq, es=es, Et=Et,
                fl=fl, so=so, om=om, r2=r2, q2=q2, accd=accd, kd=kd, y=y, yh=yh, yl=yl, yo=sy["o"],
                ywh=sy["wh"])


_P2W = {}
P2W = 128


def p2_dev(k, dev="cuda"):
    """torch.tensor([tb.p2(int(x)) for x in k.tolist()], device=dev) (2^x mod p, int64) without reading k:
    a table over [-P2W, P2W] (SYNC_BATCH; k outside it fails a witness check, deferred in the prove pass)."""
    if not SYNC_BATCH:
        return torch.tensor([tb.p2(int(x)) for x in k.tolist()], device=dev)
    k = k.to(dev)
    t = _P2W.get(str(k.device))
    if t is None:
        t = _P2W[str(k.device)] = torch.tensor([tb.p2(j) for j in range(-P2W, P2W + 1)], dtype=torch.int64,
                                               device=k.device)
    G._check(((k >= -P2W) & (k <= P2W)).all(), "p2_dev: exponent outside [-128, 128]")
    return t[(k.to(torch.int64) + P2W).clamp(0, 2 * P2W)]      # (clamped: a failing k reads no memory beyond t)


def mdl_p2t(k):
    return tb.p2t(k).to(torch.int64)


def bits_of(v, nb):
    return [(v >> i) & 1 for i in range(nb)]


def oh_slot(ctx, label, eb_name, slot, nbE, t, pt, val, getbits):
    """A claim OH(pt) on the one-hot of a slot's expert index (bits tensor eb_name: nbE blocks over
    (slot bits, t)) -> claims on the bit planes at (bits(slot), point)."""
    F = ctx.F
    pe, pm = pt[:, :nbE], pt[:, nbE:]
    coefs, polys, expr = [], [], None
    for i in range(nbE):
        coefs += eq1_coefs(ctx, pe[:, i])
        polys.append(Poly.var(i))
        e = ("+", ("*", ("c", 2 * i), ("p", i)), ("c", 2 * i + 1))
        expr = e if expr is None else ("*", expr, e)
    prog = Prog(polys, expr, coefs)
    rho, fin = ctx.sumcheck(label + b"-oh", t, 1, [(FULL, 0)] * nbE, _prover_claim(ctx, lambda: val),
                            tabs=(lambda: [Tab(f32(b), FULL) for b in getbits()]) if ctx.proving else None,
                            prog=prog, eq_r=pm)
    return rho, fin


class MoE:
    """MoE of a sub-block: router, top-k, slots, experts (gathered products), merged down."""

    def __init__(self, gp, p, Ly, hc, getw):
        self.gp, self.p, self.Ly, self.hc, self.getw = gp, p + "e.", Ly, hc, getw
        self.gname = self.p + "moe"
        cfg = gp.M.cfg
        self.E, self.k, self.de = cfg.E, cfg.topk_e, cfg.de
        self.K1 = self.k + 1
        self.lk = log2(self.k)
        self.cbr = min(5, (self.E & -self.E).bit_length() - 1)
        self.KE = self.E >> self.cbr
        self.cbe = min(gp.cb, log2(self.de))
        self.Kde = self.de >> self.cbe
        self.nbE = nbits(self.E + 1)
        self.nbj = nbits(self.E)
        self.dyn = tb.DYN0 + 2 * Ly.l
        self.ld = log2(gp.M.cfg.d)
        self.lde = log2(self.de)

    # ------------------------------------------------------------ declarations
    EF = ("c", "co", "cwh", "av", "u", "uo", "uwh", "qu", "qm", "q2")

    def declare(self):
        gp, p, t = self.gp, self.p, self.gp.t
        K1, Ke = self.K1, self.K1 * self.Kde
        nbu = self.cbe + nbits(self.Kde)
        nb2 = self.cbe + nbits(Ke)
        rows = lambda pre, fields, kb=1: [(pre + f, kb, t) for f in fields]
        items = [(p + f, self.KE, self.cbr + t) for f in ("z", "zo", "zwh", "s16", "s12", "sel", "dfl")] \
            + [(p + "jt", self.nbj, t), (p + "th", 1, t)] \
            + [(p + "eb", self.nbE, self.lk + t)] + [(p + f, 1, self.lk + t) for f in ("g", "w", "xg", "xu", "xd")] \
            + rows(p, ("Et",)) + rows(p, ("fl", "om", "pkg", "pku"), K1) + rows(p + "so.", SR_F, K1) \
            + [(p + f, Ke, self.cbe + t) for f in self.EF] \
            + rows(p + "ru.", RQ_F, K1) + [(p + "ru.jb", nbu * K1, t)] + rows(p + "rm.", RQ_F, K1) \
            + [(p + "rm.jb", nbu * K1, t)] + rows(p + "r2.", RQ_F) + [(p + "r2.jb", nb2, t)] \
            + rows(p + "sd.", SRX_F) + [(p + f, gp.Kd, gp.cb + t) for f in ("yh", "yl", "yo", "ywh")]
        gp.ctx.group(p + "moe", items)

    @host_tensors
    def tensors(self):
        p, cb, cbe, cbr = self.p, self.gp.cb, self.cbe, self.cbr
        w = self.getw()
        T = w["z"].shape[0]
        K1 = self.K1
        out = {}
        for f in ("z", "zo", "zwh", "s16", "s12", "sel", "dfl"):
            out[p + f] = rm(w[f], cbr)
        out[p + "jt"] = tcat([f32(b) for b in bits_of(w["jt"], self.nbj)])
        out[p + "th"] = f32(w["th"])
        out[p + "eb"] = tcat([rm(b, self.lk) for b in bits_of(w["idx"], self.nbE)])
        for f in ("g", "w", "xg", "xu", "xd"):
            out[p + f] = rm(w[f][:, :self.k], self.lk)
        out[p + "Et"] = f32(w["Et"])
        tr = lambda v: f32(v.T.contiguous())
        for f in ("fl", "om", "pkg", "pku"):
            out[p + f] = tr(w[f])
        so = sr_pack(w["so"].T.contiguous())
        for f in SR_F:
            out[p + "so." + f] = f32(so[f])
        ex = lambda X: rm(X.reshape(T, -1), cbe)
        for f in self.EF:
            src = {"qu": w["ru"]["q"], "qm": w["rm"]["q"], "q2": w["q2"]}.get(f, w.get(f))
            out[p + f] = ex(src)
        for pre, r in (("ru.", w["ru"]), ("rm.", w["rm"])):
            for f in RQ_F:
                out[p + pre + f] = tr(r[f])
            out[p + pre + "jb"] = tcat([tr(b) for b in r["jb"]])
        for f in RQ_F:
            out[p + "r2." + f] = f32(w["r2"][f])
        out[p + "r2.jb"] = tcat([f32(b) for b in w["r2"]["jb"]])
        sd = sr_pack(w["kd"])
        for f in SRX_F:
            out[p + "sd." + f] = f32(sd[f])
        out[p + "yh"], out[p + "yl"] = rm(w["yh"], cb), rm(w["yl"], cb)
        out[p + "yo"], out[p + "ywh"] = rm(w["yo"], cb), rm(w["ywh"], cb)
        return out

    EXPERTS = ("Wge", "Wue", "Wde")

    def weight_items(self):
        """The router (layer weight group); the expert stacks are groups of their own (expert_items)."""
        p, gp, cb = self.p, self.gp, self.gp.cb
        return [(p + "Wr", gp.Kd * self.KE, cb + self.cbr, (gp.Kd, self.KE))]

    def expert_items(self, nm):
        """One expert stack (E + 1 experts) as its own PCS group: a single stack is 4 B x 3.6e9 entries
        in field layout, so the three are never laid out at once."""
        gp, cb, cbe = self.gp, self.gp.cb, self.cbe
        Ke = gp.Kd * self.Kde
        return [(self.p + nm, (self.E + 1) * Ke, cb + cbe, False)]

    def weight_tensors(self):
        return {self.p + "Wr": wl(self.Ly.Wr, self.gp.cb, self.cbr)}

    def expert_tensor(self, nm):
        """Stack nm in field layout, filled expert by expert (no concatenation copy)."""
        cb, cbe = self.gp.cb, self.cbe
        Ws = getattr(self.Ly, nm)
        ci, co = (cbe, cb) if nm == "Wde" else (cb, cbe)
        n = Ws[0].numel()
        out = torch.empty(Ws.shape[0] * n, dtype=torch.int32, device="cuda")
        for e in range(Ws.shape[0]):
            out[e * n:(e + 1) * n] = wl(Ws[e].cuda(non_blocking=True), ci, co)
        return {self.p + nm: out}

    def y_names(self):
        return self.p + "yh", self.p + "yl"

    def gety(self):
        w = self.getw()
        return w["yh"], w["yl"]

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.p + "moe", self.tensors() if ctx.P else None)

    # ------------------------------------------------------------ helpers
    def _pubcol(self, db, name, vec, c, kind=COL):
        """A public column (vector over the block-major index of a COL c / ROW c table)."""
        ctx = self.gp.ctx
        v = vec.to(torch.int64)
        if kind == COL:
            K = v.numel() >> c

            def fn(pt):
                Xr = v.reshape(K, -1)
                return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
            return db.col(name, lambda: f32(v), R_pub(ctx, fn), kind=COL, c=c)

        def fnr(pt):
            return mle_host(ctx, v, pt).reshape(-1, 1)
        return db.col(name, lambda: f32(v), R_pub(ctx, fnr), kind=ROW, c=c, shared=True)

    def _r_slot(self, name, kb_map):
        """Claims from a ROW (non-shared) column of the expert domain (block = slot * Kde + fb):
        route block b to tensor name (K1 blocks over t); the shared slot may be a constant."""
        ctx, Kde = self.gp.ctx, self.Kde

        def f(pt, vals):
            d = {}
            for b in range(vals.shape[1]):
                if b % Kde == 0:
                    d[b // Kde] = vals[:, b]
                # the verifier's check (the prover's values are its own: not read)
                elif not ctx.P and not np.array_equal(fred(np.asarray(vals[:, b])), fred(np.asarray(vals[:, b - b % Kde]))):
                    raise ValueError(f"{name}: per-slot column differs across blocks")
            kb_map(pt, d)
        return f

    # ------------------------------------------------------------ prove pass
    def steps(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        cb, t, Kd, T = gp.cb, gp.t, gp.Kd, gp.T
        cbe, Kde, K1, k, E = self.cbe, self.Kde, self.K1, self.k, self.E
        Ke = K1 * Kde
        P_ = ctx.P
        W = self.getw if P_ else None
        HW = self.hc.getw if P_ else None
        M = gp.M
        D = ctx.D
        # ---- output y = clamp(ShiftRound(accd, kd), +-AMAX) as limbs (gadgets.sat_sr_elem)
        db = DB(ctx, p + "moe.out", cb + t, Kd)
        acc = db.col("accd", lambda: rm(W()["accd"], cb), R_virt(ctx, (p, "accd")))
        yh = db.col(p + "yh", lambda: rm(W()["yh"], cb), R_blk(ctx, p + "yh"))
        yl = db.col(p + "yl", lambda: rm(W()["yl"], cb), R_blk(ctx, p + "yl"))
        yo = db.col(p + "yo", lambda: rm(W()["yo"], cb), R_blk(ctx, p + "yo"))
        ywh = db.col(p + "ywh", lambda: rm(W()["ywh"], cb), R_blk(ctx, p + "ywh"))
        sr = {f: db.col(p + "sd." + f, (lambda f=f: f32(sr_pack(W()["kd"])[f])), R_blk(ctx, p + "sd." + f),
                        kind=ROW, c=cb, shared=True) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        gd.sat_sr_elem(db, acc, (1 << 12) * yh + yl, yo, ywh, sr, G.moe_sat_kmax(M.cfg))
        gd.limb_elem(db, yh, yl)
        db.run()
        # ---- per-token rows: Requant8 of the router-scaled row, the down shift
        db = DB(ctx, p + "moe.trows", t)
        r2 = gd.rq_rows(ctx, db, p + "r2.", lambda: W()["r2"], Ke, cbe, (p, "asel2"), B=G.Y9_B)
        Et = db.col(p + "Et", lambda: f32(W()["Et"]), R_blk(ctx, p + "Et"))
        Kc = -(Ly.eWdc + G.EUP + G.EA - G.W_FRAC + M.f_h)
        gd.sr_tuple_rows(ctx, db, p + "sd.", lambda: W()["kd"], Kc - r2["e"] - Et)
        db.run()
        # ---- per (token, slot) rows: Requant8 of u and m (K1 blocks)
        db = DB(ctx, p + "moe.srows", t, K1)
        ru = gd.rq_rows(ctx, db, p + "ru.", lambda: W()["ru"], Kde, cbe, (p, "aselu"), kb=K1)
        rmm = gd.rq_rows(ctx, db, p + "rm.", lambda: W()["rm"], Kde, cbe, (p, "aselm"), B=G.Y_B, kb=K1)
        db.run()
        # ---- slot scales omega, the exponent max Et, the expert shifts (one domain over t, K1 groups)
        self.omega_steps()
        # ---- expert elementwise over (cbe + t) x K1 Kde
        self.expert_elem()
        # ---- slots: dynamic multiset side, router weights
        self.slot_steps()
        # ---- router: SatShift, sigmoid scores, top-k, multiset candidate side
        self.router_steps()
        if not ctx.active:
            return
        self.gathers()
        self.products()

    def omega_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, K1, k = gp.t, self.K1, self.k
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        D = ctx.D
        Ly = self.Ly
        E = self.E
        db = DB(ctx, p + "moe.om", t, 1)
        Et = db.col(p + "Et", lambda: f32(W()["Et"]), R_blk(ctx, p + "Et"))
        Eh = db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"))
        d = db.dom
        fsum = Poly.const(0)

        def blk(name, s):
            return lambda pt, vals: ctx.claim(name, pt, {s: vals[:, 0]})

        def slotv(name, s):
            # value of a (T x k) slot tensor at slot s: (bits(s), t)
            return lambda pt, vals: ctx.claim(name, cat(const_pt(D, bits_of(s, self.lk)), pt), {0: vals[:, 0]})
        for s in range(K1):
            col = lambda nm, fn, route: db.col(f"{nm}{s}", fn, route)
            routed = s < k
            em = col("em", lambda s=s: f32(W()["rm"]["e"][:, s]), blk(p + "rm.e", s))
            eu = col("eu", lambda s=s: f32(W()["ru"]["e"][:, s]), blk(p + "ru.e", s))
            if routed:
                xd = col("xd", lambda s=s: f32(W()["xd"][:, s]), slotv(p + "xd", s))
                xg = col("xg", lambda s=s: f32(W()["xg"][:, s]), slotv(p + "xg", s))
                xu = col("xu", lambda s=s: f32(W()["xu"][:, s]), slotv(p + "xu", s))
                ww = col("ww", lambda s=s: f32(W()["w"][:, s]), slotv(p + "w", s))
            else:
                xd, xg, xu = (Poly.const(int(v)) for v in (Ly.eWde[E], Ly.eWge[E], Ly.eWue[E]))
                ww = Poly.const(1 << G.W_FRAC)
            fl = col("fl", lambda s=s: f32(W()["fl"][:, s]), blk(p + "fl", s))
            om = col("om", lambda s=s: f32(W()["om"][:, s]), blk(p + "om", s))
            pkg = col("pkg", lambda s=s: f32(W()["pkg"][:, s]), blk(p + "pkg", s))
            pku = col("pku", lambda s=s: f32(W()["pku"][:, s]), blk(p + "pku", s))
            so = {f: col("so" + f, (lambda f=f, s=s: f32(sr_pack(W()["so"][:, s])[f])), blk(p + "so." + f, s))
                  for f in SR_F}
            es = em + eu + xd
            d.lookup(tb.SR, *[so[f] for f in SR_F])
            d.zero(so["k"] - (Et - es - tb.SR_KMIN))
            gd.sr_elem(db, ww, om, so)
            d.lookup(24, Et - es)
            d.zero(fl * (1 - fl))
            d.zero(fl * (Et - es))
            fsum = fsum + fl
            d.lookup(tb.POW, G.EG - xg + Eh + tb.POW_OFF, pkg)
            d.lookup(tb.POW, G.EUP - xu + Eh + tb.POW_OFF, pku)
        d.zero(fsum - 1)
        db.run()

    def expert_elem(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, K1, Kde, cbe, k, E = gp.t, self.K1, self.Kde, self.cbe, self.k, self.E
        Ke = K1 * Kde
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        D = ctx.D
        Ly = self.Ly
        T = gp.T
        ex = lambda X: rm(X.reshape(T, -1), cbe)
        db = DB(ctx, p + "moe.e", cbe + t, Ke)
        accg = db.col("accg", lambda: ex(W()["accg"]), R_virt(ctx, (p, "accg")))
        accu = db.col("accu", lambda: ex(W()["accu"]), R_virt(ctx, (p, "accu")))
        cc = {f: db.col(p + f, (lambda f=f: ex({"qu": W()["ru"]["q"], "qm": W()["rm"]["q"], "q2": W()["q2"]}.get(f) if f in ("qu", "qm", "q2") else W()[f])),
                        R_blk(ctx, p + f)) for f in self.EF}
        rep = lambda v: f32(v.T.contiguous().repeat_interleave(Kde, dim=0))          # (T, K1) -> blocks
        Eh = db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"),
                    kind=ROW, c=cbe, shared=True)
        e2 = db.col(p + "r2.e", lambda: f32(W()["r2"]["e"]), R_blk(ctx, p + "r2.e"), kind=ROW, c=cbe, shared=True)
        s2 = db.col(p + "r2.s", lambda: f32(W()["r2"]["s"]), R_blk(ctx, p + "r2.s"), kind=ROW, c=cbe, shared=True)

        def per_slot(name, data, tens, routed_only=False):
            def mp(pt, d):
                for s, v in d.items():
                    if routed_only and s >= k:
                        const = {"xg": Ly.eWge[E], "xu": Ly.eWue[E]}[tens]
                        if not ctx.P and not np.array_equal(fred(np.asarray(v)), np.asarray(pub_c(D, int(const)))):
                            raise ValueError("shared slot constant")
                        continue
                    if routed_only:
                        ctx.claim(p + tens, cat(const_pt(D, bits_of(s, self.lk)), pt), {0: v})
                    else:
                        ctx.claim(p + tens, pt, {s: v})
            return db.col(name, data, self._r_slot(name, mp), kind=ROW, c=cbe)
        xg = per_slot("xg", lambda: rep(W()["xg"]), "xg", True)
        xu = per_slot("xu", lambda: rep(W()["xu"]), "xu", True)
        pkg = per_slot("pkg", lambda: rep(W()["pkg"]), "pkg")
        pku = per_slot("pku", lambda: rep(W()["pku"]), "pku")
        eru = per_slot("ru.e", lambda: rep(W()["ru"]["e"]), "ru.e")
        sru = per_slot("ru.s", lambda: rep(W()["ru"]["s"]), "ru.s")
        erm = per_slot("rm.e", lambda: rep(W()["rm"]["e"]), "rm.e")
        srm = per_slot("rm.s", lambda: rep(W()["rm"]["s"]), "rm.s")
        om = per_slot("om", lambda: rep(W()["om"]), "om")
        d = db.dom
        gd.satshift_elem_ext(db, accg, cc["c"], cc["co"], cc["cwh"], G.EG - xg + Eh, pkg, 0, 1 << 14)
        d.lookup(gt.SILUG, cc["c"] + (1 << 14), cc["av"])
        Bu = 10 << -G.EUP
        gd.satshift_elem_ext(db, accu, cc["u"], cc["uo"], cc["uwh"], G.EUP - xu + Eh, pku, 0, Bu)
        gd.bound_elem(db, cc["u"], Bu)
        gd.rq_elem(db, cc["u"], cc["qu"], eru, sru)
        gd.rq_elem(db, cc["av"] * cc["qu"], cc["qm"], erm, srm, G.Y_B)
        gd.rq_elem(db, cc["qm"] * om, cc["q2"], e2, s2, G.Y9_B)
        db.run()

    def slot_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, k, lk, E = gp.t, self.k, self.lk, self.E
        W = self.getw if ctx.P else None
        D = ctx.D
        db = DB(ctx, p + "moe.s", lk + t, 1)
        sl = lambda f: (lambda: rm(W()[f][:, :k], lk))
        bits = [db.col(f"eb{i}", (lambda i=i: rm((W()["idx"] >> i) & 1, lk)), R_blk(ctx, p + "eb", bmap=lambda b, i=i: i))
                for i in range(self.nbE)]
        g = db.col(p + "g", sl("g"), R_blk(ctx, p + "g"))
        w = db.col(p + "w", sl("w"), R_blk(ctx, p + "w"))
        xs = [db.col(p + f, sl(f), R_blk(ctx, p + f)) for f in ("xg", "xu", "xd")]

        def r_sum(pt, vals):
            # S(t) = sum_s g(s, t) = k g~(1/2.., t)
            ctx.claim(p + "g", cat(half_pt(D, lk), pt), {0: claim_scaled(ctx, vals[:, 0], pow(k, P - 2, P))})
        S = db.col("S", lambda: f32(W()["S"]), r_sum, kind=ROW, c=lk)
        ti = self._pubcol(db, "ti", torch.arange(gp.T, device="cuda"), lk, kind=ROW)
        d = db.dom
        e = Poly.const(0)
        for i, b in enumerate(bits):
            d.zero(b * (1 - b))
            e = e + (1 << i) * b
        d.lookup(24, E - 1 - e)
        d.lookup(self.dyn, ti, e, g, *xs, dynamic=True)
        gd.div_elem(db, int(round(gp.M.cfg.rscale * 4)) * g, S + 1, w, 1 << (G.W_FRAC - 2), 13)
        db.run()

    def router_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, cbr, KE, E = gp.t, self.cbr, self.KE, self.E
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        Ly = self.Ly
        db = DB(ctx, p + "moe.r", cbr + t, KE)
        accr = db.col("accr", lambda: rm(W()["acc_r"], cbr), R_virt(ctx, (p, "accr")))
        cc = {f: db.col(p + f, (lambda f=f: rm(W()[f], cbr)), R_blk(ctx, p + f))
              for f in ("z", "zo", "zwh", "s16", "s12", "sel", "dfl")}
        rowc = lambda name, fn: db.col(name, fn, R_blk(ctx, name), kind=ROW, c=cbr, shared=True)
        Eh = rowc(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]))
        pEh = rowc(self.hc.p + "n2.pEh", lambda: f32(HW()["n2"]["pEh"]))
        th = rowc(p + "th", lambda: f32(W()["th"]))
        jb = [db.col(f"jt{i}", (lambda i=i: f32((W()["jt"] >> i) & 1)), R_blk(ctx, p + "jt", bmap=lambda b, i=i: i),
                     kind=ROW, c=cbr, shared=True) for i in range(self.nbj)]
        jt = sum(((1 << i) * b for i, b in enumerate(jb)), Poly.const(0))
        kcv = (-G.R_E - Ly.eWr).to(torch.int64)
        kc = self._pubcol(db, "kcr", rm(kcv.unsqueeze(0), cbr), cbr)
        pk = self._pubcol(db, "pkr", rm(torch.tensor([tb.p2(int(x)) for x in kcv.tolist()], device="cuda").unsqueeze(0), cbr), cbr)
        bias = self._pubcol(db, "rbias", rm(Ly.rbias.to(torch.int64).unsqueeze(0), cbr), cbr)
        jidx = self._pubcol(db, "jidx", torch.arange(E, device="cuda"), cbr)
        xs = [self._pubcol(db, nm, rm(v[:E].to(torch.int64).unsqueeze(0), cbr), cbr)
              for nm, v in (("xgp", Ly.eWge), ("xup", Ly.eWue), ("xdp", Ly.eWde))]
        ti = self._pubcol(db, "ti", torch.arange(gp.T, device="cuda"), cbr, kind=ROW)
        d = db.dom
        gd.satshift_elem_ext(db, accr, cc["z"], cc["zo"], cc["zwh"], kc + Eh, pk * pEh, 0, 1 << 15)
        d.lookup(gt.RSIG, cc["z"] + (1 << 15), cc["s16"], cc["s12"])
        a = cc["s16"] + bias
        sel, df = cc["sel"], cc["dfl"]
        d.zero(sel * (1 - sel))
        d.zero(df * (1 - df))
        d.zero(df * (a - th))
        d.lookup(24, (1 - df) * (sel * (a - th - 1) + (1 - sel) * (th - a - 1))
                 + df * (sel * (jt - jidx) + (1 - sel) * (jidx - jt - 1)))
        d.lookup(self.dyn, ti, jidx, cc["s12"], *xs, num=-sel)
        db.run()
        # per-row: threshold index bits, count of selected
        db = DB(ctx, p + "moe.rrows", t, 1)
        jb = [db.col(f"jt{i}", (lambda i=i: f32((W()["jt"] >> i) & 1)), R_blk(ctx, p + "jt", bmap=lambda b, i=i: i))
              for i in range(self.nbj)]

        def r_th(pt, vals):
            ctx.claim(p + "th", pt, {0: vals[:, 0]})
            ctx.put((p, "th"), (pt, vals))
        db.col(p + "th", lambda: f32(W()["th"]), r_th)
        cnt = db.col("selcnt", lambda: f32(W()["sel"].sum(1)), R_virt(ctx, (p, "selcnt")))
        jt = sum(((1 << i) * b for i, b in enumerate(jb)), Poly.const(0))
        for b in jb:
            db.dom.zero(b * (1 - b))
        db.dom.lookup(24, E - 1 - jt)
        db.dom.zero(cnt - self.k)
        db.run()

    def gathers(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, cbr, KE, cbe, Kde, K1, T = gp.t, self.cbr, self.KE, self.cbe, self.Kde, self.K1, gp.T
        W = self.getw if ctx.P else None
        Ly = self.Ly
        ex = lambda X: rm(X.reshape(T, -1), cbe)
        # threshold: th = a_{jt}, count = sum sel^2
        (pt, vth), = ctx.take((p, "th"))
        (pc, vc), = ctx.take((p, "selcnt"))
        assert _same_point(pt, pc)
        bias = rm(Ly.rbias.to(torch.int64).unsqueeze(0).expand(T, -1), cbr)

        def bias_pub(rho, vals):
            if not ctx.P:
                exp = np.stack([mle_host(ctx, bias.reshape(KE, -1)[b], rho) for b in range(KE)], axis=1)
                if not np.array_equal(fred(exp), fred(np.asarray(vals))):
                    raise ValueError("router bias")
        gather_rowsum(ctx, b"moe-th", t, pt, KE, cbr,
                      [(p + "s16", lambda: rm(W()["s16"], cbr), R_blk(ctx, p + "s16")),
                       ("rbias", lambda: f32(bias), bias_pub),
                       (p + "sel", lambda: rm(W()["sel"], cbr), R_blk(ctx, p + "sel"))],
                      lambda c: c[0] + c[1], 2, vth[:, 0], vc[:, 0], p + "jt", lambda: bits_of(W()["jt"], self.nbj))
        # Requant8 minimality of u, m per (token, slot), and of the token row
        for key, pre, fname, h in (("aselu", "ru.", "u", lambda c: c[0]), ("aselm", "rm.", "m", lambda c: c[0] * c[1])):
            (pa, va), = ctx.take((p, key))
            for s in range(K1):
                if fname == "u":
                    cols = [(p + "u", (lambda s=s: rm(W()["u"][:, s], cbe)),
                             R_blk(ctx, p + "u", bmap=lambda b, s=s: s * Kde + b))]
                else:
                    cols = [(p + "av", (lambda s=s: rm(W()["av"][:, s], cbe)),
                             R_blk(ctx, p + "av", bmap=lambda b, s=s: s * Kde + b)),
                            (p + "qu", (lambda s=s: rm(W()["ru"]["q"][:, s], cbe)),
                             R_blk(ctx, p + "qu", bmap=lambda b, s=s: s * Kde + b))]
                nbu = cbe + nbits(Kde)
                gather_rowsum(ctx, b"moe-g" + fname.encode(), t, pa, Kde, cbe, cols, h, None, va[:, s], None,
                              _JbSlot(p + pre + "jb", s, K1, nbu),
                              (lambda s=s, pre=pre: [b[:, s] for b in W()[pre[:-1]]["jb"]]))
        (pa, va), = ctx.take((p, "asel2"))
        gather_rowsum(ctx, b"moe-g2", t, pa, K1 * Kde, cbe,
                      [(p + "qm", lambda: ex(W()["rm"]["q"]), R_blk(ctx, p + "qm")),
                       ("omx", lambda: f32(W()["om"].repeat_interleave(self.de, dim=1).reshape(T, -1)
                                           .reshape(T, K1 * Kde, 1 << cbe).permute(1, 0, 2)), self._om_route())],
                      lambda c: c[0] * c[1], None, va[:, 0], None, p + "r2.jb", lambda: W()["r2"]["jb"])

    def _om_route(self):
        """omega as a FULL column over (cbe + t) x K1 Kde: its final is per block, constant over f."""
        ctx, p, Kde = self.gp.ctx, self.p, self.Kde

        def f(rho, vals):
            # om(slot, t) does not depend on the in-block f bits: claim at the row part of rho
            cbe = self.cbe
            for b in range(vals.shape[1]):
                if b % Kde == 0:
                    ctx.claim(p + "om", rho[:, cbe:], {b // Kde: vals[:, b]})
                elif not ctx.P and not np.array_equal(fred(np.asarray(vals[:, b])), fred(np.asarray(vals[:, b - b % Kde]))):
                    raise ValueError("omega blocks")
        return f

    def products(self):
        """Router matmul; gate / up and down as gathered products (two phases each)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, t, Kd, T = gp.cb, gp.t, gp.Kd, gp.T
        P_ = ctx.P
        W = self.getw if P_ else None
        HW = self.hc.getw if P_ else None
        Ly = self.Ly
        F, Gx = ctx.F, ctx.G
        D = ctx.D
        # router
        cl = []
        for pt, vals in ctx.take((p, "accr")):
            po, v = combine_blocks(ctx, pt[:, :self.cbr], vals, nbits(self.KE))
            cl.append((po, pt[:, self.cbr:], v))
        matmul(ctx, b"moe-router", self.hc.p + "qp2", (lambda: rm(HW()["n2"]["qp"], cb)) if P_ else None, Kd, T,
               p + "Wr", Ly.Wr if P_ else None, self.KE, cb, cl, cbo=self.cbr)
        # gate / up: claims at one point of the expert domain, per block (slot, fb); a split expert
        # domain gives one claim pair per sub-domain, at points whose top token bits are fixed
        cg, cu = ctx.take((p, "accg")), ctx.take((p, "accu"))
        assert len(cg) == len(cu) and len(cg) & (len(cg) - 1) == 0
        nhi = nbits(len(cg))
        for j, ((pg, vg), (pu, vu)) in enumerate(zip(cg, cu)):
            # the gate and up claims at one point: both points are the verifier's own (challenge draws, fixed top
            # token bits), so this is a check of the verifier's bookkeeping, not of the prover; compared as host ints
            # outside the recorder's array_equal hook (recording it would equate two plain copies)
            assert _same_point(pg, pu)
            self.gathered(b"moe-gu" + (b"#%d" % j if nhi else b""), pg, [vg, vu], [p + "Wge", p + "Wue"],
                          [Ly.Wge, Ly.Wue], up=True, hi=(nhi, j))
        cd = ctx.take((p, "accd"))
        for j, (pdn, vdn) in enumerate(cd):
            self.down(pdn, vdn, b"" if len(cd) == 1 else b"#%d" % j)

    def _eb_bits(self, s):
        W = self.getw
        if s < self.k:
            return bits_of(W()["idx"][:, s], self.nbE)
        return bits_of(torch.full((self.gp.T,), self.E, dtype=torch.int64, device="cuda"), self.nbE)

    def gathered(self, label, pt, vals_list, wnames, Ws, up=True, hi=(0, 0)):
        """Claims acc_i(slot, t, n) at the expert-domain point pt (vals (D, K1 Kde) each) with
        acc_i = sum_c qp2(t, c) W_i[e(t, slot)](c, n) -> qp2 claim and stacked weight claims.
        hi = (s, j): the top s token bits of pt are fixed to j (a sub-domain claim), so the first
        sumcheck runs over that token range only."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cbe, Kde, K1, t, T = self.cbe, self.Kde, self.K1, gp.t, gp.T
        F, Gx, D = ctx.F, ctx.G, ctx.D
        P_ = ctx.P
        HW = self.hc.getw if P_ else None
        ld = self.ld
        tau = ctx.chal(nbits(Kde)) if Kde > 1 else np.zeros((D, 0), dtype=np.int64)
        gam = ctx.chal(len(vals_list))
        rn = cat(pt[:, :cbe], tau)                      # point over de
        rt = pt[:, cbe:]
        nhi, jhi = hi
        ts = t - nhi                                    # free token bits
        rows = slice(jhi << ts, (jhi + 1) << ts)
        tail = rt[:, ts:]
        bw = ctx.chal(K1)

        def claim_():
            vs = []                                      # per slot combined value
            for s in range(K1):
                v = F.zero
                for i, vals in enumerate(vals_list):
                    vv = ctx.blockcomb(tau, np.asarray(vals)[:, s * Kde:(s + 1) * Kde])
                    v = F.add(v, F.mul(F.c(gam[:, i]), F.c(vv)))
                vs.append(np.array(v, dtype=np.int64))
            c = F.zero
            for s in range(K1):
                c = F.add(c, F.mul(F.c(bw[:, s]), F.c(vs[s])))
            return c
        claim = _prover_claim(ctx, claim_)

        def wfold(rn_, Wst):
            """(E + 1, d) ext: W_e(c, rn) for every expert (W stacked (E+1, d, de) int8)."""
            e_n = Gx.eq_table(rn_)[:, :self.de].contiguous()
            nE = Wst.shape[0]
            return Gx.rowdot(Wst.reshape(-1).contiguous(), e_n, nE * gp.M.cfg.d, self.de)

        def tabs1():
            Wc = None
            for i, Wst in enumerate(Ws):
                f = wfold(rn, Wst)                                            # (D, nE d)
                f = Gx.scale(f, np.asarray(gam[:, i], dtype=np.int64))
                Wc = f if Wc is None else Gx.add(Wc, f)
            Wc = Wc.reshape(D, -1, gp.M.cfg.d)                                # (D, nE, d)
            ids = self.getw()["ids"][rows]                                    # (T', K1)
            Wg = Wc[:, ids.T.reshape(-1)]                                     # (D, K1 T', d): [slot][t][c]
            A = f32(HW()["n2"]["qp"][rows]).reshape(-1)                       # [t][c]
            return [Tab(Gx.eq_table(rt[:, :ts]), ROW, ld, shared=True), Tab(A, ROW, 0, shared=True),
                    Tab(Wg.reshape(D, -1).contiguous(), FULL)]
        shapes = [(ROW, ld), (ROW, 0), (FULL, 0)]
        rho, fin = ctx.sumcheck(label + b"-1", ld + ts, K1, shapes, np.array(claim), tabs=tabs1 if ctx.proving else None,
                                terms=[(np.array(F.one), [0, 1, 2])], bw=bw)
        rc, rt2 = rho[:, :ld], cat(rho[:, ld:], tail)
        check_eq(ctx, label, fin[0], rt[:, :ts], rho[:, ld:])
        # qp2 at (rc, rt2): tensor rm(qp2, cb) blocks of (cb + t)
        cb = gp.cb
        ctx.point_claim(self.hc.p + "qp2", cat(rc[:, :cb], rt2, rc[:, cb:]), fin[1][:, 0],
                        data=rm(HW()["n2"]["qp"], cb) if P_ else None)
        self.phase2(label, rt2, [fin[2][:, s] for s in range(K1)], rc, rn, wnames, Ws, gam, inner="c")

    def phase2(self, label, rt, wvals, rx, rn, wnames, Ws, gam, inner):
        """Gathered rows W_i[e(t, s)](x, n) at (rx, rt) for each slot s (wvals[s], combined by gam)
        -> one-hot claims per slot and stacked weight claims at (rho_e, rx, rn)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        K1, t, T, nbE, E = self.K1, gp.t, gp.T, self.nbE, self.E
        F, Gx, D = ctx.F, ctx.G, ctx.D
        P_ = ctx.P
        bw = ctx.chal(K1)

        def claim_():
            c = F.zero
            for s in range(K1):
                c = F.add(c, F.mul(F.c(bw[:, s]), F.c(wvals[s])))
            return c
        claim = _prover_claim(ctx, claim_)
        nE = E + 1
        cfg = gp.M.cfg
        xin, xout = (cfg.d, self.de) if inner == "c" else (self.de, cfg.d)

        def wv(Wst):
            """(D, 2^nbE): W_e(rx, rn) per expert, zero padded."""
            ex = Gx.eq_table(rx)[:, :xin].contiguous()
            eo = Gx.eq_table(rn)[:, :xout].contiguous()
            f1 = Gx.rowdot(Wst.reshape(-1).contiguous(), eo, nE * xin, xout)                     # (D, nE xin)
            pr = Gx.mul(f1.reshape(D, nE * xin).contiguous(), ex.repeat(1, nE).contiguous())   # every expert at once
            out = torch.zeros((D, 1 << nbE), dtype=torch.int32, device="cuda")
            out[:, :nE] = (pr.reshape(D, nE, xin).to(torch.int64).sum(dim=2) % P).to(torch.int32)
            return out
        self._wvs = None

        def tabs2():
            Wc = None
            wvs = []
            for i, Wst in enumerate(Ws):
                f = wv(Wst)
                wvs.append(f)
                g = Gx.scale(f, np.asarray(gam[:, i], dtype=np.int64))
                Wc = g if Wc is None else Gx.add(Wc, g)
            self._wvs = wvs
            ids = self.getw()["ids"]
            OH = torch.zeros((K1, T, 1 << nbE), dtype=torch.int32, device="cuda")
            OH[torch.arange(K1, device="cuda").unsqueeze(1), torch.arange(T, device="cuda").unsqueeze(0), ids.T] = 1
            return [Tab(OH.reshape(-1), FULL), Tab(Wc, COL, nbE, shared=True), Tab(Gx.eq_table(rt), ROW, nbE, shared=True)]
        shapes = [(FULL, 0), (COL, nbE), (ROW, nbE)]
        rho, fin = ctx.sumcheck(label + b"-2", nbE + t, K1, shapes, np.array(claim),
                                tabs=tabs2 if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])], bw=bw)
        re_, rt2 = rho[:, :nbE], rho[:, nbE:]
        check_eq(ctx, label + b"-2", fin[2], rt, rt2)
        # weights: the prover sends W_i(re, rx, rn); their gam-combination is the COL final
        sent = None
        if P_:                                          # on the device: W_i(re, rx, rn) = <wv_i, eq(re)>
            e = Gx.eq_table(re_)
            sent = torch.stack([(Gx.mul(wv_, e).to(torch.int64).sum(dim=1) % P).to(torch.int32) for wv_ in self._wvs],
                               dim=1).contiguous()
        sent = ctx.send_vals(sent, (D, len(Ws)))
        if not P_:
            tot = F.zero
            for i in range(len(Ws)):
                tot = F.add(tot, F.mul(F.c(gam[:, i]), F.c(sent[:, i])))
            if tot != F.c(fin[1][:, 0]):
                raise ValueError("expert weight values")
        for i, name in enumerate(wnames):
            self.weight_claim(name, re_, rx, rn, inner, sent[:, i])
        # one-hots: routed slots -> bit planes; the shared slot is public
        for s in range(K1):
            v = fin[0][:, s]
            if s >= self.k:
                if not P_ and eq_point(F, re_, const_pt(D, bits_of(E, nbE))) != F.c(v):
                    raise ValueError("shared expert one-hot")
                continue
            r2, f2 = oh_slot(ctx, label, p + "eb", s, nbE, t, cat(re_, rt2), v,
                             (lambda s=s: bits_of(self.getw()["idx"][:, s], nbE)))
            for i in range(nbE):
                ctx.claim(p + "eb", cat(const_pt(D, bits_of(s, self.lk)), r2), {i: f2[i][:, 0]})

    def weight_claim(self, name, re_, rx, rn, inner, val):
        """Claim W(re, rx, rn) on a stacked expert tensor: blocks (e, xblock, nblock), in-block
        (n' low, x' high) (wl)."""
        gp, ctx = self.gp, self.gp.ctx
        D = ctx.D
        cb, cbe = gp.cb, self.cbe
        cin, cout = (cb, cbe) if inner == "c" else (cbe, cb)
        Kin = (gp.M.cfg.d if inner == "c" else self.de) >> cin
        Kout = (self.de if inner == "c" else gp.M.cfg.d) >> cout
        nE = self.E + 1
        wb = eq_outer_weights(ctx, [(re_, nE), (rx[:, cin:], Kin), (rn[:, cout:], Kout)])    # (e, a, b) row-major
        ctx.wclaim(name, cat(rn[:, :cout], rx[:, :cin]), wb, val)

    def down(self, pt, vals, tag=b""):
        """acc_d(t, n) = sum_s sum_f q2(t, s, f) Wd[e(t, s)](f, n) at the output domain point."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, cbe, Kde, K1, t, T, Kd = gp.cb, self.cbe, self.Kde, self.K1, gp.t, gp.T, gp.Kd
        F, Gx, D = ctx.F, ctx.G, ctx.D
        P_ = ctx.P
        W = self.getw if P_ else None
        lde = self.lde
        po, v = combine_blocks(ctx, pt[:, :cb], vals, nbits(Kd))
        rn, rt = po, pt[:, cb:]
        bw1 = np.zeros((D, K1), dtype=np.int64)
        bw1[0, :] = 1

        def tabs1():
            e_n = Gx.eq_table(rn)[:, :gp.M.cfg.d].contiguous()
            nE = self.E + 1
            f = Gx.rowdot(self.Ly.Wde.reshape(-1).contiguous(), e_n, nE * self.de, gp.M.cfg.d).reshape(D, nE, self.de)
            ids = W()["ids"]
            Wg = f[:, ids.T.reshape(-1)]                                         # (D, K1 T, de)
            A = f32(W()["q2"].permute(1, 0, 2).contiguous())                    # [slot][t][f]
            return [Tab(Gx.eq_table(rt), ROW, lde, shared=True), Tab(A, FULL), Tab(Wg.reshape(D, -1).contiguous(), FULL)]
        shapes = [(ROW, lde), (FULL, 0), (FULL, 0)]
        rho, fin = ctx.sumcheck(b"moe-d-1" + tag, lde + t, K1, shapes, np.array(v), tabs=tabs1 if ctx.proving else None,
                                terms=[(np.array(F.one), [0, 1, 2])], bw=bw1)
        rf, rt2 = rho[:, :lde], rho[:, lde:]
        check_eq(ctx, b"moe-d" + tag, fin[0], rt, rt2)
        Ke = K1 * Kde
        for s in range(K1):
            ctx.point_claim(p + "q2", cat(rf[:, :cbe], rt2, rf[:, cbe:], const_pt(D, bits_of(s, nbits(Ke) - nbits(Kde)))),
                            fin[1][:, s], data=rm(W()["q2"].reshape(T, -1), cbe) if P_ else None)
        gam = np.zeros((D, 1), dtype=np.int64)
        gam[0, 0] = 1
        self.phase2(b"moe-d" + tag, rt2, [fin[2][:, s] for s in range(K1)], rf, rn, [p + "Wde"], [self.Ly.Wde], gam,
                    inner="f")


class _JbSlot(str):
    """The name of a per-slot bit tensor (K1 slots): oh_check claims bit i at block i K1 + s."""

    def __new__(cls, name, s, K1, nb):
        o = str.__new__(cls, name)
        o.s, o.K1, o.nb = s, K1, nb
        return o


def eq_host_np(D, r, n):
    from .llm import eq_host
    if r.shape[1] == 0:                 # no variables: eq is 1 at b = 0 and 0 beyond (as _eq_dev)
        out = np.zeros((D, max(n, 1)), dtype=np.int64)
        out[0, 0] = 1
        return out[:, :n]
    return eq_host(D, r, n)


def eq_pair_weights(ctx, r1, n1, r2, n2, pairs):
    """{key: eq(r1, a) eq(r2, b)} for pairs {key: (a, b)} (a < n1, b < n2): claim weights.  The prover
    keeps them on the device (lazy: no read of r1, r2, which are sumcheck results still being computed),
    the verifier computes them on the host."""
    if ctx.P:
        from .lazy import Lz
        G, ks = ctx.G, list(pairs)
        if SYNC_BATCH:                       # pinned staging copies: no stream sync
            from .kern import h2d
            A = h2d(np.array([pairs[k][0] for k in ks], dtype=np.int64))
            B = h2d(np.array([pairs[k][1] for k in ks], dtype=np.int64))
        else:
            A = torch.tensor([pairs[k][0] for k in ks], device="cuda")
            B = torch.tensor([pairs[k][1] for k in ks], device="cuda")
        E = Lz(G.mul(G.eq_table(r1)[:, A].contiguous(), G.eq_table(r2)[:, B].contiguous()))
        return {k: E[:, i] for i, k in enumerate(ks)}
    F = ctx.F
    e1, e2 = eq_host_np(ctx.D, r1, n1), eq_host_np(ctx.D, r2, n2)
    return {k: np.array(F.mul(F.c(e1[:, a]), F.c(e2[:, b])), dtype=np.int64) for k, (a, b) in pairs.items()}


def _eq_dev(G, r, n):
    """eq(r, b) for b < n on the device (D, n); r may be lazy, with no columns."""
    if r.shape[1] == 0:
        t = torch.zeros((G.D, max(n, 1)), dtype=torch.int32, device="cuda")
        t[0, 0] = 1
        return t[:, :n]
    return G.eq_table(r)[:, :n]


def eq_outer_weights(ctx, factors):
    """{k: prod_j eq(r_j, b_j)} over every (b_1, .., b_m), b_j < n_j, k their row-major index (b_1
    slowest), for factors [(r_j, n_j)]: claim weights of a group opened in the same fork.  Prover: one
    device table, handed out as its rows (device (D,) tensors: thousands of them, so not lazy objects;
    the points are not read); verifier: on the host."""
    if ctx.P:
        G = ctx.G
        E = None
        for r, n in factors:
            t = _eq_dev(G, r, n).contiguous()
            E = t if E is None else G.mul(E.repeat_interleave(n, dim=1).contiguous(), t.repeat(1, E.shape[1]).contiguous())
        rows = E.T.contiguous()
        return dict(enumerate(rows.unbind(0)))
    F = ctx.F
    es = [eq_host_np(ctx.D, r, n) for r, n in factors]
    out = {}
    for k, idx in enumerate(itertools.product(*[range(n) for _, n in factors])):
        w = F.one
        for e, b in zip(es, idx):
            w = F.mul(w, F.c(e[:, b]))
        out[k] = np.array(w, dtype=np.int64)
    return out


def eq1_coefs(ctx, x):
    """(2x - 1, 1 - x) for a point coordinate x (eq1(b, x) = (2x - 1) b + 1 - x): Prog coefficients; on the
    device for the prover (x not read), on the host for the verifier."""
    if ctx.P:
        from .lazy import to_dev
        xd = to_dev(x).reshape(-1).to(torch.int64)
        c1, c2 = (2 * xd) % P, (P - xd) % P
        c1[0], c2[0] = (c1[0] + P - 1) % P, (c2[0] + 1) % P
        return [c1.to(torch.int32), c2.to(torch.int32)]
    F = ctx.F
    return [np.array(F.sub(F.add(F.c(x), F.c(x)), F.one), dtype=np.int64), np.array(F.sub(F.one, F.c(x)), dtype=np.int64)]


def claim_scaled(ctx, v, s):
    """A claimed value v (a column of a sumcheck's finals) times the base scalar s: on the device for the
    prover (lazy, not read: the prover's opening does not use claimed values), on the host for the verifier."""
    if ctx.P:
        from .lazy import Lz, to_dev
        return Lz(((to_dev(v).reshape(-1).to(torch.int64) * (s % P)) % P).to(torch.int32))
    F = ctx.F                                  # traced field arithmetic (the recursive verifier)
    return np.array(F.smul(F.c(np.asarray(v, dtype=np.int64)), int(s) % P), dtype=np.int64)


def _prover_claim(ctx, fn):
    """A sumcheck's claim: fn() for the verifier; the prover's sumcheck does not use it (unless
    ZK_TRACK checks the rounds), so it is not computed there (its inputs are lazy device values)."""
    from . import sumcheck as sc_
    if ctx.P and not sc_.TRACK:
        return np.zeros(ctx.D, dtype=np.int64)
    return np.array(fn(), dtype=np.int64)          # np.array: the recursive verifier's tracer keeps its node


def pub_c(D, v):
    out = np.zeros(D, dtype=np.int64)
    out[0] = v % P
    return out


# =================================================================== MLA (latent MQA) with the k-pool indexer
def hperm(nh, kvr, cbk):
    """Column order of the (T x nh kvr) latent tensors: index c_low + 2^cbk (h + nh c_high) <- h kvr + c."""
    c = torch.arange(kvr)
    h = torch.arange(nh)
    lo, hi = c & ((1 << cbk) - 1), c >> cbk
    new = lo.unsqueeze(0) + (1 << cbk) * (h.unsqueeze(1) + nh * hi.unsqueeze(0))     # (nh, kvr)
    perm = torch.empty(nh * kvr, dtype=torch.int64)
    perm[new.reshape(-1)] = torch.arange(nh * kvr)
    return perm                                        # X_new = X_old[:, perm]


def nu_pack(y, c, s, mb, B, eps):
    """NormUnit with all witnesses: Sigma, Norm, mu, then SatShift(y mu, mb + Eh - s) (exactly G.normunit)."""
    sig = (y * y).sum(dim=-1) + eps
    Eh = G.fdiv(G.bitlen(sig) - 15, 2)
    E = 2 * Eh
    Ep, En = E.clamp(min=0), (-E).clamp(min=0)
    delta = (sig >> Ep) << En
    rho = sig - ((sig >> Ep) << Ep)
    mu = G.unit_table(c, y.device, mb)[delta]
    k = (mb + Eh - s).unsqueeze(-1).expand_as(y)
    sat = gd.satshift_pack(y * mu.unsqueeze(-1), k, torch.zeros_like(y), B)
    assert torch.equal(sat["q"], G.normunit(y, c, s, B, eps, mb))
    return dict(q=sat["q"], o=sat["o"], wh=sat["wh"], sig=sig, eps=eps, Eh=Eh, Ep=Ep, pEp=mdl_p2t(Ep),
                pEn=mdl_p2t(En), pEh=mdl_p2t(Eh), delta=delta, rho=rho, mu=mu, ng=(Eh < 0).to(torch.int64),
                k=k[..., 0], pk=mdl_p2t(k[..., 0]))


def mla_wit(M, Ly, qp, Eh, cbk=None, S=None):
    """Values of the MLA layer (exactly glm_model.mla) in slot form: per query the selected pools
    (ascending, padded with pool 0 up to topk / kpool slots) and the tail slot (pool floor(t / 4)).  S: the
    sequence length (T = B S, rows b-major): a token sees only its own sequence's pools."""
    cfg = M.cfg
    T, dev = qp.shape[0], qp.device
    nh, kvr, qr, ih, ihd, kp4 = cfg.nh, cfg.kv_lora, cfg.q_lora, cfg.ih, cfg.ihd, cfg.kpool
    l = Ly.l
    cal = M.cal
    w = {}
    acc = G.imm(qp, Ly.Win)
    offs = np.cumsum([0, qr, kvr, ihd, ih, ihd])
    grp = {nm: slice(int(offs[i]), int(offs[i + 1])) for i, nm in enumerate(("q", "kv", "ik", "iw", "ig"))}
    for nm in ("q", "kv", "ik"):
        s_ = grp[nm]
        mu = int(Ly.eWin[s_].max())
        w["al_" + nm] = dict(sh=(mu - Ly.eWin[s_]).to(torch.int64), mu=mu, x=G.gsr(acc[:, s_], (mu - Ly.eWin[s_]).unsqueeze(0)))
    w["acc"] = acc
    w["grp"] = grp
    # q_resid
    rq = gd.rq_pack(w["al_q"]["x"], 9 if qr % 512 == 0 else 7)
    nq_ = gd.ns_pack(rq["q"], G.eps_int(qr, cfg.eps, rq["e"] + w["al_q"]["mu"] - Eh))
    w["rq"], w["nq"] = rq, nq_
    qr8, Ehq = nq_["qp"], nq_["Eh"]
    # latent
    rc = gd.rq_pack(w["al_kv"]["x"], min(9, log2(kvr)))
    nuc = nu_pack(rc["q"], 126.5, G.LAT_S, G.NU_MB, 127, G.eps_int(kvr, cfg.eps, rc["e"] + w["al_kv"]["mu"] - Eh))
    w["rc"], w["nuc"] = rc, nuc
    ch = nuc["q"]
    # q~
    accq = G.imm(qr8, Ly.Wqk)
    eqo = torch.full((nh * kvr,), M.E_attn, dtype=torch.int64, device=dev)
    sq = gd.satshift_pack(accq, (eqo - Ly.eWqk).unsqueeze(0) + Ehq.unsqueeze(1), torch.zeros_like(accq), 127)
    w["accq"], w["qt"] = accq, sq
    qt = sq["q"].view(T, nh, kvr)
    # indexer q
    acci = G.imm(qr8, Ly.Wiq)
    eiq = cal.e[(l, "eiq")]
    si = gd.satshift_pack(acci, (eiq - Ly.eWiq).unsqueeze(0) + Ehq.unsqueeze(1), torch.zeros_like(acci), 127)
    w["acci"], w["iq"] = acci, si
    iq = si["q"].view(T, ih, ihd)
    # indexer key: Requant8, centering, Requant8, NormUnit, affine SatShift
    r8 = gd.rq_pack(w["al_ik"]["x"], log2(ihd))
    cen = ihd * r8["q"] - r8["q"].sum(dim=1, keepdim=True)
    r2k = gd.rq_pack(cen, log2(ihd))
    nuk = nu_pack(r2k["q"], 126.5, G.IK_S, G.NU_MB, 127, G.eps_int(ihd, 1e-6, r2k["e"] + r8["e"] + w["al_ik"]["mu"] - Eh - 7))
    nk = nuk["q"]
    sk = gd.satshift_pack(nk * Ly.ikw.unsqueeze(0), torch.full_like(nk, 12), Ly.ikb.unsqueeze(0).expand_as(nk), 127)
    w.update(r8=r8, cen=cen, r2k=r2k, nuk=nuk, ik=sk)
    ik = sk["q"]
    # head weights, gate logits
    s_ = grp["iw"]
    eiw = cal.e[(l, "eiw")]
    siw = gd.satshift_pack(acc[:, s_], (eiw - Ly.eWin[s_]).unsqueeze(0) + Eh.unsqueeze(1), torch.zeros_like(acc[:, s_]), 127)
    s_ = grp["ig"]
    ape = torch.round(Ly.ape * (1 << G.HC_E)).to(torch.int64)
    pos = torch.arange(T, device=dev) % kp4
    sg = gd.satshift_pack(acc[:, s_], (-G.HC_E - Ly.eWin[s_]).unsqueeze(0) + Eh.unsqueeze(1), ape[pos], G.HC_B)
    w.update(iw=siw, gl=sg, ape=ape)
    iw, gl = siw["q"], sg["q"]
    # pooling
    npool = T // kp4
    glp = gl.view(npool, kp4, ihd)
    Mx = glp.max(dim=1).values                                            # (P, ihd)
    Ep = G.tab_cexp(dev)[Mx.unsqueeze(1) - glp]                          # (P, 4, ihd)
    num = (Ep * ik.view(npool, kp4, ihd)).sum(dim=1)
    den = Ep.sum(dim=1)
    Kp = gd.div_pack(num, den, 1)
    w.update(pMx=Mx, pE=Ep, Kp=Kp)
    texp = G.tab_exp(dev, M.E_attn, M.attn_scale)
    # indexer scores
    # indexer scores (T, ih, npool): 17 GiB each at T = 16384, by blocks of query rows
    # (a widened buffer leaves its narrow one in the pool: start wide where layers exceed int16)
    dot, cs, ro = (big_buffer((T, iq.shape[1], npool), dev, st) for st in (torch.int32, torch.int16, torch.int8))
    I = torch.empty((T, npool), dtype=torch.int64, device=dev)
    tb = max(1, (1 << 26) // max(1, iq.shape[1] * npool))
    # host bounds for G.ieinsum (no device max per block): iq, iw, qt and ch are SatShift outputs (clamped to
    # [-127, 127]), Lg gathers rows of ch, p_ entries of texp; Kp and texp are read once
    mKp, mtexp = G.amax_host(Kp, texp)
    for t0 in range(0, T, tb):
        rs = slice(t0, min(T, t0 + tb))
        d_ = G.ieinsum("thc,pc->thp", iq[rs], Kp, bounds=(127, mKp))
        c_ = G.gsr(d_, 10)
        r_ = (c_ >= 0).to(torch.int64)
        I[rs] = G.ieinsum("th,thp->tp", iw[rs], c_ * r_, bounds=(127, None))
        put_block(dot, rs, d_)
        put_block(cs, rs, c_)
        put_block(ro, rs, r_)
        del d_, c_, r_
    w.update(dot=dot, cs=cs, ro=ro, I=I)
    tq = torch.arange(T, device=dev)
    S = T if S is None else S
    assert T % S == 0 and S % kp4 == 0
    base = (tq // S) * (S // kp4)                                      # the sequence's first pool
    nvis = (tq % S + 1) // kp4
    pj_ = torch.arange(npool, device=dev).unsqueeze(0)
    valid = (pj_ >= base.unsqueeze(1)) & (pj_ < (base + nvis).unsqueeze(1))
    kp = cfg.topk // kp4
    kt = nvis.clamp(max=kp)
    key = torch.where(valid, I * (npool + 1) + (npool - torch.arange(npool, device=dev)).unsqueeze(0),
                      torch.full_like(I, -(1 << 62)))
    order = torch.sort(key, dim=1, descending=True).indices                 # by (I desc, index asc)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(npool, device=dev).unsqueeze(0).expand(T, -1))
    sel = (rank < kt.unsqueeze(1)) & valid
    jt = order.gather(1, (kt - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
    jt = torch.where(kt > 0, jt, base)
    th = I.gather(1, jt.unsqueeze(1)).squeeze(1)
    dfl = (I == th.unsqueeze(1)).to(torch.int64) * valid
    w.update(nvis=nvis, kt=kt, valid=valid.to(torch.int64), sel=sel.to(torch.int64), jt=jt, th=th, dfl=dfl)
    # slots: ascending selected pools, padded with 0; the tail slot
    slots = torch.zeros((T, kp), dtype=torch.int64, device=dev)
    sidx = torch.sort(torch.where(sel, torch.arange(npool, device=dev).unsqueeze(0), torch.full_like(I, npool)), dim=1).values
    slots[:, :min(kp, npool)] = sidx[:, :min(kp, npool)].clamp(max=npool - 1) * (torch.arange(min(kp, npool), device=dev) < kt.unsqueeze(1))
    tail = tq // kp4
    Ks = kp + 1
    sl = torch.cat([slots, tail.unsqueeze(1)], dim=1)                    # (T, Ks)
    u = torch.arange(kp4, device=dev)
    nu_ = torch.zeros((T, Ks, kp4), dtype=torch.int64, device=dev)
    nu_[:, :kp] = (torch.arange(kp, device=dev).unsqueeze(0) < kt.unsqueeze(1)).unsqueeze(-1).to(torch.int64)
    tailn = (tq + 1) % kp4                                              # (S a multiple of 4: the same per sequence)
    nu_[:, kp] = ((u.unsqueeze(0) <= (tq % kp4).unsqueeze(1)) & (tailn > 0).unsqueeze(1)).to(torch.int64)
    w.update(slots=slots, sl=sl, nu=nu_, Ks=Ks)
    # attention entries (t, h, slot, u)
    tok = (kp4 * sl).unsqueeze(-1) + u                                  # (T, Ks, 4) token positions
    accs, Pm = big_buffer((T, nh, Ks, kp4), dev, torch.int32), big_buffer((T, nh, Ks, kp4), dev, torch.int16)
    Mh = torch.empty((T, nh), dtype=torch.int64, device=dev)
    Dd = torch.empty((T, nh), dtype=torch.int64, device=dev)
    jm = torch.empty_like(Mh)
    N = torch.empty((T, nh, kvr), dtype=torch.int64, device=dev)
    # per token block: the gathered latent (tb, Ks, 4, kvr) is ~1 GiB in float64 at tb = 128
    tb = max(1, (1 << 27) // (Ks * kp4 * kvr))
    for t0 in range(0, T, tb):
        rs = slice(t0, min(T, t0 + tb))
        Lg = ch[tok[rs].clamp(max=T - 1)]                               # (tb, Ks, 4, kvr)
        a_ = G.ieinsum("thc,tiuc->thiu", qt[rs], Lg, bounds=(127, 127))
        msk = nu_[rs].unsqueeze(1).bool()                               # (tb, 1, Ks, 4)
        mx = torch.where(msk, a_, torch.full_like(a_, -(1 << 40))).reshape(a_.shape[0], nh, -1).max(dim=-1)
        xin = torch.where(msk, mx.values.unsqueeze(-1).unsqueeze(-1) - a_, torch.full_like(a_, (1 << 24) - 1))
        G._check(((xin >= 0) & (xin < 1 << 24)).all(), "")
        p_ = texp[xin]
        put_block(accs, rs, a_)
        put_block(Pm, rs, p_)
        Mh[rs], jm[rs] = mx.values, mx.indices                       # jm: index i * 4 + u
        Dd[rs] = p_.sum(dim=(2, 3))
        N[rs] = G.ieinsum("thiu,tiuc->thc", p_, Lg, bounds=(mtexp, 127))
        del Lg, a_, xin, p_
    w.update(accs=accs, Mh=Mh, jm=jm, P=Pm, D=Dd, N=N)
    cbk = cbk if cbk is not None else min(9, log2(kvr))
    perm = hperm(nh, kvr, cbk).to(dev)
    rn = gd.rq_pack(N, cbk, B=G.Y_B)                                    # rows (t, h)
    nqv, en = rn["q"], rn["e"]
    E_D = G.bitlen(Dd) - 16
    delta = (Dd >> E_D.clamp(min=0)) << (-E_D).clamp(min=0)
    rhoD = Dd - ((Dd >> E_D.clamp(min=0)) << E_D.clamp(min=0))
    recip = G.fdiv(torch.full_like(delta, 1 << 32), delta)
    ex = en - E_D
    Gt = ex.max(dim=1).values
    fh = torch.zeros_like(ex)
    fh[torch.arange(T, device=dev), ex.argmax(dim=1)] = 1
    so = 2 + Gt.unsqueeze(1) - ex
    om = G.gsr(recip, so)
    r = nqv * om.unsqueeze(-1)
    rr = gd.rq_pack(r.reshape(T, nh * kvr)[:, perm], cbk + log2(nh), B=G.Y9_B)   # token row, permuted order
    acco = G.imm(rr["q"], Ly.Wo[perm], ma=rr["B"])
    kd = -(M.f_h + Ly.eWo + rr["e"] + Gt - 30)
    y = G.gsr(acco, kd.unsqueeze(1))
    if self_check(T):
        ref = torch.cat([G.mla(M, Ly, qp[s0:s0 + S], Eh[s0:s0 + S]) for s0 in range(0, T, S)])   # per sequence
        assert torch.equal(y, ref), "mla_wit differs from glm_model.mla"
    yh, yl = gd.limbs(y)
    w.update(cbk=cbk, perm=perm, rn=rn, E_D=E_D, delta=delta, rhoD=rhoD, recip=recip, ex=ex, Gt=Gt, fh=fh, so=so,
             om=om, rr=rr, acco=acco, kd=kd, y=y, yh=yh, yl=yl, ch=ch, qt3=qt, iq3=iq)
    return w


_MLA_G = {}
# the state's 15-bit requantization (|H| <= AMAX: e <= 10) proved with e <= 14: (2 H_B + 1) 2^e stays
# below p - 2^30, so its minimality relation cannot wrap (with e <= 17 a forged e >= 15 could)
RH_EMAX = 14


class MLA:
    """MLA layer: latent MQA over the k-pool indexer's selection (mla_wit for the values)."""

    def __init__(self, gp, p, Ly, hc, getw):
        self.gp, self.p, self.Ly, self.hc, self.getw = gp, p + "m.", Ly, hc, getw
        self.gname = self.p + "mla"
        cfg = gp.M.cfg
        self.cfg = cfg
        self.nh, self.kvr, self.qr, self.ih, self.ihd = cfg.nh, cfg.kv_lora, cfg.q_lora, cfg.ih, cfg.ihd
        self.kp4 = cfg.kpool
        assert self.kp4 == 4
        self.kp = cfg.topk // self.kp4
        self.Ks = self.kp + 1
        self.npool = gp.T // self.kp4
        self.lP = log2(self.npool)
        self.lkp = log2(self.kp)
        # B sequences of S rows (b-major), pools global (pool j = rows 4j..4j+3, inside one sequence): a token
        # sees only its own sequence's pools
        self.S = getattr(gp, "S", gp.T)
        self.lS, self.lB = log2(self.S), gp.t - log2(self.S)
        if self.S < self.kp4 or self.S % self.kp4:             # pools of 4 rows inside one sequence
            raise ValueError("MLA: the sequence length must be a multiple of the pool size")
        self.lnh, self.lih, self.lihd = log2(self.nh), log2(self.ih), log2(self.ihd)
        self.cbq = min(9, (self.qr & -self.qr).bit_length() - 1)
        self.Kq = self.qr >> self.cbq
        self.cbk = min(9, log2(self.kvr))
        self.Kk = self.kvr >> self.cbk
        self.cbt = self.cbk + self.lnh                  # q~, N, q2: (c_low, h) in-block, c_high blocks
        self.cbi = self.lih + self.lihd                 # iq: (c, h) in-block, one block
        self.nbm = 2 + nbits(self.Ks)                   # row-max index bits (u, slot)
        self.dyn = tb.DYN0 + 2 * Ly.l + 1

    # ------------------------------------------------------------ declarations
    def declare(self):
        gp, p, t = self.gp, self.p, self.gp.t
        rows = lambda pre, fields, c=t: [(pre + f, 1, c) for f in fields]
        lq, lk, li = self.cbq, self.cbk, self.lihd
        hT = self.lnh + t
        items = [(p + f, self.Kq, lq + t) for f in ("xq", "qq", "qr8")] + rows(p + "rq.", RQ_F) \
            + [(p + "rq.jb", lq + nbits(self.Kq), t)] + rows(p + "nq.", gd.NS_F) \
            + [(p + f, self.Kk, lk + t) for f in ("xkv", "qc", "ch", "cho", "chwh")] + rows(p + "rc.", RQ_F) \
            + [(p + "rc.jb", lk + nbits(self.Kk), t)] + rows(p + "nuc.", gd.NU_F) \
            + [(p + f, 1, li + t) for f in ("xik", "q8", "cen", "qk8", "nk", "nko", "nkwh", "ik", "iko", "ikwh",
                                            "glo", "glwh", "gl")] \
            + rows(p + "r8.", RQ_F) + [(p + "r8.jb", li, t)] + rows(p + "r2k.", RQ_F) + [(p + "r2k.jb", li, t)] \
            + rows(p + "nuk.", gd.NU_F) + [(p + f, 1, self.lih + t) for f in ("iw", "iwo", "iwwh")] \
            + [(p + f, self.Kk, self.cbt + t) for f in ("qt", "qto", "qtwh", "nq", "q2")] \
            + [(p + f, 1, self.cbi + t) for f in ("iq", "iqo", "iqwh")] \
            + [(p + "pE", 1, 2 + li + self.lP), (p + "pM", 1, li + self.lP), (p + "Kp", 1, li + self.lP)] \
            + [(p + f, 1, self.lih + self.lP + t) for f in ("cs", "ro")] \
            + [(p + f, 1, self.lP + t) for f in ("sel", "dfl")] + rows(p, ("th",)) + [(p + "jt", self.lP, t)] \
            + [(p + "sb", self.lP, self.lkp + t)] \
            + [(p + "P", self.Ks, 2 + hT), (p + "aM", 1, hT), (p + "jm", self.nbm, hT)] \
            + rows(p + "nE.", SRX_F, hT) + rows(p, ("delta", "rhoD", "recip", "fh", "om"), hT) \
            + rows(p + "so.", SR_F, hT) + rows(p, ("Gt",)) \
            + rows(p + "rn.", RQ_F, hT) + [(p + "rn.jb", lk + nbits(self.Kk), hT)] \
            + rows(p + "rr.", RQ_F) + [(p + "rr.jb", self.cbt + nbits(self.Kk), t)] \
            + rows(p + "sd.", SRX_F) + [(p + "yh", gp.Kd, gp.cb + t), (p + "yl", gp.Kd, gp.cb + t)]
        gp.ctx.group(self.gname, items)

    def _pool(self, X):
        """(T, c) in (c, t) order -> pool layout (u, c, p): flat [p][c][u]."""
        T = X.shape[0]
        return X.reshape(T // 4, 4, -1).permute(0, 2, 1).reshape(-1)

    @host_tensors
    def tensors(self):
        p, w, T = self.p, self.getw(), self.gp.T
        perm = w["perm"]
        out = {}
        rmc = lambda X, c: rm(X, c)
        out[p + "xq"], out[p + "qq"], out[p + "qr8"] = rmc(w["al_q"]["x"], self.cbq), rmc(w["rq"]["q"], self.cbq), \
            rmc(w["nq"]["qp"], self.cbq)
        for pre, r in (("rq.", w["rq"]), ("rc.", w["rc"]), ("r8.", w["r8"]), ("r2k.", w["r2k"]), ("rr.", w["rr"])):
            for f in RQ_F:
                out[p + pre + f] = f32(r[f])
            out[p + pre + "jb"] = tcat([f32(b) for b in r["jb"]])
        for f in gd.NS_F:
            out[p + "nq." + f] = f32(w["nq"][f])
        out[p + "xkv"], out[p + "qc"] = rmc(w["al_kv"]["x"], self.cbk), rmc(w["rc"]["q"], self.cbk)
        out[p + "ch"], out[p + "cho"], out[p + "chwh"] = (rmc(w["nuc"][f], self.cbk) for f in ("q", "o", "wh"))
        for pre, nu in (("nuc.", w["nuc"]), ("nuk.", w["nuk"])):
            for f in gd.NU_F:
                out[p + pre + f] = f32(nu[f])
        li = self.lihd
        for nm, X in (("xik", w["al_ik"]["x"]), ("q8", w["r8"]["q"]), ("cen", w["cen"]), ("qk8", w["r2k"]["q"]),
                      ("nk", w["nuk"]["q"]), ("nko", w["nuk"]["o"]), ("nkwh", w["nuk"]["wh"]), ("ik", w["ik"]["q"]),
                      ("iko", w["ik"]["o"]), ("ikwh", w["ik"]["wh"]), ("glo", w["gl"]["o"]), ("glwh", w["gl"]["wh"])):
            out[p + nm] = rmc(X, li)
        out[p + "gl"] = f32(self._pool(w["gl"]["q"]))
        out[p + "iw"], out[p + "iwo"], out[p + "iwwh"] = (rmc(w["iw"][f], self.lih) for f in ("q", "o", "wh"))
        for nm, d_ in (("qt", w["qt"]), ):
            out[p + "qt"], out[p + "qto"], out[p + "qtwh"] = (rmc(d_[f][:, perm], self.cbt) for f in ("q", "o", "wh"))
        out[p + "iq"], out[p + "iqo"], out[p + "iqwh"] = (rmc(w["iq"][f], self.cbi) for f in ("q", "o", "wh"))
        out[p + "pE"] = f32(w["pE"].permute(0, 2, 1).reshape(-1))            # (P, 4, c) -> [p][c][u]
        out[p + "pM"], out[p + "Kp"] = f32(w["pMx"].reshape(-1)), f32(w["Kp"].reshape(-1))   # [p][c]
        out[p + "cs"] = f32(w["cs"].permute(0, 2, 1).reshape(-1))            # [t][p][h]: in-block (h, p, t)
        out[p + "ro"] = f32(w["ro"].permute(0, 2, 1).reshape(-1))
        out[p + "sel"], out[p + "dfl"] = f32(w["sel"].reshape(-1)), f32(w["dfl"].reshape(-1))   # [t][p]
        out[p + "th"] = f32(w["th"])
        out[p + "jt"] = tcat([f32(b) for b in bits_of(w["jt"], self.lP)])
        out[p + "sb"] = tcat([f32(b.reshape(-1)) for b in bits_of(w["slots"], self.lP)])  # [t][i]
        out[p + "P"] = f32(w["P"].permute(2, 0, 1, 3).reshape(-1))          # (T, h, slot, u) -> [slot][t][h][u]
        out[p + "aM"] = f32(w["Mh"].reshape(-1))                              # [t][h]
        out[p + "jm"] = tcat([f32(b.reshape(-1)) for b in bits_of(w["jm"], self.nbm)])
        hk = lambda X: f32(X.reshape(-1))                                     # (T, h) -> [t][h]
        nE = sr_pack(w["E_D"])
        so = sr_pack(w["so"])
        for f in SRX_F:
            out[p + "nE." + f] = f32(nE[f])
        for f in SR_F:
            out[p + "so." + f] = f32(so[f])
        for f in ("delta", "rhoD", "recip", "fh", "om"):
            out[p + f] = hk(w[f])
        out[p + "Gt"] = f32(w["Gt"])
        for f in RQ_F:
            out[p + "rn." + f] = hk(w["rn"][f])
        out[p + "rn.jb"] = torch.cat([hk(b) for b in w["rn"]["jb"]])
        out[p + "nq"] = rmc(w["rn"]["q"].reshape(T, -1)[:, perm], self.cbt)
        out[p + "q2"] = rmc(w["rr"]["q"], self.cbt)
        sd = sr_pack(w["kd"])
        for f in SRX_F:
            out[p + "sd." + f] = f32(sd[f])
        out[p + "yh"], out[p + "yl"] = rm(w["yh"], self.gp.cb), rm(w["yl"], self.gp.cb)
        return out

    def weight_items(self):
        p, gp, cb = self.p, self.gp, self.gp.cb
        Kd = gp.Kd
        it = [(p + "Wq", Kd * self.Kq, cb + self.cbq, (Kd, self.Kq)), (p + "Wkv", Kd * self.Kk, cb + self.cbk, (Kd, self.Kk)),
              (p + "Wik", Kd, cb + self.lihd, (Kd, 1)), (p + "Wiw", Kd, cb + self.lih, (Kd, 1)),
              (p + "Wig", Kd, cb + self.lihd, (Kd, 1)),
              (p + "Wqk", self.Kq * self.Kk, self.cbq + self.cbt, (self.Kq, self.Kk)),
              (p + "Wiq", self.Kq, self.cbq + self.cbi, (self.Kq, 1)),
              (p + "Wo", self.Kk * Kd, self.cbt + cb, (self.Kk, Kd))]
        return it

    def wmats(self):
        Ly, w = self.Ly, None
        g = self._grp()
        perm = hperm(self.nh, self.kvr, self.cbk).to(Ly.Win.device)
        m = {"Wq": Ly.Win[:, g["q"]], "Wkv": Ly.Win[:, g["kv"]], "Wik": Ly.Win[:, g["ik"]],
             "Wiw": Ly.Win[:, g["iw"]], "Wig": Ly.Win[:, g["ig"]], "Wqk": Ly.Wqk[:, perm], "Wiq": Ly.Wiq,
             "Wo": Ly.Wo[perm]}
        return {k: v.contiguous() for k, v in m.items()}

    def _grp(self):
        offs = np.cumsum([0, self.qr, self.kvr, self.ihd, self.ih, self.ihd])
        return {nm: slice(int(offs[i]), int(offs[i + 1])) for i, nm in enumerate(("q", "kv", "ik", "iw", "ig"))}

    def _wcb(self):
        cb = self.gp.cb
        return {"Wq": (cb, self.cbq), "Wkv": (cb, self.cbk), "Wik": (cb, self.lihd), "Wiw": (cb, self.lih),
                "Wig": (cb, self.lihd), "Wqk": (self.cbq, self.cbt), "Wiq": (self.cbq, self.cbi), "Wo": (self.cbt, cb)}

    def weight_tensors(self):
        mats, cbs = self.wmats(), self._wcb()
        return {self.p + k: wl(v, *cbs[k]) for k, v in mats.items()}

    def y_names(self):
        return self.p + "yh", self.p + "yl"

    def gety(self):
        w = self.getw()
        return w["yh"], w["yl"]

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.gname, self.tensors() if ctx.P else None)

    # ------------------------------------------------------------ small helpers
    def _pubcol(self, db, name, vec, c, kind=COL, shared=None):
        ctx = self.gp.ctx
        v = vec.to(torch.int64)
        if kind == COL:
            K = v.numel() >> c
            sh = K == 1 if shared is None else shared

            def fn(pt):
                Xr = v.reshape(K, -1)
                return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
            return db.col(name, lambda: f32(v), R_pub(ctx, fn), kind=COL, c=c, shared=sh)

        def fnr(pt):
            return mle_host(ctx, v, pt).reshape(-1, 1)
        return db.col(name, lambda: f32(v), R_pub(ctx, fnr), kind=ROW, c=c, shared=True)

    def _publazy(self, db, name, Xfn, K=1):
        """A public FULL column whose data is built only when needed (Xfn: () -> flat tensor)."""
        ctx = self.gp.ctx

        def fn(pt):
            Xr = Xfn().to(torch.int64).reshape(K, -1)
            return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
        return db.col(name, lambda: f32(Xfn()), R_pub(ctx, fn))

    def _pubclosed(self, db, name, Xfn, closed, K=1):
        """A public FULL column (Xfn: () -> flat tensor, K blocks) whose MLE the verifier takes from a closed form
        (closed(pt) -> (D, K), zk/glmpub.py: traced by the recursive verifier); ZK_MLECHECK=1 compares it
        with the full evaluation."""
        ctx = self.gp.ctx

        def fn(pt):
            def full():
                Xr = Xfn().to(torch.int64).reshape(K, -1)
                return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
            return mle_pub(ctx, lambda: closed(pt), full)
        return db.col(name, lambda: f32(Xfn()), R_pub(ctx, fn))

    def _pubfull(self, db, name, X, K=1):
        """A public FULL column (X: flat, K blocks)."""
        ctx = self.gp.ctx
        v = X.to(torch.int64).reshape(-1)

        def fn(pt):
            Xr = v.reshape(K, -1)
            return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
        return db.col(name, lambda: f32(v), R_pub(ctx, fn))

    def _rowc(self, db, name, fn, c):
        return db.col(name, fn, R_blk(self.gp.ctx, name), kind=ROW, c=c, shared=True)

    # ------------------------------------------------------------ prove pass
    def steps(self):
        ctx = self.gp.ctx
        self.out_steps()
        self.norm_steps()
        self.att_steps()
        self.slot_steps()
        self.topk_steps()
        self.idx_steps()
        self.pool_steps()
        self.qtil_steps()
        self.in_steps()
        self.jm_steps()
        if not ctx.active:
            return
        self.reductions()

    # ---- output: y = ShiftRound(acco, kd) as limbs
    def out_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, t, Kd = gp.cb, gp.t, gp.Kd
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "out", cb + t, Kd)
        acc = db.col("acco", lambda: rm(W()["acco"], cb), R_virt(ctx, (p, "acco")))
        yh = db.col(p + "yh", lambda: rm(W()["yh"], cb), R_blk(ctx, p + "yh"))
        yl = db.col(p + "yl", lambda: rm(W()["yl"], cb), R_blk(ctx, p + "yl"))
        sr = {f: db.col(p + "sd." + f, (lambda f=f: f32(sr_pack(W()["kd"])[f])), R_blk(ctx, p + "sd." + f),
                        kind=ROW, c=cb, shared=True) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        gd.sr_elem(db, acc, (1 << 12) * yh + yl, sr)
        gd.limb_elem(db, yh, yl)
        db.run()
        db = DB(ctx, p + "out.rows", t)
        rr = gd.rq_rows(ctx, db, p + "rr.", lambda: W()["rr"], self.Kk, self.cbt, (p, "aselr"), B=G.Y9_B)
        Gt = db.col(p + "Gt", lambda: f32(W()["Gt"]), R_blk(ctx, p + "Gt"))
        Kc = -(gp.M.f_h + self.Ly.eWo - 30)
        gd.sr_tuple_rows(ctx, db, p + "sd.", lambda: W()["kd"], Kc - rr["e"] - Gt)
        db.run()

    # ---- N requant per (t, h), router-free token row requant (q2), norm of D, omega
    def norm_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T, nh, cbk, cbt = gp.t, gp.T, self.nh, self.cbk, self.cbt
        W = self.getw if ctx.P else None
        hT = self.lnh + t
        perm = lambda: W()["perm"]
        db = DB(ctx, p + "nrq", cbt + t, self.Kk)
        N = db.col("N", lambda: rm(W()["N"].reshape(T, -1)[:, perm()], cbt), R_virt(ctx, (p, "N")))
        nq = db.col(p + "nq", lambda: rm(W()["rn"]["q"].reshape(T, -1)[:, perm()], cbt), R_blk(ctx, p + "nq"))
        q2 = db.col(p + "q2", lambda: rm(W()["rr"]["q"], cbt), R_blk(ctx, p + "q2"))
        hrow = lambda name, fn: db.col(name, fn, R_blk(ctx, name), kind=ROW, c=cbk)
        en = hrow(p + "rn.e", lambda: f32(W()["rn"]["e"].reshape(-1)))
        sn = hrow(p + "rn.s", lambda: f32(W()["rn"]["s"].reshape(-1)))
        om = hrow(p + "om", lambda: f32(W()["om"].reshape(-1)))
        e2 = db.col(p + "rr.e", lambda: f32(W()["rr"]["e"]), R_blk(ctx, p + "rr.e"), kind=ROW, c=cbt, shared=True)
        s2 = db.col(p + "rr.s", lambda: f32(W()["rr"]["s"]), R_blk(ctx, p + "rr.s"), kind=ROW, c=cbt, shared=True)
        gd.rq_elem(db, N, nq, en, sn, G.Y_B)
        gd.rq_elem(db, nq * om, q2, e2, s2, G.Y9_B)
        db.run()
        # per (t, h): Requant8 rows of N; D = 2^E delta + rho; recip; ex = en - E; omega; head max flag
        db = DB(ctx, p + "nd", hT, 1)
        rn = gd.rq_rows(ctx, db, p + "rn.", lambda: {k: (v.reshape(-1) if torch.is_tensor(v) and v.dim() == 2 else
                                                         ([b.reshape(-1) for b in v] if k == "jb" else v))
                                                     for k, v in W()["rn"].items()}, self.Kk, cbk, (p, "aseln"),
                           B=G.Y_B)
        Dc = db.col("D", lambda: f32(W()["D"].reshape(-1)), R_virt(ctx, (p, "D")))
        srE = {f: db.col(p + "nE." + f, (lambda f=f: f32(sr_pack(W()["E_D"].reshape(-1))[f])), R_blk(ctx, p + "nE." + f))
               for f in SRX_F}
        so = {f: db.col(p + "so." + f, (lambda f=f: f32(sr_pack(W()["so"].reshape(-1))[f])), R_blk(ctx, p + "so." + f))
              for f in SR_F}
        c = {f: db.col(p + f, (lambda f=f: f32(W()[f].reshape(-1))), R_blk(ctx, p + f))
             for f in ("delta", "rhoD", "recip", "fh", "om")}
        Gt = db.col(p + "Gt", lambda: f32(W()["Gt"]), R_blk(ctx, p + "Gt"), kind=ROW, c=self.lnh, shared=True)
        d = db.dom
        E = srE["k"] + tb.SR_KMIN
        d.lookup(tb.SR, *[srE[f] for f in SR_F])
        d.lookup(tb.SRA, srE["k"], *[srE[f] for f in SRA_F])
        d.lookup(srE["tA"], srE["f"] * Dc + srE["oA"])          # E <= 0: |D| < 2^(23+E), no wrap
        d.lookup(srE["tR"], c["rhoD"])
        d.lookup(tb.RECIP, c["delta"] - (1 << 15), c["recip"])
        d.zero(Dc - srE["s"] * c["delta"] - c["rhoD"])
        ex = rn["e"] - E
        d.lookup(tb.SR, *[so[f] for f in SR_F])
        d.zero(so["k"] + tb.SR_KMIN - (2 + Gt - ex))
        gd.sr_elem(db, c["recip"], c["om"], so)
        d.lookup(24, Gt - ex)
        d.zero(c["fh"] * (1 - c["fh"]))
        d.zero(c["fh"] * (Gt - ex))
        db.dom.lookup(5, E + 5)
        db.dom.lookup(5, 10 - E)
        db.run()
        if ctx.active:
            # one flagged head per token: sum_h fh(h, t) = 1 at a random row point (half point over h)
            rt = ctx.chal(t)
            val = None
            if ctx.P:
                val = np.asarray(ctx.G.mle(f32(W()["fh"].sum(dim=1)), rt), dtype=np.int64)
            val = ctx.send_vals(None if val is None else val.reshape(-1, 1), (ctx.D, 1))[:, 0]
            # the check and the scaled claim on the traced value (a plain copy compared with F.one would record
            # nothing, and a numpy product would make the claim a constant of the recording)
            if not ctx.P and ctx.F.c(val) != ctx.F.one:
                raise ValueError("head flags")
            ctx.claim(p + "fh", cat(half_pt(ctx.D, self.lnh), rt),
                      {0: (val * pow(nh, P - 2, P)) % P if ctx.P else claim_scaled(ctx, val, pow(nh, P - 2, P))})

    # ---- softmax entries: P = EXPA(nu (M - acc) + (1 - nu)(2^24 - 1)), the attained row max
    def att_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T, nh, Ks = gp.t, gp.T, self.nh, self.Ks
        W = self.getw if ctx.P else None
        n = 2 + self.lnh + t
        db = DB(ctx, p + "att", n, Ks)
        blk = lambda X: f32(X.permute(2, 0, 1, 3).reshape(-1))              # (T, h, slot, u) -> [slot][t][h][u]
        acc = db.col("acc", lambda: blk(W()["accs"]), R_virt(ctx, (p, "acc")))
        Pc = db.col(p + "P", lambda: blk(W()["P"]), R_blk(ctx, p + "P"))
        Mc = db.col(p + "aM", lambda: f32(W()["Mh"].reshape(-1)), R_blk(ctx, p + "aM"), kind=ROW, c=2, shared=True)
        nu = self._pubclosed(db, "nu", self._nu_full, lambda pt: self._nu_closed(pt, Ks), Ks)
        db.dom.lookup(gt.EXPA, nu * (Mc - acc) + (1 - nu) * ((1 << 24) - 1), Pc)
        db.run()

    def _nu_full(self):
        """nu as (Ks, T, nh, 4) flat (public)."""
        return self._nu_blocks(0, self.Ks)

    def _tloc(self, tq):
        """Position inside the sequence and the sequence's first pool."""
        return tq % self.S, (tq // self.S) * (self.S // 4)

    def _nu_closed(self, pt, Ks):
        """glmpub.nu_blocks at pt (t's bits last): the mask reads only the position inside the sequence."""
        return glmpub.nu_blocks(pt[:, :pt.shape[1] - self.lB], self.kp, Ks, self.lS)

    def _vis_slot(self, pt):
        """[slot < min((t + 1) // 4, kp)] at pt (slot bits, then t's): t's position inside the sequence."""
        return glmpub.vis_jt(pt[:, :self.lkp + self.lS], self.lkp)

    def _vis_pool(self, pt):
        """valid(t, j) at pt (j's lP bits, then t's): j in t's sequence and below its visible bound,
        vis_jt on the low bits times eq on the sequence bits."""
        lP, lB, lS = self.lP, self.lB, self.lS
        if not lB:
            return glmpub.vis_jt(pt, lP)
        v = glmpub.vis_jt(cat(pt[:, :lP - lB], pt[:, lP:lP + lS]), lP - lB)
        e = eq_mle(pt.shape[0], pt[:, lP - lB:lP], pt[:, lP + lS:])
        F = self.gp.ctx.F
        return np.array([F.mul(F.c(v[:, 0]), F.c(e))], dtype=np.int64).T

    def _nu_blocks(self, k0, k1):
        """Slots [k0, k1) of nu as (k1 - k0, T, nh, 4) flat."""
        return self._nu_slots()[k0:k1].unsqueeze(2).expand(k1 - k0, self.gp.T, self.nh, 4).reshape(-1)

    def _nu_slots(self):
        """nu as (Ks, T, 4)."""
        cfg, T = self.cfg, self.gp.T
        dev = "cuda"
        tq = torch.arange(T, device=dev)
        kt = ((self._tloc(tq)[0] + 1) // 4).clamp(max=self.kp)
        u = torch.arange(4, device=dev)
        nu = torch.zeros((self.Ks, T, 4), dtype=torch.int64, device=dev)
        nu[:self.kp] = (torch.arange(self.kp, device=dev).unsqueeze(1) < kt.unsqueeze(0)).unsqueeze(-1).to(torch.int64)
        nu[self.kp] = ((u.unsqueeze(0) <= (tq % 4).unsqueeze(1)) & ((tq + 1) % 4 > 0).unsqueeze(1)).to(torch.int64)
        return nu

    # ---- slots: multiset side, address bits
    def slot_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T = gp.t, gp.T
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "slots", self.lkp + t, 1)
        bits = [db.col(f"sb{i}", (lambda i=i: f32(((W()["slots"] >> i) & 1).reshape(-1))),
                       R_blk(ctx, p + "sb", bmap=lambda b, i=i: i)) for i in range(self.lP)]
        tq = torch.arange(T, device="cuda")
        kt = ((self._tloc(tq)[0] + 1) // 4).clamp(max=self.kp)
        nus = (torch.arange(self.kp, device="cuda").unsqueeze(0) < kt.unsqueeze(1)).to(torch.int64).reshape(-1)
        nu = self._pubclosed(db, "nus", lambda: nus, self._vis_slot)
        ti = self._pubcol(db, "ti", tq, self.lkp, kind=ROW)
        s = Poly.const(0)
        for i, b in enumerate(bits):
            db.dom.zero(b * (1 - b))
            s = s + (1 << i) * b
        db.dom.lookup(self.dyn, ti, s, num=nu)
        db.run()

    # ---- top-k over the indexer scores
    def topk_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T, lP, P_ = gp.t, gp.T, self.lP, self.npool
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "topk", lP + t, 1)
        I = db.col("I", lambda: f32(W()["I"].reshape(-1)), R_virt(ctx, (p, "I")))
        sel = db.col(p + "sel", lambda: f32(W()["sel"].reshape(-1)), R_blk(ctx, p + "sel"))
        df = db.col(p + "dfl", lambda: f32(W()["dfl"].reshape(-1)), R_blk(ctx, p + "dfl"))
        th = self._rowc(db, p + "th", lambda: f32(W()["th"]), lP)
        jb = [db.col(f"jt{i}", (lambda i=i: f32((W()["jt"] >> i) & 1)), R_blk(ctx, p + "jt", bmap=lambda b, i=i: i),
                     kind=ROW, c=lP, shared=True) for i in range(lP)]
        jt = sum(((1 << i) * b for i, b in enumerate(jb)), Poly.const(0))
        tq = torch.arange(T, device="cuda")
        tl, base = self._tloc(tq)
        nvis = (tl + 1) // 4
        pj_ = torch.arange(P_, device="cuda").unsqueeze(0)
        valid = ((pj_ >= base.unsqueeze(1)) & (pj_ < (base + nvis).unsqueeze(1))).to(torch.int64)
        nu = self._pubclosed(db, "nuv", lambda: valid.reshape(-1), self._vis_pool)
        jj = self._pubcol(db, "pj", torch.arange(P_, device="cuda"), lP)
        ti = self._pubcol(db, "ti", tq, lP, kind=ROW)
        d = db.dom
        d.zero(sel * (1 - sel))
        d.zero(df * (1 - df))
        d.zero(df * (I - th))
        d.zero(sel * (1 - nu))
        d.lookup(24, nu * ((1 - df) * (sel * (I - th - 1) + (1 - sel) * (th - I - 1))
                           + df * (sel * (jt - jj) + (1 - sel) * (jj - jt - 1))))
        d.lookup(self.dyn, ti, jj, num=-sel)
        db.run()
        db = DB(ctx, p + "topk.rows", t, 1)
        jb = [db.col(f"jt{i}", (lambda i=i: f32((W()["jt"] >> i) & 1)), R_blk(ctx, p + "jt", bmap=lambda b, i=i: i))
              for i in range(lP)]
        jt = sum(((1 << i) * b for i, b in enumerate(jb)), Poly.const(0))

        def r_th(pt, vals):
            ctx.claim(p + "th", pt, {0: vals[:, 0]})
            ctx.put((p, "thv"), (pt, vals))
        db.col(p + "th", lambda: f32(W()["th"]), r_th)
        cnt = db.col("selcnt", lambda: f32(W()["sel"].sum(1)), R_virt(ctx, (p, "selcnt")))
        kt = self._pubcol(db, "kt", nvis.clamp(max=self.kp), 0, kind=ROW)
        ell = self._pubcol(db, "ell", base + (nvis - 1).clamp(min=0), 0, kind=ROW)   # jt <= the last visible pool
        for b in jb:
            db.dom.zero(b * (1 - b))
        db.dom.lookup(24, ell - jt)
        db.dom.zero(cnt - kt)
        db.run()

    # ---- indexer scores: cs = SR(dot, 10), relu flag
    def idx_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "idx", self.lih + self.lP + t, 1)
        hp = lambda X: f32(X.permute(0, 2, 1).reshape(-1))                  # (T, h, P) -> [t][p][h]
        dot = db.col("dot", lambda: hp(W()["dot"]), R_virt(ctx, (p, "dot")))
        cs = db.col(p + "cs", lambda: hp(W()["cs"]), R_blk(ctx, p + "cs"))
        ro = db.col(p + "ro", lambda: hp(W()["ro"]), R_blk(ctx, p + "ro"))
        d = db.dom
        d.lookup(10, dot + 512 - 1024 * cs)
        d.lookup(12, cs + (1 << 11))
        d.zero(ro * (1 - ro))
        d.lookup(12, ro * cs + (1 - ro) * (-cs - 1))
        db.run()

    # ---- pooling: Mx attained, E = CEXP(Mx - gl), Kp = Div(sum E ik, sum E, 1)
    def pool_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        T, li, lP = gp.T, self.lihd, self.lP
        W = self.getw if ctx.P else None
        D = ctx.D
        n = 2 + li + lP
        db = DB(ctx, p + "pool", n, 1)
        gl = db.col(p + "gl", lambda: f32(self._pool(W()["gl"]["q"])), R_blk(ctx, p + "gl"))
        ik = db.col("ikp", lambda: f32(self._pool(W()["ik"]["q"])), self._r_pool(p + "ik"))
        E = db.col(p + "pE", lambda: f32(W()["pE"].permute(0, 2, 1).reshape(-1)), R_blk(ctx, p + "pE"))
        Mx = db.col(p + "pM", lambda: f32(W()["pMx"].reshape(-1)), R_blk(ctx, p + "pM"), kind=ROW, c=2)
        Kp = db.col(p + "Kp", lambda: f32(W()["Kp"].reshape(-1)), R_blk(ctx, p + "Kp"), kind=ROW, c=2)

        def r_den(pt, vals):
            ctx.claim(p + "pE", cat(half_pt(D, 2), pt), {0: claim_scaled(ctx, vals[:, 0], pow(4, P - 2, P))})
        den = db.col("den", lambda: f32(W()["pE"].sum(dim=1).reshape(-1)), r_den, kind=ROW, c=2)
        num = db.col("num", lambda: f32((W()["pE"] * W()["ik"]["q"].view(-1, 4, self.ihd)).sum(dim=1).reshape(-1)),
                     R_virt(ctx, (p, "pnum")), kind=ROW, c=2)
        d = db.dom
        d.lookup(gt.CEXP, Mx - gl, E)
        rho = 2 * num + den - 2 * den * Kp
        d.lookup(24, rho)
        d.lookup(24, 2 * den - 1 - rho)
        d.lookup(tb.STAR8, Kp + 127)
        db.run()
        # the max is attained: prod_u (Mx - gl_u) = 0 over (c, p)
        db = DB(ctx, p + "pmx", li + lP, 1)
        Mi = db.col(p + "pM", lambda: f32(W()["pMx"].reshape(-1)), R_blk(ctx, p + "pM"))
        gs = []
        for u in range(4):
            def r_gu(pt, vals, u=u):
                ctx.claim(p + "gl", cat(const_pt(D, [u & 1, u >> 1]), pt), {0: vals[:, 0]})
            gs.append(db.col(f"glu{u}", (lambda u=u: f32(W()["gl"]["q"].view(-1, 4, self.ihd)[:, u].reshape(-1))), r_gu))
        db.dom.zero((Mi - gs[0]) * (Mi - gs[1]) * (Mi - gs[2]) * (Mi - gs[3]))
        db.run()

    def _r_pool(self, name):
        """Claims on a (c, t) tensor from a pool-layout (u, c, p) column: permute the point."""
        ctx, li = self.gp.ctx, self.lihd

        def f(pt, vals):
            u, c, pp = pt[:, :2], pt[:, 2:2 + li], pt[:, 2 + li:]
            ctx.claim(name, cat(c, u, pp), {0: vals[:, 0]})
        return f

    # ---- q~ and the indexer queries (SatShift, per-column shifts)
    def qtil_steps(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, T, E_attn = gp.t, gp.T, gp.M.E_attn
        W = self.getw if ctx.P else None
        cbt = self.cbt
        perm = hperm(self.nh, self.kvr, self.cbk).to("cuda")
        for nm, accn, cbx, K, kcv in (("qt", "accq", cbt, self.Kk, (E_attn - Ly.eWqk[perm])),
                                       ("iq", "acci", self.cbi, 1, (gp.M.cal.e[(Ly.l, "eiq")] - Ly.eWiq))):
            db = DB(ctx, p + nm, cbx + t, K)
            pm = (lambda X: X[:, perm]) if nm == "qt" else (lambda X: X)
            acc = db.col(accn, (lambda pm=pm, accn=accn: rm(pm(W()[accn]), cbx)), R_virt(ctx, (p, accn)))
            q, o, wh = (db.col(p + nm + f, (lambda pm=pm, nm=nm, k=k: rm(pm(W()[nm][k]), cbx)), R_blk(ctx, p + nm + f))
                        for f, k in (("", "q"), ("o", "o"), ("wh", "wh")))
            Eh = self._rowc(db, p + "nq.Eh", lambda: f32(W()["nq"]["Eh"]), cbx)
            pEh = self._rowc(db, p + "nq.pEh", lambda: f32(W()["nq"]["pEh"]), cbx)
            kc = kcv.to(torch.int64)
            kcc = self._pubcol(db, nm + "kc", rm(kc.unsqueeze(0), cbx), cbx)
            pkc = self._pubcol(db, nm + "pk", rm(p2_dev(kc).unsqueeze(0), cbx), cbx)
            gd.satshift_elem(db, acc, q, o, wh, kcc + Eh, pkc * pEh, 0, 127)
            db.run()

    # ---- input projections: aligned groups, Requant / norms, indexer key, head weights, gate logits
    def in_steps(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, T, cfg = gp.t, gp.T, self.cfg
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        g = self._grp()
        hEh = lambda db, c: db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"),
                                   kind=ROW, c=c, shared=True)
        # q_a: align, Requant8, NormScale (eps)
        for nm, cbx, K in (("q", self.cbq, self.Kq), ("kv", self.cbk, self.Kk), ("ik", self.lihd, 1)):
            db = DB(ctx, p + "in." + nm, cbx + t, K)
            acc = db.col("acc" + nm, (lambda nm=nm, cbx=cbx: rm(W()["acc"][:, g[nm]], cbx)), R_virt(ctx, (p, "ina" + nm)))
            x = db.col(p + "x" + nm, (lambda nm=nm, cbx=cbx: rm(W()["al_" + nm]["x"], cbx)), R_blk(ctx, p + "x" + nm))
            sh = (self._mu(nm) - Ly.eWin[g[nm]]).to(torch.int64)
            sr = gd.sr_pub_cols(ctx, db, "al" + nm, rm(sh.unsqueeze(0), cbx), cbx)
            gd.sr_elem(db, acc, x, sr)
            if nm == "q":
                qq = db.col(p + "qq", lambda: rm(W()["rq"]["q"], cbx), R_blk(ctx, p + "qq"))
                qp = db.col(p + "qr8", lambda: rm(W()["nq"]["qp"], cbx), R_blk(ctx, p + "qr8"))
                e = self._rowc(db, p + "rq.e", lambda: f32(W()["rq"]["e"]), cbx)
                s_ = self._rowc(db, p + "rq.s", lambda: f32(W()["rq"]["s"]), cbx)
                mu = self._rowc(db, p + "nq.mu", lambda: f32(W()["nq"]["mu"]), cbx)
                gd.rq_elem(db, x, qq, e, s_)
                gd.ns_elem(db, qq, qp, mu)
            elif nm == "kv":
                qc = db.col(p + "qc", lambda: rm(W()["rc"]["q"], cbx), R_blk(ctx, p + "qc"))
                ch, co, cwh = (db.col(p + f, (lambda k=k: rm(W()["nuc"][k], cbx)), R_blk(ctx, p + f))
                               for f, k in (("ch", "q"), ("cho", "o"), ("chwh", "wh")))
                e = self._rowc(db, p + "rc.e", lambda: f32(W()["rc"]["e"]), cbx)
                s_ = self._rowc(db, p + "rc.s", lambda: f32(W()["rc"]["s"]), cbx)
                mu = self._rowc(db, p + "nuc.mu", lambda: f32(W()["nuc"]["mu"]), cbx)
                kk = self._rowc(db, p + "nuc.k", lambda: f32(W()["nuc"]["k"]), cbx)
                pk = self._rowc(db, p + "nuc.pk", lambda: f32(W()["nuc"]["pk"]), cbx)
                gd.rq_elem(db, x, qc, e, s_)
                gd.satshift_elem(db, qc * mu, ch, co, cwh, kk, pk, 0, 127)
            else:
                cs = {f: db.col(p + f, (lambda f=f, k=k: rm(k(), cbx)), R_blk(ctx, p + f)) for f, k in (
                    ("q8", lambda: W()["r8"]["q"]), ("cen", lambda: W()["cen"]), ("qk8", lambda: W()["r2k"]["q"]),
                    ("nk", lambda: W()["nuk"]["q"]), ("nko", lambda: W()["nuk"]["o"]), ("nkwh", lambda: W()["nuk"]["wh"]),
                    ("ik", lambda: W()["ik"]["q"]), ("iko", lambda: W()["ik"]["o"]), ("ikwh", lambda: W()["ik"]["wh"]))}
                rw = {nm2: self._rowc(db, p + nm2, (lambda k1=k1, k2=k2: f32(W()[k1][k2])), cbx) for nm2, k1, k2 in (
                    ("r8.e", "r8", "e"), ("r8.s", "r8", "s"), ("r2k.e", "r2k", "e"), ("r2k.s", "r2k", "s"),
                    ("nuk.mu", "nuk", "mu"), ("nuk.k", "nuk", "k"), ("nuk.pk", "nuk", "pk"))}

                def r_sum(pt, vals):
                    ctx.claim(p + "q8", cat(half_pt(ctx.D, cbx), pt), {0: claim_scaled(ctx, vals[:, 0], pow(1 << cbx, P - 2, P))})
                ssum = db.col("q8sum", lambda: f32(W()["r8"]["q"].sum(dim=1)), r_sum, kind=ROW, c=cbx)
                gd.rq_elem(db, x, cs["q8"], rw["r8.e"], rw["r8.s"])
                db.dom.zero(cs["cen"] - (self.ihd * cs["q8"] - ssum))
                gd.rq_elem(db, cs["cen"], cs["qk8"], rw["r2k.e"], rw["r2k.s"])
                gd.satshift_elem(db, cs["qk8"] * rw["nuk.mu"], cs["nk"], cs["nko"], cs["nkwh"], rw["nuk.k"], rw["nuk.pk"], 0, 127)
                ikw = self._pubcol(db, "ikw", Ly.ikw.to(torch.int64), cbx)
                ikb = self._pubcol(db, "ikb", Ly.ikb.to(torch.int64), cbx)
                gd.satshift_elem(db, cs["nk"] * ikw, cs["ik"], cs["iko"], cs["ikwh"], 12, 1 << 12, ikb, 127)
            db.run()
        # head weights and gate logits: SatShift from the accumulator
        for nm, cbx, kcv, B in (("iw", self.lih, gp.M.cal.e[(Ly.l, "eiw")] - Ly.eWin[g["iw"]], 127),
                                ("ig", self.lihd, -G.HC_E - Ly.eWin[g["ig"]], G.HC_B)):
            db = DB(ctx, p + "in." + nm, cbx + t, 1)
            acc = db.col("acc" + nm, (lambda nm=nm, cbx=cbx: rm(W()["acc"][:, g[nm]], cbx)), R_virt(ctx, (p, "ina" + nm)))
            key = "iw" if nm == "iw" else "gl"
            qn = "iw" if nm == "iw" else "gl"
            q = db.col(p + qn, (lambda key=key, cbx=cbx: rm(W()[key]["q"], cbx)),
                       R_blk(ctx, p + "iw") if nm == "iw" else self._r_glq())
            o = db.col(p + qn + "o", (lambda key=key, cbx=cbx: rm(W()[key]["o"], cbx)), R_blk(ctx, p + qn + "o"))
            wh = db.col(p + qn + "wh", (lambda key=key, cbx=cbx: rm(W()[key]["wh"], cbx)), R_blk(ctx, p + qn + "wh"))
            Eh = hEh(db, cbx)
            pEh = db.col(self.hc.p + "n2.pEh", lambda: f32(HW()["n2"]["pEh"]), R_blk(ctx, self.hc.p + "n2.pEh"),
                         kind=ROW, c=cbx, shared=True)
            kc = kcv.to(torch.int64)
            kcc = self._pubcol(db, nm + "kc", kc, cbx)
            pkc = self._pubcol(db, nm + "pk", p2_dev(kc), cbx)
            if nm == "ig":
                ape = torch.round(Ly.ape * (1 << G.HC_E)).to(torch.int64)
                assert ape.shape == (4, 1 << cbx)
                bias = self._pubclosed(db, "ape", lambda ape=ape: ape[torch.arange(T, device="cuda") % 4].reshape(-1),
                                       lambda pt, ape=ape: glmpub.periodic4(pt, ape.tolist(), cbx))
                gd.satshift_elem(db, acc, q, o, wh, kcc + Eh, pkc * pEh, bias, B)
            else:
                gd.satshift_elem(db, acc, q, o, wh, kcc + Eh, pkc * pEh, 0, B)
            db.run()
        # per-row: Requant / norms
        db = DB(ctx, p + "in.rows", t)
        Eh = db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"))
        rq = gd.rq_rows(ctx, db, p + "rq.", lambda: W()["rq"], self.Kq, self.cbq, (p, "aselq"))
        nq = gd.ns_rows(ctx, db, p + "nq.", lambda: W()["nq"], (p, "sqq"), gp.gtab.eps_tag["q_a"], rq["e"] + self._mu("q") - Eh)
        db.dom.lookup(4, G.EHQ_MAX - nq["Eh"])            # Ehq <= EHQ_MAX: q~ / iq shifts wrap-free (check_shifts)
        rc = gd.rq_rows(ctx, db, p + "rc.", lambda: W()["rc"], self.Kk, self.cbk, (p, "aselc"))
        gd.nu_rows(ctx, db, p + "nuc.", lambda: W()["nuc"], (p, "sqc"), gp.gtab.eps_tag["kv_a"],
                   rc["e"] + self._mu("kv") - Eh, gt.UNIT126, G.NU_MB, G.LAT_S)
        r8 = gd.rq_rows(ctx, db, p + "r8.", lambda: W()["r8"], 1, self.lihd, (p, "asel8"))
        r2k = gd.rq_rows(ctx, db, p + "r2k.", lambda: W()["r2k"], 1, self.lihd, (p, "asel2k"))
        gd.nu_rows(ctx, db, p + "nuk.", lambda: W()["nuk"], (p, "sqk"), gp.gtab.eps_tag["ik"],
                   r2k["e"] + r8["e"] + self._mu("ik") - Eh - 7, gt.UNIT126, G.NU_MB, G.IK_S)
        db.run()

    def _r_glq(self):
        """gl from the (c, t) SatShift domain -> the pool layout (u, c, p)."""
        ctx, p, li = self.gp.ctx, self.p, self.lihd

        def f(pt, vals):
            c, tt = pt[:, :li], pt[:, li:]
            ctx.claim(p + "gl", cat(tt[:, :2], c, tt[:, 2:]), {0: vals[:, 0]})
        return f

    def _mu(self, nm):
        return int(self.Ly.eWin[self._grp()[nm]].max())


# ------------------------------------------------------------------- MLA reductions
FOLD_ELEMS = 1 << 26     # fold_last works through larger (or host-resident) tensors in pieces of this size


def fold_last(Gx, X, r):
    """sum_j eq(r, j) X[..., j] for an integer tensor X (last dim 2^k) -> ext (D, prod(rest)).  X may
    be a host tensor (a parked witness entry, see hostv) or a large GPU one: it is then folded in
    pieces along its first dimension (the fold is linear)."""
    L = X.shape[-1]
    e = Gx.eq_table(r)[:, :L].contiguous()
    R_ = X.numel() // L
    if X.is_cuda and X.numel() <= FOLD_ELEMS:
        return Gx.rowdot(f32(X.contiguous()).reshape(-1), e, R_, L)
    out = torch.empty((Gx.D, R_), dtype=torch.int32, device="cuda")
    per = X.numel() // X.shape[0]
    step = max(1, FOLD_ELEMS // per)
    off = 0
    for i in range(0, X.shape[0], step):
        Xc = to_dev(X[i:i + step]).contiguous()
        n = Xc.numel() // L
        out[:, off:off + n] = Gx.rowdot(f32(Xc).reshape(-1), e, n, L)
        off += n
        del Xc
    return out


def hostv(w, key):
    """Witness entry key without copying it to the GPU when it is parked (a host tensor; reshape and
    permute stay host views, fold_last moves pieces): else the entry itself."""
    return w.host(key) if hasattr(w, "host") else w[key]


def hslice(w, key, fn):
    """fn(entry) on the GPU, fn (a reshape / index) applied to the host copy of a parked entry first, so
    only the slice is moved (in its stored integer type: f32 takes any)."""
    return to_dev(fn(hostv(w, key)))


def host_view(x):
    """A CUDA tensor aliasing the page-locked host tensor x (same strides): GPU kernels read the host
    memory over the bus (pinned and cudaHostRegister'ed memory is device-accessible at its host address)."""
    import cupy as cp
    st = x.untyped_storage()
    mem = cp.cuda.UnownedMemory(st.data_ptr(), st.nbytes(), owner=st, device_id=torch.cuda.current_device())
    arr = cp.ndarray((st.nbytes(),), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(mem, 0))
    flat = torch.as_tensor(arr, device="cuda").view(x.dtype)
    return torch.as_strided(flat, tuple(x.shape), tuple(x.stride()), x.storage_offset())


def to_dev(x):
    """x on the GPU.  A strided host view is not gathered on the CPU: a page-locked one with contiguous
    rows is gathered by the GPU from host memory (host_view), else the storage span it covers is copied
    (when it is at most twice x) and the view is rebuilt on the GPU."""
    if x.is_cuda:
        return x
    if x.is_contiguous():
        return x.cuda(non_blocking=True)
    if x.numel() and x.stride(-1) == 1 and x.shape[-1] * x.element_size() >= 256 and x.is_pinned():
        return host_view(x).contiguous()         # contiguous rows: the GPU reads whole bus transactions
    span = 1 + sum((n - 1) * st for n, st in zip(x.shape, x.stride()) if n > 0)
    if x.numel() == 0 or min(x.stride()) < 0 or span > 2 * x.numel():
        return x.contiguous().cuda(non_blocking=True)
    flat = torch.empty(0, dtype=x.dtype).set_(x.untyped_storage(), x.storage_offset(), (span,), (1,))
    return torch.as_strided(flat.cuda(non_blocking=True), tuple(x.shape), tuple(x.stride()))


def ext_from(Gx, X):
    return Gx.from_base(f32(X.contiguous()).reshape(-1))


SPLIT_ELEMS = int(os.environ.get("ZK_SPLIT_ELEMS", str(1 << 26)))


def eq_sumcheck_split(ctx, label, n, c_eq, nfull, claim, pt, tabs_fn):
    """sum_x eq(pt, x_hi) prod_i F_i(x) over n variables: eq(pt) a ROW table over the n - c_eq top
    variables, F_i (nfull) FULL base tables, tabs_fn(lo, hi) -> those tables on entries [lo, hi).
    Over more than SPLIT_ELEMS entries it is split by the top s variables: the prover sends each group's
    S_g (eq over the other point bits), the verifier checks sum_g eq(pt_hi, g) S_g = claim, and each
    group is its own sumcheck.  Returns [(rho over the n variables (top bits fixed), finals of the F_i)]."""
    F = ctx.F
    s = 0
    while (1 << (n - s)) > SPLIT_ELEMS and s < n - c_eq:
        s += 1
    shapes = [(ROW, c_eq)] + [(FULL, 0)] * nfull
    terms = [(np.array(F.one), list(range(nfull + 1)))]
    m = n - s
    pt_lo, pt_hi = pt[:, :m - c_eq], pt[:, m - c_eq:]

    def tabs_g(g):
        return lambda: [Tab(ctx.G.eq_table(pt_lo), ROW, c_eq, shared=True)] + \
            [Tab(x, FULL) for x in tabs_fn(g << m, (g + 1) << m)]
    if s == 0:
        rho, fin = ctx.sumcheck(label, n, 1, shapes, np.array(claim), tabs=tabs_g(0) if ctx.proving else None,
                                terms=terms)
        check_eq(ctx, label, fin[0], pt, rho[:, c_eq:])
        return [(rho, fin[1:])]
    G_ = 1 << s
    parts = None
    if ctx.P:
        Gx = ctx.G
        e = Gx.eq_table(pt_lo)
        parts = []
        for g in range(G_):
            b = None
            for x in tabs_fn(g << m, (g + 1) << m):
                x = x.to(torch.int64)
                b = x if b is None else (b * x) % P
            b = (b.reshape(-1, 1 << c_eq).sum(dim=1) % P).to(torch.int32)
            parts.append(np.asarray(Gx.dot(Gx.from_base(b), e), dtype=np.int64))
            del b
        parts = np.stack(parts, axis=1)
    parts = ctx.send_vals(parts, (ctx.D, G_))
    ehi = eq_host_np(ctx.D, pt_hi, G_)
    tot = F.zero
    for g in range(G_):
        tot = F.add(tot, F.mul(F.c(ehi[:, g]), F.c(parts[:, g])))
    if tot != F.c(claim):
        raise ValueError(f"{label}: group sums")
    out = []
    for g in range(G_):
        lab = label + b"#%d" % g
        rho, fin = ctx.sumcheck(lab, m, 1, shapes, np.array(parts[:, g]), tabs=tabs_g(g) if ctx.proving else None,
                                terms=terms)
        check_eq(ctx, lab, fin[0], pt_lo, rho[:, c_eq:])
        out.append((cat(rho, const_pt(ctx.D, [(g >> i) & 1 for i in range(s)])), fin[1:]))
    return out


def prod_sc(ctx, label, n, tabs_fn, k, claim):
    """sum_x prod_i T_i(x) over n variables (k FULL tables) -> (rho, finals)."""
    F = ctx.F
    return ctx.sumcheck(label, n, 1, [(FULL, 0)] * k, np.array(claim), tabs=tabs_fn if ctx.proving else None,
                        terms=[(np.array(F.one), list(range(k)))])


class _MLAReduce:
    def jm_steps(self):
        """The row-max positions jm: Boolean bits and jm < 4 Ks (a static lookup, so this domain runs
        in the commit pass too; its bit columns are claimed by the row-max gather in reductions)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "jm.rows", self.lnh + t, 1)
        bits = [db.col(f"jm{i}", (lambda i=i: f32(((W()["jm"] >> i) & 1).reshape(-1))), R_blk(ctx, p + "jm", bmap=lambda b, i=i: i))
                for i in range(self.nbm)]
        jm = Poly.const(0)
        for i, b in enumerate(bits):
            db.dom.zero(b * (1 - b))
            jm = jm + (1 << i) * b
        db.dom.lookup(24, 4 * self.Ks - 1 - jm)
        db.run()

    def reductions(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, T, cb, Kd = gp.t, gp.T, gp.cb, gp.Kd
        P_ = ctx.P
        W = self.getw if P_ else None
        HW = self.hc.getw if P_ else None
        F, Gx, D = ctx.F, ctx.G, ctx.D
        mats = self.wmats() if P_ else {}
        # ---- D = sum over slots and u of P
        for pt, vals in ctx.take((p, "D")):
            bv = None
            if P_:
                e = Gx.eq_table(pt)
                Pb = W()["P"]                                           # (T, h, slot, u)
                s = Pb.sum(dim=3).permute(2, 0, 1).reshape(self.Ks, -1)  # [slot][t][h]
                bv = np.stack([np.asarray(Gx.dot(ext_from(Gx, s[i]), e), dtype=np.int64) for i in range(self.Ks)], axis=1)
                bv = (bv * pow(4, P - 2, P)) % P
            bv = ctx.send_vals(bv, (D, self.Ks))
            tot = F.zero
            for i in range(self.Ks):
                tot = F.add(tot, F.c(bv[:, i]))
            if F.mul(F.base(4), tot) != F.c(vals[:, 0]):
                raise ValueError("softmax denominators")
            ctx.claim(p + "P", cat(half_pt(D, 2), pt), {i: bv[:, i] for i in range(self.Ks)})
        # ---- row max: M = acc at jm, nu at jm = 1 (two gathers at one row point), jm bounded
        rr = ctx.chal(self.lnh + t)
        mv = None
        if P_:
            mv = np.asarray(Gx.mle(f32(W()["Mh"].reshape(-1)), rr), dtype=np.int64).reshape(-1, 1)
        mv = ctx.send_vals(mv, (D, 1))
        ctx.claim(p + "aM", rr, {0: mv[:, 0]})
        jmb = lambda: [b.reshape(-1) for b in bits_of(W()["jm"], self.nbm)]
        blk = lambda X: f32(X.permute(2, 0, 1, 3).reshape(-1))
        acc_blocks = lambda k0, k1: to_dev(hostv(W(), "accs").permute(2, 0, 1, 3)[k0:k1]).contiguous()
        gather_rowsum(ctx, b"mla-max", self.lnh + t, rr, self.Ks, 2,
                      [("acc", lambda: blk(W()["accs"]), R_virt(ctx, (p, "acc")))], lambda c: c[0], None, mv[:, 0],
                      None, p + "jm", jmb, split=(acc_blocks, lambda: W()["Mh"].reshape(-1)))
        Ks_ = self.Ks

        def nu_pub(rho, vals):
            if not ctx.P:
                k0, k1 = getattr(vals, "blocks", (0, Ks_))
                # the mask's blocks by their closed form (zk/glmpub.py; full evaluation with ZK_MLECHECK)
                exp = mle_pub(ctx, lambda: self._nu_closed(rho, Ks_)[:, k0:k1],
                              lambda: np.stack([mle_host(ctx, self._nu_blocks(k0, k1).reshape(k1 - k0, -1)[b], rho)
                                                for b in range(k1 - k0)], axis=1))
                got = getattr(vals, "src", None)       # the claimed blocks (the padded copy has no provenance,
                got = np.asarray(vals)[:, k0:k1] if got is None else got     # so it is not compared)
                if not np.array_equal(fred(exp), fred(got)):
                    raise ValueError("softmax mask")
        nu_rows = lambda: torch.ones(T * self.nh, dtype=torch.int64, device="cuda")      # nu at jm is 1
        gather_rowsum(ctx, b"mla-nu", self.lnh + t, rr, self.Ks, 2, [("nu", lambda: f32(self._nu_full()), nu_pub)],
                      lambda c: c[0], None, pub_c(D, 1), None, p + "jm", jmb, split=(self._nu_blocks, nu_rows))
        if not ctx.active:
            return
        # ---- top-k threshold: th = I at jt, count = sum sel
        (pth, vth), = ctx.take((p, "thv"))
        (pc, vc), = ctx.take((p, "selcnt"))
        gather_rowsum(ctx, b"mla-th", t, pth, 1, self.lP,
                      [("I", lambda: f32(W()["I"].reshape(-1)), R_virt(ctx, (p, "I"))),
                       (p + "sel", lambda: f32(W()["sel"].reshape(-1)), R_blk(ctx, p + "sel"))],
                      lambda c: c[0], 1, vth[:, 0], vc[:, 0], p + "jt", lambda: bits_of(W()["jt"], self.lP))
        # ---- Requant8 gathers
        cbq, cbk, li, cbt = self.cbq, self.cbk, self.lihd, self.cbt
        perm = lambda: W()["perm"]
        specs = [
            ("aselq", "sqq", b"mla-gq", t, self.Kq, cbq, [(p + "xq", lambda: rm(W()["al_q"]["x"], cbq), R_blk(ctx, p + "xq")),
                                                          (p + "qq", lambda: rm(W()["rq"]["q"], cbq), R_blk(ctx, p + "qq"))],
             lambda c: c[0], 1, p + "rq.jb", lambda: W()["rq"]["jb"]),
            ("aselc", "sqc", b"mla-gc", t, self.Kk, cbk, [(p + "xkv", lambda: rm(W()["al_kv"]["x"], cbk), R_blk(ctx, p + "xkv")),
                                                          (p + "qc", lambda: rm(W()["rc"]["q"], cbk), R_blk(ctx, p + "qc"))],
             lambda c: c[0], 1, p + "rc.jb", lambda: W()["rc"]["jb"]),
            ("asel8", None, b"mla-g8", t, 1, li, [(p + "xik", lambda: rm(W()["al_ik"]["x"], li), R_blk(ctx, p + "xik"))],
             lambda c: c[0], None, p + "r8.jb", lambda: W()["r8"]["jb"]),
            ("asel2k", "sqk", b"mla-g2k", t, 1, li, [(p + "cen", lambda: rm(W()["cen"], li), R_blk(ctx, p + "cen")),
                                                     (p + "qk8", lambda: rm(W()["r2k"]["q"], li), R_blk(ctx, p + "qk8"))],
             lambda c: c[0], 1, p + "r2k.jb", lambda: W()["r2k"]["jb"]),
            ("aseln", None, b"mla-gn", self.lnh + t, self.Kk, cbk,
             [("N", lambda: rm(W()["N"].reshape(T, -1)[:, perm()], cbt), R_virt(ctx, (p, "N")))],
             lambda c: c[0], None, p + "rn.jb", lambda: [b.reshape(-1) for b in W()["rn"]["jb"]]),
            ("aselr", None, b"mla-gr", t, self.Kk, cbt,
             [(p + "nq", lambda: rm(W()["rn"]["q"].reshape(T, -1)[:, perm()], cbt), R_blk(ctx, p + "nq")),
              ("omx", lambda: rm(W()["om"].repeat_interleave(self.kvr, dim=1)[:, perm()], cbt), self._om_full())],
             lambda c: c[0] * c[1], None, p + "rr.jb", lambda: W()["rr"]["jb"])]
        for akey, skey, lab, nrows, K, cbx, cols, h, qi, jbn, gb in specs:
            (pa, va), = ctx.take((p, akey))
            sq = None
            if skey is not None:
                (ps, vs), = ctx.take((p, skey))
                assert _same_point(pa, ps)
                sq = vs[:, 0]
            gather_rowsum(ctx, lab, nrows, pa, K, cbx, cols, h, qi, va[:, 0], sq, jbn, gb)
        # ---- indexer: I = sum_h iw relu(cs); dot = sum_c iq Kp; pooled numerator
        for pt, vals in ctx.take((p, "I")):
            # I(p, t) = sum_h iw(t, h) ro(h, p, t) cs(h, p, t): sumcheck over (h, p, t) with eq((p, t))
            lih, lP = self.lih, self.lP

            def tabs(lo, hi):
                w = W()
                per = self.ih * self.npool                                              # entries per token
                t0, t1 = lo // per, hi // per
                iwx = w["iw"]["q"][t0:t1].unsqueeze(1).expand(t1 - t0, self.npool, self.ih)   # [t][p][h]
                hp_ = lambda key: f32(to_dev(hostv(w, key)[t0:t1].permute(0, 2, 1)).contiguous().reshape(-1))
                return [f32(iwx.contiguous().reshape(-1)), hp_("ro"), hp_("cs")]
            for rho, fin in eq_sumcheck_split(ctx, b"mla-I", lih + lP + t, lih, 3, vals[:, 0], pt, tabs):
                ctx.claim(p + "iw", cat(rho[:, :lih], rho[:, lih + lP:]), {0: fin[0][:, 0]})
                ctx.claim(p + "ro", rho, {0: fin[1][:, 0]})
                ctx.claim(p + "cs", rho, {0: fin[2][:, 0]})
        for pt, vals in ctx.take((p, "dot")):
            rh, rp, rt = pt[:, :self.lih], pt[:, self.lih:self.lih + self.lP], pt[:, self.lih + self.lP:]

            def tabs(rh=rh, rp=rp, rt=rt):
                w = W()
                iqf = fold_last(Gx, w["iq3"].permute(2, 0, 1).reshape(self.ihd, -1), cat(rh, rt))   # (D, ihd)
                kpf = fold_last(Gx, w["Kp"].T, rp)
                return [Tab(iqf, FULL), Tab(kpf, FULL)]
            rc, fin = prod_sc(ctx, b"mla-dot", self.lihd, tabs, 2, vals[:, 0])
            ctx.claim(p + "iq", cat(rc, rh, rt), {0: fin[0][:, 0]})
            ctx.claim(p + "Kp", cat(rc, rp), {0: fin[1][:, 0]})
        for pt, vals in ctx.take((p, "pnum")):
            # num(c, p) = sum_u E(u, c, p) ik(u, c, p): sumcheck over (u, c, p) with eq((c, p))
            def tabs(pt=pt):
                w = W()
                return [Tab(Gx.eq_table(pt), ROW, 2, shared=True),
                        Tab(f32(w["pE"].permute(0, 2, 1).contiguous().reshape(-1)), FULL),
                        Tab(f32(self._pool(w["ik"]["q"])), FULL)]
            n_ = 2 + self.lihd + self.lP
            rho, fin = ctx.sumcheck(b"mla-pool", n_, 1, [(ROW, 2), (FULL, 0), (FULL, 0)], np.array(vals[:, 0]),
                                    tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
            check_eq(ctx, b"mla-pool", fin[0], pt, rho[:, 2:])
            ctx.claim(p + "pE", rho, {0: fin[1][:, 0]})
            ru, rc_, rp = rho[:, :2], rho[:, 2:2 + self.lihd], rho[:, 2 + self.lihd:]
            ctx.claim(p + "ik", cat(rc_, ru, rp), {0: fin[2][:, 0]})
        # ---- products with the weights
        A_hc = (lambda: rm(HW()["n2"]["qp"], cb)) if P_ else None
        for nm, Wn, cbo, Kout in (("q", "Wq", cbq, self.Kq), ("kv", "Wkv", cbk, self.Kk), ("ik", "Wik", li, 1),
                                  ("iw", "Wiw", self.lih, 1), ("ig", "Wig", li, 1)):
            cl = []
            for pt, vals in ctx.take((p, "ina" + nm)):
                po, v = combine_blocks(ctx, pt[:, :cbo], vals, nbits(Kout))
                cl.append((po, pt[:, cbo:], v))
            matmul(ctx, b"mla-in" + nm.encode(), self.hc.p + "qp2", A_hc, Kd, T, p + Wn, mats.get(Wn), Kout, cb, cl,
                   cbo=cbo)
        for key, Wn, cbo, Kout, A_name, A_fn, Kin, cbi in (
                ("accq", "Wqk", cbt, self.Kk, p + "qr8", lambda: rm(W()["nq"]["qp"], cbq), self.Kq, cbq),
                ("acci", "Wiq", self.cbi, 1, p + "qr8", lambda: rm(W()["nq"]["qp"], cbq), self.Kq, cbq),
                ("acco", "Wo", cb, Kd, p + "q2", lambda: rm(W()["rr"]["q"], cbt), self.Kk, cbt)):
            cl = []
            for pt, vals in ctx.take((p, key)):
                po, v = combine_blocks(ctx, pt[:, :cbo], vals, nbits(Kout))
                cl.append((po, pt[:, cbo:], v))
            matmul(ctx, b"mla-" + key.encode(), A_name, A_fn if P_ else None, Kin, T, p + Wn, mats.get(Wn), Kout, cbi, cl,
                   cbo=cbo)
        # ---- the latent gathers: scores and PV
        for pt, vals in ctx.take((p, "acc")):
            self.score_gather(pt, vals)
        for pt, vals in ctx.take((p, "N")):
            self.pv_gather(pt, vals)

    def _om_full(self):
        """omega replicated over the token row (c_low, h | c_high): claim om at (h point, t point)."""
        ctx, p, cbk, cbt = self.gp.ctx, self.p, self.cbk, self.cbt

        def f(rho, vals):
            for b in range(vals.shape[1]):
                if b and not ctx.P and not np.array_equal(fred(np.asarray(vals[:, b])), fred(np.asarray(vals[:, 0]))):
                    raise ValueError("omega blocks")
            ctx.claim(p + "om", cat(rho[:, cbk:cbt], rho[:, cbt:]), {0: vals[:, 0]})
        return f

    def score_gather(self, pt, vals):
        """acc(u, h, t; slot) = sum_c q~(t, h, c) c^(4 sl(t, slot) + u, c) at pt, per slot."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T, kvr, D = gp.t, gp.T, self.kvr, ctx.D
        F, Gx = ctx.F, ctx.G
        W = self.getw if ctx.P else None
        lk = log2(kvr)
        ru, rh, rt = pt[:, :2], pt[:, 2:2 + self.lnh], pt[:, 2 + self.lnh:]
        tau = ctx.chal(self.Ks)
        if hasattr(vals, "blocks"):                 # a group of slots (gather_split): the others weigh 0
            k0, k1 = vals.blocks
            tau = np.asarray(tau).copy()
            tau[:, :k0] = 0
            tau[:, k1:] = 0
        claim = F.zero
        for i in range(self.Ks):
            claim = F.add(claim, F.mul(F.c(tau[:, i]), F.c(vals[:, i])))

        def tabs():
            w = W()
            Qh = fold_last(Gx, w["qt3"].permute(0, 2, 1).reshape(-1, self.nh), rh)       # (D, T kvr) [t][c]
            Gt_ = self._gathered(w, tau, ru, None)                                      # (D, T kvr) [t][c]
            return [Tab(Gx.eq_table(rt), ROW, lk, shared=True), Tab(Qh, FULL), Tab(Gt_, FULL)]
        rho, fin = ctx.sumcheck(b"mla-sA", lk + t, 1, [(ROW, lk), (FULL, 0), (FULL, 0)], np.array(claim),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        rc, rt2 = rho[:, :lk], rho[:, lk:]
        check_eq(ctx, b"mla-sA", fin[0], rt, rt2)
        cbk = self.cbk
        ctx.point_claim(p + "qt", cat(rc[:, :cbk], rh, rt2, rc[:, cbk:]), fin[1][:, 0],
                        data=rm(W()["qt"]["q"][:, W()["perm"]], self.cbt) if ctx.P else None)
        self.latent(b"mla-s", fin[2][:, 0], rt2, tau, ru, rc)

    def pv_gather(self, pt, vals):
        """N(c, h, t) = sum_{slot, u} P(u, h, t; slot) c^(4 sl(t, slot) + u, c) at the nrq point."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T, D = gp.t, gp.T, ctx.D
        F, Gx = ctx.F, ctx.G
        W = self.getw if ctx.P else None
        cbk, cbt = self.cbk, self.cbt
        tc = ctx.chal(nbits(self.Kk)) if self.Kk > 1 else np.zeros((D, 0), dtype=np.int64)
        v = ctx.blockcomb(tc, vals)
        rc = cat(pt[:, :cbk], tc)
        rh, rt = pt[:, cbk:cbt], pt[:, cbt:]
        Ks = self.Ks
        bw = np.zeros((D, Ks), dtype=np.int64)
        bw[0, :] = 1

        def tabs():
            w = W()
            Ph = fold_last(Gx, w["P"].permute(2, 0, 3, 1), rh)                         # (D, Ks T 4) [slot][t][u]
            LG = self._lg(w, rc)                                                        # (D, Ks T 4)
            return [Tab(Gx.eq_table(rt), ROW, 2, shared=True), Tab(Ph, FULL), Tab(LG, FULL)]
        rho, fin = ctx.sumcheck(b"mla-pA", 2 + t, Ks, [(ROW, 2), (FULL, 0), (FULL, 0)], np.array(v),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])], bw=bw)
        ru, rt2 = rho[:, :2], rho[:, 2:]
        check_eq(ctx, b"mla-pA", fin[0], rt, rt2)
        ctx.claim(p + "P", cat(ru, rh, rt2), {i: fin[1][:, i] for i in range(Ks)})
        tau = ctx.chal(Ks)
        v2 = F.zero
        for i in range(Ks):
            v2 = F.add(v2, F.mul(F.c(tau[:, i]), F.c(fin[2][:, i])))
        self.latent(b"mla-p", np.array(v2, dtype=np.int64), rt2, tau, ru, rc)

    def _gathered(self, w, tau, ru, rc):
        """sum_slot tau_slot sum_u eq(ru, u) c^(4 sl + u, .) as (D, T kvr) [t][c] (rc None), in one
        kernel (cuda/mla_gather.cu; ch holds small integers)."""
        ctx = self.gp.ctx
        Gx, F, D_ = ctx.G, ctx.F, ctx.D
        T, kvr, Ks = self.gp.T, self.kvr, self.Ks
        eu = Gx.to_host(Gx.eq_table(ru))                                                # (D, 4)
        act = [i for i in range(Ks) if np.any(np.asarray(tau[:, i]) % P)]
        if not act:
            return None
        coef = np.stack([np.stack([np.array(F.mul(F.c(tau[:, i]), F.c(eu[:, u])), dtype=np.int64) for u in range(4)])
                         for i in act])                                                 # (A, 4, D)
        ch = w["ch"].to(torch.int64).contiguous()
        assert int(ch.abs().max()) < 1 << 15, "mla_gather: latent outside int16"
        sl = w["sl"].to(torch.int64).contiguous()
        if D_ not in _MLA_G:
            from . import kern
            _MLA_G[D_] = kern.file_module("mla_gather.cu", D_).get_function("mla_gather")
        from . import kern
        out = torch.empty((D_, T * kvr), dtype=torch.int32, device="cuda")
        cf = torch.from_numpy(coef.astype(np.int32)).cuda()
        sv = torch.tensor(act, dtype=torch.int32, device="cuda")
        kern.launch(_MLA_G[D_], 188 * 16, 256, [kern.ptr(ch), kern.ptr(sl), kern.ptr(sv), kern.ptr(cf),
                                                 np.int32(len(act)), np.int32(T), np.int32(kvr), np.int32(Ks),
                                                 kern.ptr(out)])
        return out

    def _gathered_ref(self, w, tau, ru, rc):
        """_gathered by ext tensors (reference)."""
        Gx = self.gp.ctx.G
        T, kvr = self.gp.T, self.kvr
        ch = w["ch"]
        eu = self.gp.ctx.G.to_host(Gx.eq_table(ru))                                     # (D, 4)
        F = self.gp.ctx.F
        acc = None
        for i in range(self.Ks):
            if not np.any(np.asarray(tau[:, i]) % P):              # a slot outside the claimed group
                continue
            for u in range(4):
                pos = (4 * w["sl"][:, i] + u).clamp(max=T - 1)
                coef = np.array(F.mul(F.c(tau[:, i]), F.c(eu[:, u])), dtype=np.int64)
                term = Gx.scale(ext_from(Gx, ch[pos]), coef)
                acc = term if acc is None else Gx.add(acc, term)
        return acc

    def _lg(self, w, rc):
        """LG(u, t; slot) = sum_c eq(rc, c) c^(4 sl(t, slot) + u, c): (D, Ks T 4) [slot][t][u]."""
        Gx = self.gp.ctx.G
        T = self.gp.T
        Lc = fold_last(Gx, w["ch"], rc)                                                  # (D, T)
        pos = (4 * w["sl"].unsqueeze(-1) + torch.arange(4, device="cuda")).clamp(max=T - 1)   # (T, Ks, 4)
        return Lc[:, pos.permute(1, 0, 2).reshape(-1)].contiguous()

    def latent(self, label, v, rt, tau, ru, rc):
        """v = sum_{t, slot} eq(rt, t) tau_slot Lt(sl(t, slot)), Lt(p) = sum_u eq(ru, u) c^(4p + u, rc):
        Step B over pools, then Step C over the slot address bits (the tail slot's address t >> 2 is public)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, T, D, lP, kp = gp.t, gp.T, ctx.D, self.lP, self.kp
        F, Gx = ctx.F, ctx.G
        W = self.getw if ctx.P else None
        cbk = self.cbk

        def tabsB():
            w = W()
            et = Gx.eq_table(rt)                                                         # (D, T)
            Z = torch.zeros((D, self.npool), dtype=torch.int64, device="cuda")
            from .lazy import to_dev
            bc = lambda col, n: col.reshape(D, 1).expand(D, n).contiguous()        # a (D,) value over n columns
            taud = to_dev(tau).reshape(D, -1)                                            # (D, Ks + 1), not read
            for i in range(self.Ks):
                wi = Gx.mul(et, bc(taud[:, i], T)).to(torch.int64)
                Z.index_add_(1, w["sl"][:, i], wi)
            Z = (Z % P).to(torch.int32)
            Lc = fold_last(Gx, w["ch"], rc)                                              # (D, T)
            eqv = Gx.eq_table(ru)                                                        # (D, 4), on the device
            n4 = Lc.shape[1] // 4
            Lt = Gx.add(Gx.add(Gx.mul(Lc[:, 0::4].contiguous(), bc(eqv[:, 0], n4)),
                               Gx.mul(Lc[:, 1::4].contiguous(), bc(eqv[:, 1], n4))),
                        Gx.add(Gx.mul(Lc[:, 2::4].contiguous(), bc(eqv[:, 2], n4)),
                               Gx.mul(Lc[:, 3::4].contiguous(), bc(eqv[:, 3], n4))))
            return [Tab(Z, FULL), Tab(Lt, FULL)]
        rp, fin = prod_sc(ctx, label + b"B", lP, tabsB, 2, v)
        ctx.point_claim(p + "ch", cat(rc[:, :cbk], ru, rp, rc[:, cbk:]), fin[1][:, 0],
                        data=rm(W()["ch"], cbk) if ctx.P else None)
        # tail slot: sum_t eq(rt, t) tau_tail eq(t >> 2, rp) = tau_tail eq(rt[2:], rp)
        z = _prover_claim(ctx, lambda: F.sub(F.c(fin[0][:, 0]), F.mul(F.c(tau[:, kp]), eq_point(F, rt[:, 2:], rp))))
        # Step C: sum_{slot < kp, t} tau_slot eq(rt, t) prod_j eq1(b_j(slot, t), rp_j)
        coefs, polys, expr = [], [Poly.var(0), Poly.var(1)], ("*", ("p", 0), ("p", 1))
        for j in range(lP):
            coefs += eq1_coefs(ctx, rp[:, j])
            polys.append(Poly.var(2 + j))
            expr = ("*", expr, ("+", ("*", ("c", 2 * j), ("p", 2 + j)), ("c", 2 * j + 1)))
        prog = Prog(polys, expr, coefs)
        if ctx.P:
            from .lazy import to_dev
            taur = to_dev(tau).reshape(D, -1)[:, :kp].contiguous()                       # not read
        else:
            taur = None

        def tabsC():
            w = W()
            return [Tab(taur, COL, self.lkp, shared=True), Tab(Gx.eq_table(rt), ROW, self.lkp, shared=True)] + \
                [Tab(f32(((w["slots"] >> j) & 1).reshape(-1)), FULL) for j in range(lP)]
        shapes = [(COL, self.lkp), (ROW, self.lkp)] + [(FULL, 0)] * lP
        rho, fc = ctx.sumcheck(label + b"C", self.lkp + t, 1, shapes, np.array(z), tabs=tabsC if ctx.proving else None,
                               prog=prog)
        rs, rt2 = rho[:, :self.lkp], rho[:, self.lkp:]
        check_eq(ctx, label + b"C", fc[1], rt, rt2)
        if not ctx.P:
            tv = ctx.F.zero
            es = eq_host_np(D, rs, kp)
            for i in range(kp):
                tv = F.add(tv, F.mul(F.c(es[:, i]), F.c(tau[:, i])))
            if tv != F.c(fc[0][:, 0]):
                raise ValueError("slot weights")
        for j in range(lP):
            ctx.claim(p + "sb", rho, {j: fc[2 + j][:, 0]})


for _k, _v in list(_MLAReduce.__dict__.items()):
    if callable(_v) and not _k.startswith("__"):
        setattr(MLA, _k, _v)


# =================================================================== KDA (gated delta rule)
def kda_wit(M, Ly, qp, Eh, cb=None, S=None):
    """Values of the KDA layer (exactly glm_model.kda) in the proof's terms.  Positions t = (i: 3 bits
    in the sub-chunk, j: 4 bits sub-chunk in the chunk, ch: chunk); T a multiple of 128.  S: the sequence
    length (T = B S, rows b-major, S a multiple of 128): the convolution and the state restart per sequence."""
    cfg = M.cfg
    cal = M.cal
    T, dev = qp.shape[0], qp.device
    H, D = cfg.kh, cfg.kd
    w_ = H * D
    l = Ly.l
    assert T % G.KDA_C == 0
    Sq = T if S is None else S                                          # (S is a sub-chunk tensor below)
    assert T % Sq == 0 and Sq % G.KDA_C == 0
    ncs = Sq // G.KDA_C                                                 # chunks per sequence
    nch, NJ = T // G.KDA_C, T // G.KDA_SUB
    W = {}
    acc = G.imm(qp, Ly.Win)
    W["acc"] = acc
    ys = {}
    for i, nm in enumerate("qkv"):
        cols = slice(i * w_, (i + 1) * w_)
        Wc, ex = Ly.conv[i]
        eK, eY = cal.e[(l, nm, "eK")], cal.e[(l, nm, "eY")]
        kx = (ex - Ly.eWin[cols]).unsqueeze(0) + Eh.unsqueeze(1)
        sx = gd.satshift_pack(acc[:, cols], kx, torch.zeros_like(acc[:, cols]), G.KX_B)
        xh = sx["q"]
        kap = torch.zeros_like(xh)
        xs, ks = xh.reshape(T // Sq, Sq, -1), kap.view(T // Sq, Sq, -1)  # causal within each sequence
        for jj in range(cfg.conv):
            sh = cfg.conv - 1 - jj
            ks[:, sh:] += Wc[jj].unsqueeze(0) * (xs[:, :-sh] if sh else xs)
        kp_ = G.gsr(kap, G.KAP_SH)
        y = G.tab_silu16(dev, eK + G.KAP_SH, eY, B=G.U_B)[kp_ + (1 << 16)]
        W["x" + nm] = sx
        W["kap" + nm] = kap
        W["kp" + nm] = kp_
        W["y" + nm] = y
        ys[nm] = y.reshape(T, H, D)
    del sx, xh, kap, kp_, y
    park(W, *[a + nm for a in ("x", "kap", "kp", "y") for nm in "qkv"])
    for nm in "qk":
        r = gd.rq_pack(ys[nm], log2(D), 0, 17, G.QK_PRE)
        eps = G.eps_int(1, 1e-6, r["e"] + cal.e[(l, nm, "eY")])
        nu = nu_pack(r["q"], G.L2C, 0, G.QK_MB, 181, eps)
        W["r" + nm], W["nu" + nm] = r, nu
    qh, kh, vh = W["nuq"]["q"], W["nuk"]["q"], ys["v"]
    del r, nu, eps, ys
    park(W, "rq", "rk", "nuq", "nuk")
    # decay, beta, output gate
    o0 = 3 * w_
    m_u = int(Ly.eWin[o0:o0 + D].max())
    fsh = (m_u - Ly.eWin[o0:o0 + D]).to(torch.int64)
    fa = G.gsr(acc[:, o0:o0 + D], fsh.unsqueeze(0))
    rfa = gd.rq_pack(fa, log2(D))
    accf = G.imm(rfa["q"], Ly.Wfb, ma=rfa["B"])
    bias_z = torch.round(Ly.dt * (1 << G.HC_E)).to(torch.int64)
    kz = (-G.HC_E - Ly.eWfb - m_u).unsqueeze(0) - (rfa["e"] - Eh).unsqueeze(1)
    sz = gd.satshift_pack(accf, kz, bias_z.unsqueeze(0).expand_as(accf), G.KZ_B)
    lam = G.tab_lam(dev, cfg.gate_lb)[sz["q"] + G.KZ_B].reshape(T, H, D)
    ob = o0 + D
    kb = (-G.HC_E - Ly.eWin[ob:ob + H]).unsqueeze(0) + Eh.unsqueeze(1)
    sb = gd.satshift_pack(acc[:, ob:ob + H], kb, torch.zeros_like(acc[:, ob:ob + H]), G.KZ_B)
    beta = G.tab_sig(dev, 8)[sb["q"] + G.KZ_B]
    og = ob + H
    mg = int(Ly.eWin[og:og + D].max())
    gsh = (mg - Ly.eWin[og:og + D]).to(torch.int64)
    ga = G.gsr(acc[:, og:og + D], gsh.unsqueeze(0))
    rga = gd.rq_pack(ga, log2(D))
    accg = G.imm(rga["q"], Ly.Wgb, ma=rga["B"])
    kg = (-G.HC_E - Ly.eWgb - mg).unsqueeze(0) - (rga["e"] - Eh).unsqueeze(1)
    sgz = gd.satshift_pack(accg, kg, torch.zeros_like(accg), G.KZ_B)
    sg = G.tab_sig(dev, 13)[sgz["q"] + G.KZ_B].reshape(T, H, D)
    W.update(m_u=m_u, fsh=fsh, fa=fa, rfa=rfa, accf=accf, z=sz, kzrow=Eh - rfa["e"], lam=lam, mg=mg, gsh=gsh, ga=ga,
             rga=rga, accg=accg, zg=sgz, kgrow=Eh - rga["e"], sg=sg, accb=acc[:, ob:ob + H], zb=sb, beta=beta,
             qh=qh, kh=kh, vh=vh, bias_z=bias_z)
    del fa, rfa, accf, sz, ga, rga, accg, sgz, sb, acc
    park(W, "acc", "fa", "rfa", "accf", "z", "ga", "rga", "accg", "zg", "accb", "zb", "lam", "sg", "beta", "qh", "kh",
         "vh")
    # ---- the recurrence, vectorized over chunks (U sequential within a chunk)
    C, SB = G.KDA_C, G.KDA_SUB
    X = lambda A: A.reshape(nch, C, H, D)
    lam5 = lam.reshape(NJ, SB, H, D)
    lc = torch.cumsum(lam5, dim=1)                                      # Lambda' within the sub-chunk
    S = lc[:, -1]                                                       # (NJ, H, D) sub-chunk totals
    S16 = S.reshape(nch, 16, H, D)
    Pj = torch.cumsum(S16, dim=1) - S16                                 # prefix before sub-chunk j
    Ptot = S16.sum(dim=1)                                               # (nch, H, D)
    lcf = lc.reshape(T, H, D)
    qt = G.qd(lcf, qh)
    kq = G.qd(lcf, kh)
    kt = G.qd(S.repeat_interleave(SB, dim=0) - lcf, kh)
    d0 = G.dec(Pj.reshape(NJ, H, D))
    de = G.dec((Ptot.unsqueeze(1) - Pj - S16).reshape(NJ, H, D))       # sub-chunk end -> chunk end
    d1 = G.dec(Ptot)
    # G[ch, j, b] = dec(Pj_j - Pj_b - S_b) for b < j
    jj = torch.arange(16, device=dev)
    tri = (jj.unsqueeze(1) > jj.unsqueeze(0))                           # (j, b)
    Gd = Pj.unsqueeze(2) - (Pj + S16).unsqueeze(1)                      # (nch, j, b, H, D)
    Gm = torch.where(tri[None, :, :, None, None], G.dec(torch.where(tri[None, :, :, None, None], Gd, torch.zeros_like(Gd))),
                     torch.zeros_like(Gd))
    q0 = G.mul8(d0.repeat_interleave(SB, dim=0), qt)
    k0 = G.mul8(d0.repeat_interleave(SB, dim=0), kq)
    kend = G.mul8(de.repeat_interleave(SB, dim=0), kt)
    # versions QV / KV (T, b, H, D), same-sub-chunk XQ / XK (NJ, i, i', H, D) and the scores, by blocks
    # of chunks (a whole-T version tensor is 17 GiB at T = 16384); the versions may go to the host
    ii = torch.arange(SB, device=dev)
    le = (ii.unsqueeze(1) >= ii.unsqueeze(0))
    lt = (ii.unsqueeze(1) > ii.unsqueeze(0))
    # versions in [-181, 181] (qd / mul8 outputs): parked as int16 (put widens a buffer if a block needs it)
    QV, KV = big_buffer((T, 16, H, D), dev, torch.int16), big_buffer((T, 16, H, D), dev, torch.int16)
    XQ, XK = big_buffer((NJ, SB, SB, H, D), dev, torch.int16), big_buffer((NJ, SB, SB, H, D), dev, torch.int16)
    Acr_q = torch.empty((nch, H, C, C), dtype=torch.int64, device=dev)
    Acr_k = torch.empty_like(Acr_q)
    sq_ = torch.empty((NJ, H, SB, SB), dtype=torch.int64, device=dev)
    sk_ = torch.empty_like(sq_)
    khJ = kh.reshape(NJ, SB, H, D)
    # host bounds for G.ieinsum, read once (no device max per block / chunk): QVb = mul8(Gt, qt) with Gt a dec
    # value in [0, 2^13] has |QVb| <= max |qt| (likewise KVb, kq); XQb / XKb are qd values; ktb, khJ, X(q0)[ch],
    # X(k0)[ch], X(kend)[ch] are slices of kt, kh, q0, k0, kend; Hq[ch] a Requant(H_B) output (or zero)
    mqt, mkq, mkt, mkh, mq0, mk0, mke, mqd = G.amax_host(qt, kq, kt, kh, q0, k0, kend, G.tab_qd(dev))
    nb = max(1, 1024 // C)                                              # chunks per block
    for c0 in range(0, nch, nb):
        c1 = min(nch, c0 + nb)
        t0, t1, j0, j1 = c0 * C, c1 * C, c0 * C // SB, c1 * C // SB
        tt = torch.arange(t0, t1, device=dev)
        jt_ = (tt >> 3) & 15
        Gt = Gm[tt >> 7, jt_]                                           # (tb, b, H, D)
        vmask = (jj.unsqueeze(0) < jt_.unsqueeze(1))[:, :, None, None]  # (tb, b)
        QVb = torch.where(vmask, G.mul8(Gt, qt[t0:t1].unsqueeze(1)), torch.zeros_like(Gt))
        KVb = torch.where(vmask, G.mul8(Gt, kq[t0:t1].unsqueeze(1)), torch.zeros_like(Gt))
        del Gt
        lcJ = lc[j0:j1]                                                 # (jb, 8, H, D)
        dl = lcJ.unsqueeze(2) - lcJ.unsqueeze(1)                        # Lambda'_i - Lambda'_i'
        z0 = torch.zeros_like(dl)
        qJ = qh.reshape(NJ, SB, 1, H, D)[j0:j1].expand_as(dl)
        kJ = kh.reshape(NJ, SB, 1, H, D)[j0:j1].expand_as(dl)
        XQb = torch.where(le[None, :, :, None, None], G.qd(torch.where(le[None, :, :, None, None], dl, z0), qJ), z0)
        XKb = torch.where(lt[None, :, :, None, None], G.qd(torch.where(lt[None, :, :, None, None], dl, z0), kJ), z0)
        del dl, z0
        # cross scores (b(s) < j(t)) per chunk and head: s = (b, i), the version of t for s's sub-chunk b
        # against k~(s), a contraction over d alone
        ktb = X(kt)[c0:c1].reshape(c1 - c0, 16, SB, H, D)                # [c][b][i][h][d]
        Acr_q[c0:c1] = G.ieinsum("ctbhd,cbihd->chtbi", QVb.reshape(c1 - c0, C, 16, H, D), ktb,
                                 bounds=(mqt, mkt)).reshape(c1 - c0, H, C, C)
        Acr_k[c0:c1] = G.ieinsum("ctbhd,cbihd->chtbi", KVb.reshape(c1 - c0, C, 16, H, D), ktb,
                                 bounds=(mkq, mkt)).reshape(c1 - c0, H, C, C)
        del ktb
        sq_[j0:j1] = G.ieinsum("jabhd,jbhd->jhab", XQb, khJ[j0:j1], bounds=(mqd, mkh))    # (jb, H, i, i')
        sk_[j0:j1] = G.ieinsum("jabhd,jbhd->jhab", XKb, khJ[j0:j1], bounds=(mqd, mkh))
        put_block(QV, slice(t0, t1), QVb)
        put_block(KV, slice(t0, t1), KVb)
        put_block(XQ, slice(j0, j1), XQb)
        put_block(XK, slice(j0, j1), XKb)
        del QVb, KVb, XQb, XKb
    Asm_q = torch.zeros_like(Acr_q)
    Asm_k = torch.zeros_like(Acr_k)
    for j in range(16):
        sl_ = slice(8 * j, 8 * j + 8)
        Asm_q[:, :, sl_, sl_] = sq_.reshape(nch, 16, H, SB, SB)[:, j]
        Asm_k[:, :, sl_, sl_] = sk_.reshape(nch, 16, H, SB, SB)[:, j]
    Aq = Acr_q + Asm_q
    Ak = Acr_k + Asm_k
    pos = torch.arange(C, device=dev)
    cq = pos.unsqueeze(1) >= pos.unsqueeze(0)
    ck = pos.unsqueeze(1) > pos.unsqueeze(0)
    G._check((Aq.masked_fill(~cq, 0) == Aq).all() & (Ak.masked_fill(~ck, 0) == Ak).all(), "")
    rAq = gd.rq_pack(Aq.permute(0, 2, 1, 3).reshape(T, H, C), log2(C))   # rows (t, h)
    rAk = gd.rq_pack(Ak.permute(0, 2, 1, 3).reshape(T, H, C), log2(C))
    Aqh = rAq["q"].reshape(nch, C, H, C)                                # [ch][t][h][s]
    Akh = rAk["q"].reshape(nch, C, H, C)
    eq_ = rAq["e"].reshape(nch, C, H)
    ek_ = rAk["e"].reshape(nch, C, H)
    U = torch.zeros((nch, C, H, D), dtype=torch.int64, device=dev)
    Hin = torch.zeros((nch, H, D, D), dtype=torch.int64, device=dev)
    Hout = torch.zeros_like(Hin)
    Hq = torch.zeros_like(Hin)
    fexp = torch.zeros((nch, H), dtype=torch.int64, device=dev)
    SQ = torch.zeros((nch, C, H, D), dtype=torch.int64, device=dev)
    SK = torch.zeros_like(SQ)
    INk = torch.zeros_like(SQ)
    Pp = torch.zeros_like(SQ)
    Hs = torch.zeros((H, D, D), dtype=torch.int64, device=dev)
    vX, bX = X(vh), beta.reshape(nch, C, H)
    for ch in range(nch):
        if ch % ncs == 0:                                               # a sequence starts from the zero state
            Hs = torch.zeros_like(Hs)
        Hin[ch] = Hs
        if ch % ncs:
            Hq_f, fe = G.requant(Hs.reshape(H, D * D), 0, 17, G.H_B)
            Hq[ch], fexp[ch] = Hq_f.reshape(H, D, D), fe
        SQ[ch] = G.ieinsum("thc,hcj->thj", X(q0)[ch], Hq[ch], bounds=(mq0, G.H_B))
        SK[ch] = G.ieinsum("thc,hcj->thj", X(k0)[ch], Hq[ch], bounds=(mk0, G.H_B))
        U[ch], INk[ch], Pp[ch] = G.kda_pseudo(Akh[ch], SK[ch], vX[ch], bX[ch], ek_[ch], fexp[ch].unsqueeze(1), aux=True)
        KVs = G.ieinsum("shc,shj->hcj", X(kend)[ch], U[ch], bounds=(mke, None))
        Hs = G.mulround(Hs, d1[ch].unsqueeze(-1), 13) + G.gsr(KVs, 7)
        Hout[ch] = Hs
    INq = G.ieinsum("cths,cshj->cthj", Aqh, U)
    ft = torch.maximum(7 + fexp.unsqueeze(1), eq_)                       # (nch, C, H)
    zq = G.gsr(SQ, (ft - 7 - fexp.unsqueeze(1)).unsqueeze(-1)) + G.gsr(INq, (ft - eq_).unsqueeze(-1))
    z_o = zq.reshape(T, H, D)
    if self_check(T):
        refs = [G.kda_chunks(qh[s0:s0 + Sq], kh[s0:s0 + Sq], vh[s0:s0 + Sq], lam[s0:s0 + Sq], beta[s0:s0 + Sq])
                for s0 in range(0, T, Sq)]                              # per sequence
        zref, ftref = torch.cat([r[0] for r in refs]), torch.cat([r[2] for r in refs])
        assert torch.equal(z_o, zref) and torch.equal(ft.reshape(T, H), ftref), "KDA recurrence witness"
    W.update(lc=lcf, S=S, Pj=Pj.reshape(NJ, H, D), Ptot=Ptot, qt=qt, kq=kq, kt=kt, d0=d0, de=de, d1=d1, Gm=Gm, QV=QV,
             KV=KV, XQ=XQ, XK=XK, q0=q0, k0=k0, kend=kend, Acr_q=Acr_q, Acr_k=Acr_k, Asm_q=Asm_q, Asm_k=Asm_k,
             rAq=rAq, rAk=rAk, U=U.reshape(T, H, D), Hin=Hin, Hout=Hout, Hq=Hq, fexp=fexp, SQ=SQ.reshape(T, H, D),
             SK=SK.reshape(T, H, D), INk=INk.reshape(T, H, D), INq=INq.reshape(T, H, D), Pp=Pp.reshape(T, H, D),
             ft=ft.reshape(T, H), zo=z_o)
    del (lam5, lc, S, S16, Pj, Ptot, lcf, qt, kq, kt, d0, de, d1, Gd, Gm, q0, k0, kend, Acr_q, Acr_k, Asm_q, Asm_k,
         sq_, sk_, Aq, Ak, rAq, rAk, Aqh, Akh, U, Hin, Hout, Hq, SQ, SK, INk, Pp, INq, zq)
    park(W, "lc", "S", "Pj", "Ptot", "qt", "kq", "kt", "d0", "de", "d1", "Gm", "q0", "k0", "kend", "Acr_q", "Acr_k",
         "Asm_q", "Asm_k", "rAq", "rAk", "U", "Hin", "Hout", "Hq", "SQ", "SK", "INk", "INq", "Pp", "lam", "beta")
    # ---- output
    eYv = cal.e[(l, "v", "eY")]
    ro = gd.rq_pack(z_o, log2(D))
    eps = G.eps_int(D * D, cfg.eps, ro["e"] + ft.reshape(T, H) - G.L2E + eYv)
    no = gd.ns_pack(ro["q"], eps)
    g = sg * no["qp"]
    Xt = (-no["Eh"]).max(dim=1).values
    fx = torch.zeros_like(no["Eh"])
    fx[torch.arange(T, device=dev), (-no["Eh"]).argmax(dim=1)] = 1
    sx = Xt.unsqueeze(1) + no["Eh"]
    wv = G.gsr(g, sx.unsqueeze(-1))
    rm_ = gd.rq_pack(wv.reshape(T, w_), cb if cb is not None else 10, B=G.Y_B)
    acco = G.imm(rm_["q"], Ly.Wo, ma=rm_["B"])
    kd = -(Ly.eWo + rm_["e"] + Xt - 13 + M.f_h)
    y = G.gsr(acco, kd.unsqueeze(1))
    if self_check(T):
        ref = torch.cat([G.kda(M, Ly, qp[s0:s0 + Sq], Eh[s0:s0 + Sq]) for s0 in range(0, T, Sq)])   # per sequence
        assert torch.equal(y, ref), "kda_wit differs from glm_model.kda"
    yh, yl = gd.limbs(y)
    W.update(ro=ro, no=no, g=g, Xt=Xt, fx=fx, sx=sx, wv=wv, rmo=rm_, acco=acco, kd=kd, y=y, yh=yh, yl=yl, eYv=eYv)
    return W


def eq3(F, a, b, c):
    """MLE at a of the cube function eq(b, x) eq(c, x): prod_i (a_i b_i c_i + (1 - a_i)(1 - b_i)(1 - c_i))."""
    r = F.one
    for i in range(a.shape[1]):
        ai, bi, ci = F.c(a[:, i]), F.c(b[:, i]), F.c(c[:, i])
        t1 = F.mul(F.mul(ai, bi), ci)
        t0 = F.mul(F.mul(F.sub(F.one, ai), F.sub(F.one, bi)), F.sub(F.one, ci))
        r = F.mul(r, F.add(t1, t0))
    return r


def shift_mle(D, x, y, d, n):
    """sum_t eq(x, t) eq(y, t - d) over t in [d, 2^n): the MLE of the relation x = y + d (no overflow), by a
    carry recursion over the n bits (O(n) field operations, which the recursive verifier traces)."""
    from .fe import fe
    F = fe(D)
    if d >= 1 << n:
        return np.array(F.zero, dtype=np.int64)
    p = [F.one, F.zero]                       # weight of carry 0 / 1 into bit i
    for i in range(n):
        X, Y, di = F.c(x[:, i]), F.c(y[:, i]), (d >> i) & 1
        e = {(0, 0): F.sub(F.one, X), (0, 1): X}
        f = {0: F.sub(F.one, Y), 1: Y}
        q = [F.zero, F.zero]
        for c in (0, 1):
            if c == 1 and i == 0:
                continue
            for yb in (0, 1):
                s_ = yb + di + c
                q[s_ >> 1] = F.add(q[s_ >> 1], F.mul(p[c], F.mul(e[(0, s_ & 1)], f[yb])))
        p = q
    return np.array(p[0], dtype=np.int64)


def succ_mle(D, x, y, n):
    """sum_c eq(x, c + 1) eq(y, c): x is the successor of y."""
    return shift_mle(D, x, y, 1, n)


def eq_mle(D, x, y):
    """eq(x, y) = prod_i (x_i y_i + (1 - x_i)(1 - y_i)) (1 when there are no bits)."""
    from .fe import fe
    F = fe(D)
    e = F.one
    for i in range(x.shape[1]):
        X, Y = F.c(x[:, i]), F.c(y[:, i])
        e = F.mul(e, F.add(F.mul(X, Y), F.mul(F.sub(F.one, X), F.sub(F.one, Y))))
    return np.array(e, dtype=np.int64)


def shift_seq_mle(D, x, y, d, n, lo):
    """shift_mle within blocks of 2^lo: x = y + d on the low lo bits (no overflow) and equal high bits (rows
    b-major: a shift that stays inside each sequence).  lo == n: shift_mle."""
    if lo == n:
        return shift_mle(D, x, y, d, n)
    from .fe import fe
    F = fe(D)
    return np.array(F.mul(F.c(shift_mle(D, x[:, :lo], y[:, :lo], d, lo)), F.c(eq_mle(D, x[:, lo:], y[:, lo:]))),
                    dtype=np.int64)


class KDA:
    """KDA layer (gated delta rule, chunks of 128, sub-chunks of 8); values from kda_wit."""

    def __init__(self, gp, p, Ly, hc, getw):
        self.gp, self.p, self.Ly, self.hc, self.getw = gp, p + "k.", Ly, hc, getw
        self.gname = self.p + "kda"
        cfg = gp.M.cfg
        self.cfg = cfg
        self.H, self.D = cfg.kh, cfg.kd
        self.lH, self.ld = log2(self.H), log2(self.D)
        self.w = self.H * self.D
        self.lw = self.lH + self.ld
        self.T = gp.T
        self.nch = gp.T // G.KDA_C
        self.lch = gp.t - 7
        # B sequences of S rows (b-major): the convolution and the state chain stay inside each sequence
        self.S = getattr(gp, "S", gp.T)
        self.lS = log2(self.S)
        self.ncs = self.S // G.KDA_C                                    # chunks per sequence
        self.lcs = self.lS - 7
        if self.S % G.KDA_C:                                            # chunks of 128 inside one sequence
            raise ValueError("KDA: the sequence length must be a multiple of 128")
        if self.lH + self.lch < 2:
            # the per-(head, chunk) row domains (state requant, fexp, s1) need at least 2 variables
            raise ValueError(f"KDA proof needs heads x chunks >= 4 (H = {self.H}, T = {gp.T})")
        self.NJ = gp.T // G.KDA_SUB
        self.cbw = min(gp.cb, self.lw)            # block bits of (T x w) tensors
        self.Kw = self.w >> self.cbw
        assert self.cbw >= self.ld
        # triangular layouts: versions per (sub-chunk j, earlier sub-chunk b), same-sub-chunk pairs
        self.vpairs = [(j, b) for j in range(1, 16) for b in range(j)]
        self.vidx = {pr: i for i, pr in enumerate(self.vpairs)}
        self.xpairs = {"XQ": [(a, b) for a in range(8) for b in range(a + 1)],
                       "XK": [(a, b) for a in range(8) for b in range(a)]}
        self.xidx = {k: {pr: i for i, pr in enumerate(v)} for k, v in self.xpairs.items()}

    # ------------------------------------------------------------ layouts
    def tw(self, X):
        """(T, H, D) or (T, w) -> rm((T x w), cbw)."""
        return rm(X.reshape(self.T, -1), self.cbw)

    def per_th(self, X):
        """(T, H) per-(token, head) values as a ROW (non-shared) column of a (cbw + t) x Kw domain:
        block b holds heads [b hb, (b + 1) hb), in-block (h_low, t)."""
        hb = 1 << (self.cbw - self.ld)
        return f32(X.reshape(self.T, self.Kw, hb).permute(1, 0, 2).reshape(-1))

    def r_th(self, name):
        """Route a per-(token, head) ROW column (c = ld) of a (T x w) domain to a (t, h) tensor (vars h, t)."""
        ctx, hb_bits = self.gp.ctx, self.cbw - self.ld

        def f(pt, vals):
            # pt = (h_low, t); block b = h_high
            hl, tt = pt[:, :hb_bits], pt[:, hb_bits:]
            for b in range(vals.shape[1]):
                ctx.claim(name, cat(hl, const_pt(ctx.D, bits_of(b, self.lH - hb_bits)), tt), {0: vals[:, b]})
        return f

    def declare(self):
        gp, p, t = self.gp, self.p, self.gp.t
        Kw, cbw, H, D, lH, ld = self.Kw, self.cbw, self.H, self.D, self.lH, self.ld
        hT = lH + t
        tw = lambda names: [(p + n, Kw, cbw + t) for n in names]
        th = lambda names: [(p + n, 1, hT) for n in names]
        rows = lambda pre, fields, c: [(pre + f, 1, c) for f in fields]
        items = tw(["x" + n + f for n in "qkv" for f in ("", "o", "wh")]) + tw(["kp" + n for n in "qkv"]) \
            + tw(["y" + n for n in "qkv"]) + tw(["q8", "k8", "qh", "kh"]) \
            + rows(p + "rq.", RQ_F, hT) + [(p + "rq.jb", ld, hT)] + rows(p + "rk.", RQ_F, hT) + [(p + "rk.jb", ld, hT)] \
            + rows(p + "nuq.", gd.NU_F, hT) + rows(p + "nuk.", gd.NU_F, hT) \
            + rows(p + "sq.", SRX_F, hT) + rows(p + "sk.", SRX_F, hT) \
            + [(p + n, 1, ld + t) for n in ("fa", "ga", "qfa", "qga")] \
            + rows(p + "rfa.", RQ_F, t) + [(p + "rfa.jb", ld, t)] + rows(p + "rga.", RQ_F, t) + [(p + "rga.jb", ld, t)] \
            + rows(p, ("pzr", "pgr"), t) \
            + tw(["z", "zo", "zwh", "lam", "zg", "zgo", "zgwh", "sg"]) + th(["zb", "zbo", "zbwh", "beta"]) \
            + tw(["lc", "qt", "kq", "kt", "q0", "k0", "kend", "U", "Uo", "Uwh", "c1", "c2", "c3", "c4",
                  "qo", "qn", "wv", "qm"]) \
            + [(p + n, 1, lH + ld + t - 3) for n in ("Pj", "d0", "de")] + [(p + "d1", 1, lH + ld + self.lch)] \
            + [(p + "Gm", 256, lH + ld + self.lch, False)] \
            + [(p + n, len(self.vpairs), lH + ld + 3 + self.lch, False) for n in ("QV", "KV")] \
            + [(p + n, len(self.xpairs[n]), lH + ld + t - 3, False) for n in ("XQ", "XK")] \
            + [(p + "Aq", 1, 7 + hT), (p + "Ak", 1, 7 + hT)] \
            + rows(p + "rAq.", RQ_F, hT) + [(p + "rAq.jb", 7, hT)] + rows(p + "rAk.", RQ_F, hT) + [(p + "rAk.jb", 7, hT)] \
            + th(["ft", "fl"]) + rows(p + "s2.", SRX_F, hT) + rows(p + "s3.", SRX_F, hT) + rows(p + "s4.", SRX_F, hT) \
            + rows(p + "s1.", SRX_F, lH + self.lch) + [(p + "fexp", 1, lH + self.lch)] \
            + [(p + n, 1, 2 * ld + lH + self.lch) for n in ("Hin", "Hout", "Hq")] \
            + [(p + n, 1, 2 * ld + lH + self.lch) for n in ("Hxh", "Ht", "Hc")] \
            + rows(p + "rH.", RQ_F, lH + self.lch) + [(p + "rH.jb", 2 * ld, lH + self.lch)] \
            + rows(p + "ro.", RQ_F, hT) + [(p + "ro.jb", ld, hT)] + rows(p + "no.", gd.NS_F, hT) \
            + rows(p + "sx.", SRX_F, hT) + th(["fx"]) + rows(p, ("Xt",), t) \
            + rows(p + "rm.", RQ_F, t) + [(p + "rm.jb", self.lw, t)] + rows(p + "sd.", SRX_F, t) \
            + [(p + "yh", gp.Kd, gp.cb + t), (p + "yl", gp.Kd, gp.cb + t)]
        gp.ctx.group(self.gname, items)

    # ------------------------------------------------------------ witness tensors
    def extra(self):
        """Derived witnesses (shift tuples, MulRound parts, flags), cached on the witness dict."""
        w = self.getw()
        if "_x" in w:
            return w["_x"]
        T, H, D, nch = self.T, self.H, self.D, self.nch
        cht = torch.arange(T, device="cuda") >> 7
        f = w["fexp"]                                                       # (nch, H)
        ft = w["ft"]
        ek, eq_ = w["rAk"]["e"], w["rAq"]["e"]                             # (T, H)
        fT = f[cht]                                                         # (T, H)
        x = dict(s1=6 - f, s2=13 - ek, s3=ft - 7 - fT, s4=ft - eq_, fl=(7 + fT >= eq_).to(torch.int64), fT=fT)
        x["c1"] = G.gsr(w["SK"], x["s1"][cht].unsqueeze(-1))
        x["c2"] = G.gsr(w["INk"], x["s2"].unsqueeze(-1))
        x["c3"] = G.gsr(w["SQ"], x["s3"].unsqueeze(-1))
        x["c4"] = G.gsr(w["INq"], x["s4"].unsqueeze(-1))
        assert torch.equal(x["c1"] + x["c2"], w["Pp"]) and torch.equal(x["c3"] + x["c4"], w["zo"])
        beta = w["beta"].unsqueeze(-1)
        x["usat"] = gd.satshift_pack(beta * ((w["vh"] << G.P_FRAC) - w["Pp"]), torch.full_like(w["vh"], 8 + G.P_FRAC),
                                     torch.zeros_like(w["vh"]), G.U_B)
        assert torch.equal(x["usat"]["q"], w["U"])
        Hin = w["Hin"]
        d1 = w["d1"].unsqueeze(-1)                                          # (nch, H, D_c, 1)
        x["Hxh"] = G.fdiv(Hin, 1 << 12)
        xl = Hin - (x["Hxh"] << 12)
        x["Ht"] = G.fdiv(xl * d1, 1 << 12)
        x["Hc"] = G.gsr(x["Hxh"] * d1 + x["Ht"], 1)
        x["rH"] = gd.rq_pack(Hin.reshape(nch, H, D * D), 2 * self.ld, 0, RH_EMAX, G.H_B)
        assert torch.equal(x["rH"]["q"].reshape(nch, H, D, D), w["Hq"])
        KVs = w["Hout"] - x["Hc"]
        x["KVr"] = KVs
        w["_x"] = x
        return x

    def tensors(self):
        if PARK:                         # host tensors live in TENPOOL until the next tensors() call
            return self._tensors()
        w = self.getw()
        if "_t" not in w:
            w["_t"] = self._tensors()
        return w["_t"]

    @host_tensors
    def _tensors(self):
        p, w, x = self.p, self.getw(), self.extra()
        T, H, D = self.T, self.H, self.D
        tw = self.tw
        out = {}
        for n in "qkv":
            for f, k in (("", "q"), ("o", "o"), ("wh", "wh")):
                out[p + "x" + n + f] = tw(w["x" + n][k])
            out[p + "kp" + n] = tw(w["kp" + n])
            out[p + "y" + n] = tw(w["y" + n])
        out[p + "q8"], out[p + "k8"] = tw(w["rq"]["q"]), tw(w["rk"]["q"])
        out[p + "qh"], out[p + "kh"] = tw(w["qh"]), tw(w["kh"])
        fl = lambda X: f32(X.reshape(-1))
        for pre, r in (("rq.", w["rq"]), ("rk.", w["rk"]), ("rAq.", w["rAq"]), ("rAk.", w["rAk"]), ("ro.", w["ro"]),
                       ("rH.", x["rH"])):
            for f in RQ_F:
                out[p + pre + f] = fl(r[f])
            out[p + pre + "jb"] = tcat([fl(b) for b in r["jb"]])
        for pre, r in (("rfa.", w["rfa"]), ("rga.", w["rga"]), ("rm.", w["rmo"])):
            for f in RQ_F:
                out[p + pre + f] = fl(r[f])
            out[p + pre + "jb"] = tcat([fl(b) for b in r["jb"]])
        for pre, nu in (("nuq.", w["nuq"]), ("nuk.", w["nuk"])):
            for f in gd.NU_F:
                out[p + pre + f] = fl(nu[f])
        for f in gd.NS_F:
            out[p + "no." + f] = fl(w["no"][f])
        for pre, k in (("sq.", w["nuq"]["k"]), ("sk.", w["nuk"]["k"]), ("s1.", x["s1"]), ("s2.", x["s2"]),
                       ("s3.", x["s3"]), ("s4.", x["s4"]), ("sx.", w["sx"]), ("sd.", w["kd"])):
            sp = sr_pack(k.reshape(-1))
            for f in SRX_F:
                out[p + pre + f] = f32(sp[f])
        out[p + "fa"], out[p + "ga"] = rm(w["fa"], self.ld), rm(w["ga"], self.ld)
        out[p + "qfa"], out[p + "qga"] = rm(w["rfa"]["q"], self.ld), rm(w["rga"]["q"], self.ld)
        out[p + "pzr"], out[p + "pgr"] = f32(mdl_p2t(w["kzrow"])), f32(mdl_p2t(w["kgrow"]))
        for nm, d_ in (("z", w["z"]), ("zg", w["zg"])):
            out[p + nm], out[p + nm + "o"], out[p + nm + "wh"] = tw(d_["q"]), tw(d_["o"]), tw(d_["wh"])
        out[p + "lam"], out[p + "sg"] = tw(w["lam"]), tw(w["sg"])
        out[p + "zb"], out[p + "zbo"], out[p + "zbwh"] = fl(w["zb"]["q"]), fl(w["zb"]["o"]), fl(w["zb"]["wh"])
        out[p + "beta"] = fl(w["beta"])
        for nm, X in (("lc", w["lc"]), ("qt", w["qt"]), ("kq", w["kq"]), ("kt", w["kt"]), ("q0", w["q0"]), ("k0", w["k0"]),
                      ("kend", w["kend"]), ("U", w["U"]), ("Uo", x["usat"]["o"]), ("Uwh", x["usat"]["wh"]),
                      ("c1", x["c1"]), ("c2", x["c2"]), ("c3", x["c3"]), ("c4", x["c4"]), ("qo", w["ro"]["q"]),
                      ("qn", w["no"]["qp"]), ("wv", w["wv"]), ("qm", w["rmo"]["q"])):
            out[p + nm] = tw(X)
        for nm in ("Pj", "d0", "de", "d1"):
            out[p + nm] = fl(w[nm])
        out[p + "Gm"] = fl(w["Gm"].permute(1, 2, 0, 3, 4))                 # [j][b][ch][h][c]
        # the version tensors in blocks (pairs): one gather on the GPU, in the parked storage type (no
        # widening), parked as one tensor (the concatenation of the blocks, in pair order)
        dv = lambda nm: (lambda v: v.cuda(non_blocking=True) if not v.is_cuda else v)(hostv(w, nm))
        for nm in ("QV", "KV"):
            V = dv(nm).reshape(self.nch, 16, 8, 16, H, D).permute(1, 3, 0, 2, 4, 5)   # [j][b][ch][i][h][c]
            jb = torch.tensor(self.vpairs, device="cuda")
            out[p + nm] = fl(V[jb[:, 0], jb[:, 1]])                             # block (j, b): [ch][i][h][c]
        for nm in ("XQ", "XK"):
            Xs = dv(nm).permute(1, 2, 0, 3, 4)                                  # [a][b][J][h][c]
            ab = torch.tensor(self.xpairs[nm], device="cuda")
            out[p + nm] = fl(Xs[ab[:, 0], ab[:, 1]])
        out[p + "Aq"], out[p + "Ak"] = fl(w["rAq"]["q"]), fl(w["rAk"]["q"])
        out[p + "ft"], out[p + "fl"], out[p + "fx"] = fl(w["ft"]), fl(x["fl"]), fl(w["fx"])
        out[p + "fexp"], out[p + "Xt"] = fl(w["fexp"]), fl(w["Xt"])
        for nm, X in (("Hin", w["Hin"]), ("Hout", w["Hout"]), ("Hq", w["Hq"]), ("Hxh", x["Hxh"]), ("Ht", x["Ht"]),
                      ("Hc", x["Hc"])):
            out[p + nm] = fl(X.permute(0, 1, 2, 3))                         # [ch][h][c][jv]
        out[p + "yh"], out[p + "yl"] = rm(w["yh"], self.gp.cb), rm(w["yl"], self.gp.cb)
        return out

    def open(self):
        ctx = self.gp.ctx
        ctx.open(self.gname, self.tensors() if ctx.P else None)

    def y_names(self):
        return self.p + "yh", self.p + "yl"

    def gety(self):
        w = self.getw()
        return w["yh"], w["yl"]

    # ------------------------------------------------------------ weights
    def wmats(self):
        Ly, w_, D, H = self.Ly, self.w, self.D, self.H
        o0, ob, og = 3 * w_, 3 * w_ + D, 3 * w_ + D + H
        m = {"Wq": Ly.Win[:, :w_], "Wk": Ly.Win[:, w_:2 * w_], "Wv": Ly.Win[:, 2 * w_:3 * w_],
             "Wfa": Ly.Win[:, o0:o0 + D], "Wb": Ly.Win[:, ob:ob + H], "Wga": Ly.Win[:, og:og + D],
             "Wfb": Ly.Wfb, "Wgb": Ly.Wgb, "Wo": Ly.Wo}
        return {k: v.contiguous() for k, v in m.items()}

    def _wcb(self):
        cb = self.gp.cb
        return {"Wq": (cb, self.cbw), "Wk": (cb, self.cbw), "Wv": (cb, self.cbw), "Wfa": (cb, self.ld),
                "Wb": (cb, self.lH), "Wga": (cb, self.ld), "Wfb": (self.ld, self.cbw), "Wgb": (self.ld, self.cbw),
                "Wo": (self.cbw, cb)}

    def weight_items(self):
        p, Kd = self.p, self.gp.Kd
        out = []
        for k, (ci, co) in self._wcb().items():
            Wm = self.wmats()[k]
            Ki, Ko = Wm.shape[0] >> ci, Wm.shape[1] >> co
            out.append((p + k, Ki * Ko, ci + co, (Ki, Ko)))
        return out

    def weight_tensors(self):
        mats, cbs = self.wmats(), self._wcb()
        return {self.p + k: wl(v, *cbs[k]) for k, v in mats.items()}

    # ------------------------------------------------------------ point helpers
    def claim_nat(self, name, rc, rh, rt, value):
        """A claim on a (T x w) tensor (rm, cbw) at the natural point (c, h, t)."""
        ctx, hb = self.gp.ctx, self.cbw - self.ld
        ctx.point_claim(name, cat(rc, rh[:, :hb], rt, rh[:, hb:]), value,
                        data=(self._nat_tensor(name) if ctx.P else None))

    def _nat_tensor(self, name):
        """The committed (T x w) tensor name, built alone (tw of its witness entry) instead of the whole
        group (fallback: tensors())."""
        w, x = self.getw(), self.extra()
        k = name[len(self.p):]
        src = None
        for n in "qkv":
            for f, kk in (("", "q"), ("o", "o"), ("wh", "wh")):
                if k == "x" + n + f:
                    src = lambda n=n, kk=kk: w["x" + n][kk]
            if k in ("kp" + n, "y" + n):
                src = lambda k=k: w[k]
        direct = {"q8": lambda: w["rq"]["q"], "k8": lambda: w["rk"]["q"], "qo": lambda: w["ro"]["q"],
                  "qn": lambda: w["no"]["qp"], "qm": lambda: w["rmo"]["q"], "Uo": lambda: x["usat"]["o"],
                  "Uwh": lambda: x["usat"]["wh"]}
        for nm in ("z", "zg"):
            for f, kk in (("", "q"), ("o", "o"), ("wh", "wh")):
                direct[nm + f] = (lambda nm=nm, kk=kk: w[nm][kk])
        for nm in ("qh", "kh", "lam", "sg", "lc", "qt", "kq", "kt", "q0", "k0", "kend", "U", "wv"):
            direct[nm] = (lambda nm=nm: w[nm])
        for nm in ("c1", "c2", "c3", "c4"):
            direct[nm] = (lambda nm=nm: x[nm])
        src = src or direct.get(k)
        if src is None:
            return self.tensors()[name]
        return self.tw(src())

    def r_nat(self, name, order):
        """Route of a FULL column over a domain whose variables are a permutation of (c, h, t) parts.
        order: callable pt -> (rc, rh, rt)."""
        def f(pt, vals):
            assert vals.shape[1] == 1
            rc, rh, rt = order(pt)
            self.claim_nat(name, rc, rh, rt, vals[:, 0])
        return f

    # ------------------------------------------------------------ prove pass
    def steps(self):
        ctx = self.gp.ctx
        self.out_steps()
        self.o_steps()
        self.u_steps()
        self.a_steps()
        self.ver_steps()
        self.chunk_steps()
        self.sub_steps()
        self.st_steps()
        self.in_steps()
        if not ctx.active:
            return
        self.reductions()

    def _cols_tw(self, db, names, data):
        ctx = self.gp.ctx
        return {n: db.col(self.p + n, (lambda n=n: self.tw(data(n))), R_blk(ctx, self.p + n)) for n in names}

    def _th(self, db, name, X):
        """per-(token, head) ROW column of a (T x w) domain (tensor name over (h, t))."""
        return db.col(self.p + name, lambda: self.per_th(X()), self.r_th(self.p + name), kind=ROW, c=self.ld)

    def _t(self, db, name, X, c):
        return db.col(self.p + name, lambda: f32(X()), R_blk(self.gp.ctx, self.p + name), kind=ROW, c=c, shared=True)

    def out_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        cb, t, Kd = gp.cb, gp.t, gp.Kd
        W = self.getw if ctx.P else None
        db = DB(ctx, p + "out", cb + t, Kd)
        acc = db.col("acco", lambda: rm(W()["acco"], cb), R_virt(ctx, (p, "acco")))
        yh = db.col(p + "yh", lambda: rm(W()["yh"], cb), R_blk(ctx, p + "yh"))
        yl = db.col(p + "yl", lambda: rm(W()["yl"], cb), R_blk(ctx, p + "yl"))
        sr = {f: db.col(p + "sd." + f, (lambda f=f: f32(sr_pack(W()["kd"])[f])), R_blk(ctx, p + "sd." + f),
                        kind=ROW, c=cb, shared=True) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        gd.sr_elem(db, acc, (1 << 12) * yh + yl, sr)
        gd.limb_elem(db, yh, yl)
        db.run()
        db = DB(ctx, p + "out.rows", t)
        rmm = gd.rq_rows(ctx, db, p + "rm.", lambda: W()["rmo"], self.Kw, self.cbw, (p, "aselm"), B=G.Y_B)
        Xt = db.col(p + "Xt", lambda: f32(W()["Xt"]), R_blk(ctx, p + "Xt"))
        Kc = -(self.Ly.eWo - 13 + gp.M.f_h)
        gd.sr_tuple_rows(ctx, db, p + "sd.", lambda: W()["kd"], Kc - rmm["e"] - Xt)
        db.run()

    def o_steps(self):
        """z = c3 + c4 -> Requant8 per (t, h) -> NormScale (eps) -> * sigma -> head alignment -> token-row Requant8."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, cbw, ld = gp.t, self.cbw, self.ld
        W = self.getw if ctx.P else None
        X = self.extra if ctx.P else None
        db = DB(ctx, p + "o", cbw + t, self.Kw)
        cc = {n: db.col(p + n, (lambda n=n: self.tw({"c3": X()["c3"] if ctx.P else None, "c4": X()["c4"] if ctx.P else None,
                                                     "qo": W()["ro"]["q"], "qn": W()["no"]["qp"], "sg": W()["sg"],
                                                     "wv": W()["wv"], "qm": W()["rmo"]["q"]}[n])), R_blk(ctx, p + n))
              for n in ("c3", "c4", "qo", "qn", "sg", "wv", "qm")}
        eo = self._th(db, "ro.e", lambda: W()["ro"]["e"])
        so = self._th(db, "ro.s", lambda: W()["ro"]["s"])
        mu = self._th(db, "no.mu", lambda: W()["no"]["mu"])
        sx = {f: db.col(p + "sx." + f, (lambda f=f: self.per_th(sr_pack(W()["sx"])[f].reshape(self.T, self.H))),
                        self.r_th(p + "sx." + f), kind=ROW, c=ld) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        em = self._t(db, "rm.e", lambda: W()["rmo"]["e"], cbw)
        sm = self._t(db, "rm.s", lambda: W()["rmo"]["s"], cbw)
        gd.rq_elem(db, cc["c3"] + cc["c4"], cc["qo"], eo, so)
        gd.ns_elem(db, cc["qo"], cc["qn"], mu)
        gd.sr_elem(db, cc["sg"] * cc["qn"], cc["wv"], sx)
        gd.rq_elem(db, cc["wv"], cc["qm"], em, sm, G.Y_B)
        db.run()
        db = DB(ctx, p + "o.rows", self.lH + t)
        ro = gd.rq_rows(ctx, db, p + "ro.", lambda: {k: (v.reshape(-1) if torch.is_tensor(v) and v.dim() == 2 else
                                                         ([b.reshape(-1) for b in v] if k == "jb" else v))
                                                     for k, v in W()["ro"].items()}, 1, ld, (p, "aselo"))
        ft = db.col(p + "ft", lambda: f32(W()["ft"].reshape(-1)), R_blk(ctx, p + "ft"))
        no = gd.ns_rows(ctx, db, p + "no.", lambda: {k: (v.reshape(-1) if torch.is_tensor(v) else v)
                                                     for k, v in W()["no"].items()}, (p, "sqo"),
                        gp.gtab.eps_tag["o"], ro["e"] + ft - G.L2E + self.eYv())
        Xt = db.col(p + "Xt", lambda: f32(W()["Xt"]), R_blk(ctx, p + "Xt"), kind=ROW, c=self.lH, shared=True)
        fx = db.col(p + "fx", lambda: f32(W()["fx"].reshape(-1)), R_blk(ctx, p + "fx"))
        sxk = Xt + no["Eh"]
        gd.sr_tuple_rows(ctx, db, p + "sx.", lambda: W()["sx"].reshape(-1), sxk)
        d = db.dom
        d.zero(fx * (1 - fx))
        d.zero(fx * sxk)
        d.lookup(24, sxk)
        db.run()
        self._flag_sum("fx", self.lH)

    def eYv(self):
        return self.gp.M.cal.e[(self.Ly.l, "v", "eY")]

    def _flag_sum(self, name, lh):
        """sum over heads of a per-(t, h) flag is 1 for every token: at a random token point."""
        ctx, p, t = self.gp.ctx, self.p, self.gp.t
        if not ctx.active:
            return
        W = self.getw if ctx.P else None
        rt = ctx.chal(t)
        val = None
        if ctx.P:
            val = np.asarray(ctx.G.mle(f32(W()[name].sum(dim=1)), rt), dtype=np.int64).reshape(-1, 1)
        val = ctx.send_vals(val, (ctx.D, 1))[:, 0]
        if not ctx.P and ctx.F.c(val) != ctx.F.one:        # traced (see the head flags above)
            raise ValueError(f"{name}: one flag per token")
        ctx.claim(p + name, cat(half_pt(ctx.D, lh), rt),
                  {0: (val * pow(1 << lh, P - 2, P)) % P if ctx.P else claim_scaled(ctx, val, pow(1 << lh, P - 2, P))})

    def u_steps(self):
        """c1 = SR(SK, s1), c2 = SR(INk, s2), |P| < 2^19 (P = c1 + c2), U = SatShift(beta (4 v - P), 10)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t, cbw, ld, T, H = gp.t, self.cbw, self.ld, self.T, self.H
        W = self.getw if ctx.P else None
        X = self.extra if ctx.P else None
        db = DB(ctx, p + "u", cbw + t, self.Kw)
        SK = db.col("SK", lambda: self.tw(W()["SK"]), R_virt(ctx, (p, "SK")))
        INk = db.col("INk", lambda: self.tw(W()["INk"]), R_virt(ctx, (p, "INk")))
        v = db.col(p + "yv", lambda: self.tw(W()["yv"]), R_blk(ctx, p + "yv"))
        cc = {n: db.col(p + n, (lambda n=n: self.tw({"c1": X()["c1"], "c2": X()["c2"], "U": W()["U"], "Uo": X()["usat"]["o"],
                                                     "Uwh": X()["usat"]["wh"]}[n])), R_blk(ctx, p + n))
              for n in ("c1", "c2", "U", "Uo", "Uwh")}
        beta = self._th(db, "beta", lambda: W()["beta"])
        cht = torch.arange(T, device="cuda") >> 7
        s1 = {f: db.col(p + "s1." + f, (lambda f=f: self.per_th(sr_pack(X()["s1"])[f].reshape(-1, H)[cht])),
                        self._r_hch(p + "s1." + f), kind=ROW, c=ld) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        s2 = {f: db.col(p + "s2." + f, (lambda f=f: self.per_th(sr_pack(X()["s2"])[f].reshape(T, H))),
                        self.r_th(p + "s2." + f), kind=ROW, c=ld) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        gd.sr_elem(db, SK, cc["c1"], s1)
        gd.sr_elem(db, INk, cc["c2"], s2)
        Pv = cc["c1"] + cc["c2"]
        db.dom.lookup(20, Pv + G.P_B)
        gd.satshift_elem(db, beta * ((1 << G.P_FRAC) * v - Pv), cc["U"], cc["Uo"], cc["Uwh"], 8 + G.P_FRAC,
                         1 << (8 + G.P_FRAC), 0, G.U_B)
        db.run()
        db = DB(ctx, p + "zout", cbw + t, self.Kw)
        SQ = db.col("SQ", lambda: self.tw(W()["SQ"]), R_virt(ctx, (p, "SQ")))
        INq = db.col("INq", lambda: self.tw(W()["INq"]), R_virt(ctx, (p, "INq")))
        c3 = db.col(p + "c3", lambda: self.tw(X()["c3"]), R_blk(ctx, p + "c3"))
        c4 = db.col(p + "c4", lambda: self.tw(X()["c4"]), R_blk(ctx, p + "c4"))
        s3 = {f: db.col(p + "s3." + f, (lambda f=f: self.per_th(sr_pack(X()["s3"])[f].reshape(T, H))),
                        self.r_th(p + "s3." + f), kind=ROW, c=ld) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        s4 = {f: db.col(p + "s4." + f, (lambda f=f: self.per_th(sr_pack(X()["s4"])[f].reshape(T, H))),
                        self.r_th(p + "s4." + f), kind=ROW, c=ld) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        gd.sr_elem(db, SQ, c3, s3)
        gd.sr_elem(db, INq, c4, s4)
        db.run()
        # per (t, h): ft = max(7 + f, eq), the shift tuples
        db = DB(ctx, p + "th.rows", self.lH + t)
        ft = db.col(p + "ft", lambda: f32(W()["ft"].reshape(-1)), R_blk(ctx, p + "ft"))
        fl = db.col(p + "fl", lambda: f32(X()["fl"].reshape(-1)), R_blk(ctx, p + "fl"))
        eqc = db.col(p + "rAq.e", lambda: f32(W()["rAq"]["e"].reshape(-1)), R_blk(ctx, p + "rAq.e"))
        ekc = db.col(p + "rAk.e", lambda: f32(W()["rAk"]["e"].reshape(-1)), R_blk(ctx, p + "rAk.e"))
        fT = db.col("fT", lambda: f32(X()["fT"].reshape(-1)), self._r_fT(p + "fexp"))
        d = db.dom
        d.zero(fl * (1 - fl))
        d.zero(ft - fl * (7 + fT) - (1 - fl) * eqc)
        d.lookup(24, ft - 7 - fT)
        d.lookup(24, ft - eqc)
        gd.sr_tuple_rows(ctx, db, p + "s2.", lambda: X()["s2"].reshape(-1), 13 - ekc)
        gd.sr_tuple_rows(ctx, db, p + "s3.", lambda: X()["s3"].reshape(-1), ft - 7 - fT)
        gd.sr_tuple_rows(ctx, db, p + "s4.", lambda: X()["s4"].reshape(-1), ft - eqc)
        db.run()
        db = DB(ctx, p + "s1.rows", self.lH + self.lch)
        fe = db.col(p + "fexp", lambda: f32(W()["fexp"].reshape(-1)), R_blk(ctx, p + "fexp"))
        gd.sr_tuple_rows(ctx, db, p + "s1.", lambda: X()["s1"].reshape(-1), 6 - fe)
        db.run()

    def _r_hch(self, name):
        """A per-(t, h) column that only depends on (h, chunk): claim the (h, ch) tensor."""
        ctx, hb = self.gp.ctx, self.cbw - self.ld

        def f(pt, vals):
            hl, tt = pt[:, :hb], pt[:, hb:]
            for b in range(vals.shape[1]):
                ctx.claim(name, cat(hl, const_pt(ctx.D, bits_of(b, self.lH - hb)), tt[:, 7:]), {0: vals[:, b]})
        return f

    def _r_fT(self, name):
        """fT(h, t) = fexp(h, chunk(t)) over (h, t)."""
        ctx = self.gp.ctx

        def f(pt, vals):
            ctx.claim(name, cat(pt[:, :self.lH], pt[:, self.lH + 7:]), {0: vals[:, 0]})
        return f

    def a_steps(self):
        """Score rows: A = Acr + Asm (virtual), Requant8 per (t, h) over the chunk's 128 keys."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        t = gp.t
        W = self.getw if ctx.P else None
        hT = self.lH + t
        sh = lambda X: f32(X.permute(0, 2, 1, 3).reshape(-1))              # (nch, h, t, s) -> [ch][t][h][s]
        db = DB(ctx, p + "A", 7 + hT, 1)
        for side in ("q", "k"):
            acr = db.col("Acr" + side, (lambda side=side: sh(W()["Acr_" + side])), R_virt(ctx, (p, "Acr" + side)))
            asm = db.col("Asm" + side, (lambda side=side: sh(W()["Asm_" + side])), R_virt(ctx, (p, "Asm" + side)))
            a = db.col(p + "A" + side, (lambda side=side: f32(W()["rA" + side]["q"].reshape(-1))), R_blk(ctx, p + "A" + side))
            e = db.col(p + f"rA{side}.e", (lambda side=side: f32(W()["rA" + side]["e"].reshape(-1))),
                       R_blk(ctx, p + f"rA{side}.e"), kind=ROW, c=7)
            s_ = db.col(p + f"rA{side}.s", (lambda side=side: f32(W()["rA" + side]["s"].reshape(-1))),
                        R_blk(ctx, p + f"rA{side}.s"), kind=ROW, c=7)
            gd.rq_elem(db, acr + asm, a, e, s_)
        db.run()
        db = DB(ctx, p + "A.rows", hT)
        for side in ("q", "k"):
            gd.rq_rows(ctx, db, p + f"rA{side}.", (lambda side=side: {k: (v.reshape(-1) if torch.is_tensor(v) and v.dim() == 2
                                                                          else ([b.reshape(-1) for b in v] if k == "jb" else v))
                                                                      for k, v in W()["rA" + side].items()}),
                       1, 7, (p, "aselA" + side))
        db.run()

    # ---- sub-chunk domains over (c, h, J): 8 positions as columns
    def _pos_route(self, name, i):
        """Column of position i (in its sub-chunk) of a (T x w) tensor, over (c, h, J)."""
        ld, lH = self.ld, self.lH

        def f(pt, vals):
            rc, rh, rJ = pt[:, :ld], pt[:, ld:ld + lH], pt[:, ld + lH:]
            self.claim_nat(name, rc, rh, cat(const_pt(self.gp.ctx.D, bits_of(i, 3)), rJ), vals[:, 0])
        return f

    def _pos_data(self, X, i):
        """(T, H, D) -> position i of every sub-chunk, laid out [J][h][c]."""
        return f32(X.reshape(self.NJ, 8, self.H, self.D)[:, i].reshape(-1))

    LB = 8          # lookups per batched domain (uniform structures share one compiled kernel)

    def sub_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        W = self.getw if ctx.P else None
        n = self.ld + self.lH + gp.t - 3
        nx = 2 * G.QD_X + 1
        qd = lambda d, Dl, x, y: d.lookup(gt.QD, (Dl + G.QD_D) * nx + x + G.QD_X, Dl, x, y)

        def col(db, nm, key, i, tag=""):
            return db.col(f"{nm}{i}{tag}", (lambda key=key, i=i: self._pos_data(W()[key], i)), self._pos_route(p + nm, i))
        # cumulative log-decay within the sub-chunk
        db = DB(ctx, p + "sub", n, 1)
        lam = [col(db, "lam", "lam", i) for i in range(8)]
        lc = [col(db, "lc", "lc", i) for i in range(8)]
        db.dom.zero(lc[0] - lam[0])
        for i in range(1, 8):
            db.dom.zero(lc[i] - lc[i - 1] - lam[i])
        db.run()
        # every tau_qd lookup: (Delta = lc_a - lc_b or lc_a, x at position a, output)
        items = []
        for i in range(8):
            items.append(("qt", "qh", i, None, i))         # q~_i = QD(lc_i, q_i)
            items.append(("kq", "kh", i, None, i))
            items.append(("kt", "kh", 7, i, i))            # k~_i = QD(lc_7 - lc_i, k_i)
        for nm, src, ok in (("XQ", "qh", lambda a, b: b <= a), ("XK", "kh", lambda a, b: b < a)):
            for a in range(8):
                for b in range(8):
                    if ok(a, b):
                        items.append((nm, src, a, b, (a, b)))
        for k0 in range(0, len(items), self.LB):
            db = DB(ctx, p + f"qd{k0 // self.LB}", n, 1)
            for j, (out, src, a, b, pos) in enumerate(items[k0:k0 + self.LB]):
                la = col(db, "lc", "lc", a, f"_{j}a")
                lb = col(db, "lc", "lc", b, f"_{j}b") if b is not None else 0
                xpos = pos if not isinstance(pos, tuple) else pos[0]
                if out in ("XQ", "XK"):
                    y = db.col(f"y{j}", (lambda out=out, a=a, b=b: f32(W()[out][:, a, b].reshape(-1))),
                               R_blk(ctx, p + out, bmap=lambda _, out=out, a=a, b=b: self.xidx[out][(a, b)]))
                    x = col(db, src, src, a, f"_{j}x")
                else:
                    y = col(db, out, out, pos, f"_{j}y")
                    x = col(db, src, src, xpos, f"_{j}x")
                qd(db.dom, la - lb, x, y)
            db.run()

    def chunk_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        W = self.getw if ctx.P else None
        D_ = ctx.D
        n = self.ld + self.lH + self.lch
        if n < 2:
            raise ValueError("KDA proof needs at least 4 (head, channel, chunk) cells")
        J = lambda X, j: f32(X.reshape(self.nch, 16, self.H, self.D)[:, j].reshape(-1))   # (NJ, H, D) -> [ch][h][c]

        def r_S(j):
            def f(pt, vals):
                rc, rh, rch = pt[:, :self.ld], pt[:, self.ld:self.ld + self.lH], pt[:, self.ld + self.lH:]
                self.claim_nat(p + "lc", rc, rh, cat(const_pt(D_, [1, 1, 1] + bits_of(j, 4)), rch), vals[:, 0])
            return f

        def r_J(name, j):
            def f(pt, vals):
                ctx.claim(name, cat(pt[:, :self.ld + self.lH], const_pt(D_, bits_of(j, 4)), pt[:, self.ld + self.lH:]),
                          {0: vals[:, 0]})
            return f
        Sd = lambda j: (lambda: f32(W()["lc"].reshape(self.nch, 16, 8, self.H, self.D)[:, j, 7].reshape(-1)))
        Sc = lambda db, j, tag="": db.col(f"S{j}{tag}", Sd(j), r_S(j))
        Pc = lambda db, j, tag="": db.col(f"Pj{j}{tag}", (lambda j=j: J(W()["Pj"], j)), r_J(p + "Pj", j))
        # prefix sums of the sub-chunk totals
        db = DB(ctx, p + "chunk", n, 1)
        S = [Sc(db, j) for j in range(16)]
        Pj = [Pc(db, j) for j in range(16)]
        db.dom.zero(Pj[0])
        for j in range(1, 16):
            db.dom.zero(Pj[j] - Pj[j - 1] - S[j - 1])
        db.run()
        # every tau_dec lookup: (A, B, C) with Delta = A - B - C (C, B possibly absent), output
        items = []
        for j in range(16):
            items.append(("d0", j, [("P", j)], None))                       # d0_j = dec(Pj_j)
            items.append(("de", j, [("P", 15), ("S", 15)], [("P", j), ("S", j)]))   # Ptot - Pj - S
        items.append(("d1", 0, [("P", 15), ("S", 15)], None))
        for j in range(1, 16):
            for b in range(j):
                items.append(("G", (j, b), [("P", j)], [("P", b), ("S", b)]))
        for k0 in range(0, len(items), self.LB):
            db = DB(ctx, p + f"dec{k0 // self.LB}", n, 1)
            for i, (out, idx, plus, minus) in enumerate(items[k0:k0 + self.LB]):
                term = lambda tl, tag: sum(((Pc(db, jj, tag) if k == "P" else Sc(db, jj, tag)) for k, jj in tl), Poly.const(0))
                Dl = term(plus, f"_{i}p") - (term(minus, f"_{i}m") if minus else 0)
                if out == "d1":
                    y = db.col(f"y{i}", lambda: f32(W()["d1"].reshape(-1)), R_blk(ctx, p + "d1"))
                elif out == "G":
                    jj, bb = idx
                    y = db.col(f"y{i}", (lambda jj=jj, bb=bb: f32(W()["Gm"][:, jj, bb].reshape(-1))),
                               R_blk(ctx, p + "Gm", bmap=lambda _, jj=jj, bb=bb: 16 * jj + bb))
                else:
                    y = db.col(f"y{i}", (lambda out=out, idx=idx: J(W()[out], idx)), r_J(p + out, idx))
                db.dom.lookup(gt.DEC, -Dl, y)
            db.run()

    # ---- versions over (i, c, h, J): q^(b), k^(b) for b < j(t); state-side q0, k0; kend
    def ver_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        W = self.getw if ctx.P else None
        D_ = ctx.D
        ld, lH, t = self.ld, self.lH, gp.t
        n = 3 + ld + lH + t - 3
        nx = 2 * G.QD_X + 1
        perm_d = lambda X: f32(X.reshape(self.NJ, 8, self.H, self.D).permute(0, 2, 3, 1).reshape(-1))   # [J][h][c][i]
        order = lambda pt: (pt[:, 3:3 + ld], pt[:, 3 + ld:3 + ld + lH], cat(pt[:, :3], pt[:, 3 + ld + lH:]))
        jbits = (torch.arange(self.NJ, device="cuda") & 15)

        def mul8(d, g, x, y, m=None):
            if m is None:
                d.lookup(gt.MUL8, g * nx + x + G.QD_X, g, x, y)
            else:
                d.lookup(gt.MUL8, m * (g * nx + x + G.QD_X) + (1 - m) * G.QD_X, m * g, m * x, y)

        def src(db, nm, tag):
            return db.col(p + nm + "v" + tag, (lambda nm=nm: perm_d(W()[nm])), self.r_nat(p + nm, order))

        def rowJ(db, key, tag):
            return db.col(key + "r" + tag, lambda: f32(W()[key].reshape(-1)),
                          lambda pt, vals: ctx.claim(p + key, pt, {0: vals[:, 0]}), kind=ROW, c=3)
        db = DB(ctx, p + "ver0", n, 1)
        mul8(db.dom, rowJ(db, "d0", "a"), src(db, "qt", "a"), src(db, "q0", "a"))
        mul8(db.dom, rowJ(db, "d0", "b"), src(db, "kq", "b"), src(db, "k0", "b"))
        mul8(db.dom, rowJ(db, "de", "c"), src(db, "kt", "c"), src(db, "kend", "c"))
        db.run()
        # versions: one column per (sub-chunk j, earlier b) and kind, over (i, c, h, ch)
        nv = 3 + ld + lH + self.lch
        pv = lambda X: f32(X.permute(0, 2, 3, 1).reshape(-1))                # (ch, i, h, c) -> [ch][h][c][i]
        orderv = lambda j: (lambda pt: (pt[:, 3:3 + ld], pt[:, 3 + ld:3 + ld + lH],
                                        cat(pt[:, :3], const_pt(D_, bits_of(j, 4)), pt[:, 3 + ld + lH:])))
        items = [(nm, s_, j, b) for j, b in self.vpairs for nm, s_ in (("QV", "qt"), ("KV", "kq"))]
        for k0 in range(0, len(items), self.LB):
            db = DB(ctx, p + f"ver{1 + k0 // self.LB}", nv, 1)
            for i, (nm, s_, j, b) in enumerate(items[k0:k0 + self.LB]):
                Gb = db.col(f"G{i}", (lambda j=j, b=b: f32(W()["Gm"][:, j, b].reshape(-1))),
                            (lambda pt, vals, j=j, b=b: ctx.claim(p + "Gm", pt, {16 * j + b: vals[:, 0]})), kind=ROW, c=3)
                x = db.col(f"x{i}", (lambda s_=s_, j=j: pv(hslice(W(), s_, lambda X: X.reshape(self.nch, 16, 8, self.H, self.D)[:, j]))),
                           self.r_nat(p + s_, orderv(j)))
                v = db.col(f"v{i}", (lambda nm=nm, j=j, b=b: pv(hslice(W(), nm, lambda X: X.reshape(self.nch, 16, 8, 16, self.H, self.D)[:, j, :, b]))),
                           (lambda pt, vals, nm=nm, j=j, b=b: ctx.claim(p + nm, cat(pt[:, 3:3 + ld + lH], pt[:, :3], pt[:, 3 + ld + lH:]),
                                                                        {self.vidx[(j, b)]: vals[:, 0]})))
                mul8(db.dom, Gb, x, v)
            db.run()

    # ---- state: H_out = MulRound(H_in, d1, 13) + SR(KV, 7); Hq = Requant(H_in) per (chunk, head)
    def st_steps(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        W = self.getw if ctx.P else None
        X = self.extra if ctx.P else None
        ld, lH = self.ld, self.lH
        n = 2 * ld + lH + self.lch
        fl = lambda X_: f32(X_.reshape(-1))
        db = DB(ctx, p + "st", n, 1)
        KV = db.col("KV", lambda: self._kv(), R_virt(ctx, (p, "KV")))
        c = {nm: db.col(p + nm, (lambda nm=nm: fl({"Hin": W()["Hin"], "Hout": W()["Hout"], "Hq": W()["Hq"],
                                                    "Hxh": X()["Hxh"], "Ht": X()["Ht"], "Hc": X()["Hc"]}[nm])),
                        R_blk(ctx, p + nm)) for nm in ("Hin", "Hout", "Hq", "Hxh", "Ht", "Hc")}
        d1 = db.col(p + "d1", lambda: fl(W()["d1"]), R_blk(ctx, p + "d1"), kind=ROW, c=ld)
        eH = db.col(p + "rH.e", lambda: fl(X()["rH"]["e"]), R_blk(ctx, p + "rH.e"), kind=ROW, c=2 * ld)
        sH = db.col(p + "rH.s", lambda: fl(X()["rH"]["s"]), R_blk(ctx, p + "rH.s"), kind=ROW, c=2 * ld)
        d = db.dom
        xl = c["Hin"] - (1 << 12) * c["Hxh"]
        d.lookup(12, xl)
        d.lookup(12, c["Hxh"] + (1 << 11))
        d.lookup(12, xl * d1 - (1 << 12) * c["Ht"])
        d.lookup(14, c["Ht"])
        d.lookup(1, c["Hxh"] * d1 + c["Ht"] + 1 - 2 * c["Hc"])
        d.lookup(24, c["Hc"] + (1 << 23))
        kvr = c["Hout"] - c["Hc"]
        d.lookup(7, KV + 64 - 128 * kvr)
        d.lookup(23, kvr + (1 << 22))
        gd.rq_elem(db, c["Hin"], c["Hq"], eH, sH, G.H_B)
        db.run()
        db = DB(ctx, p + "st.rows", lH + self.lch)
        rH = gd.rq_rows(ctx, db, p + "rH.", lambda: {k: (v.reshape(-1) if torch.is_tensor(v) and v.dim() == 2 else
                                                        ([b.reshape(-1) for b in v] if k == "jb" else v))
                                                    for k, v in X()["rH"].items()}, 1, 2 * ld, (p, "aselH"), 0, RH_EMAX, G.H_B)
        fe = db.col(p + "fexp", lambda: f32(W()["fexp"].reshape(-1)), R_blk(ctx, p + "fexp"))
        db.dom.zero(fe - rH["e"])
        db.run()

    def _kv(self):
        w = self.getw()
        kend = w["kend"].reshape(self.nch, 128, self.H, self.D)
        U = w["U"].reshape(self.nch, 128, self.H, self.D)
        return f32(G.ieinsum("cshd,cshj->chdj", kend, U).reshape(-1))      # [ch][h][c][jv]

    # ---- inputs
    def in_steps(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, T, cbw, ld, lH = gp.t, self.T, self.cbw, self.ld, self.lH
        W = self.getw if ctx.P else None
        HW = self.hc.getw if ctx.P else None
        X = self.extra if ctx.P else None
        cal, l = gp.M.cal, Ly.l
        w_ = self.w
        hEh = lambda db, c: db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"),
                                   kind=ROW, c=c, shared=True)
        hpEh = lambda db, c: db.col(self.hc.p + "n2.pEh", lambda: f32(HW()["n2"]["pEh"]), R_blk(ctx, self.hc.p + "n2.pEh"),
                                    kind=ROW, c=c, shared=True)

        def colpub(db, name, vec, c):
            K = vec.numel() >> c
            v = vec.to(torch.int64)

            def fn(pt):
                Xr = v.reshape(K, -1)
                return np.stack([mle_host(ctx, Xr[k], pt) for k in range(K)], axis=1)
            return db.col(name, lambda: f32(v), R_pub(ctx, fn), kind=COL, c=c)
        # ---- conv inputs (SatShift 12-bit), kappa' = SR(kappa, 4), y = SiLU16(kappa'); for q, k, v
        for i, nm in enumerate("qkv"):
            cols = slice(i * w_, (i + 1) * w_)
            Wc, ex = Ly.conv[i]
            eK, eY = cal.e[(l, nm, "eK")], cal.e[(l, nm, "eY")]
            db = DB(ctx, p + "x" + nm, cbw + t, self.Kw)
            acc = db.col("acc" + nm, (lambda cols=cols: self.tw(W()["acc"][:, cols])), R_virt(ctx, (p, "ina" + nm)))
            x, xo, xwh = (db.col(p + "x" + nm + f, (lambda nm=nm, k=k: self.tw(W()["x" + nm][k])), R_blk(ctx, p + "x" + nm + f))
                          for f, k in (("", "q"), ("o", "o"), ("wh", "wh")))
            kap = db.col("kap" + nm, (lambda nm=nm: self.tw(W()["kap" + nm])), R_virt(ctx, (p, "kap" + nm)))
            kp = db.col(p + "kp" + nm, (lambda nm=nm: self.tw(W()["kp" + nm])), R_blk(ctx, p + "kp" + nm))
            y = db.col(p + "y" + nm, (lambda nm=nm: self.tw(W()["y" + nm])), R_blk(ctx, p + "y" + nm))
            kc = (ex - Ly.eWin[cols]).to(torch.int64)
            kcc = colpub(db, "kc" + nm, rm(kc.unsqueeze(0), cbw), cbw)
            pkc = colpub(db, "pk" + nm, rm(p2_dev(kc).unsqueeze(0), cbw), cbw)
            gd.satshift_elem(db, acc, x, xo, xwh, kcc + hEh(db, cbw), pkc * hpEh(db, cbw), 0, G.KX_B)
            db.dom.lookup(G.KAP_SH, kap + (1 << (G.KAP_SH - 1)) - (1 << G.KAP_SH) * kp)
            db.dom.lookup(gp.gtab.silu_tag[(eK + G.KAP_SH, eY)], kp + (1 << 16), y)
            db.run()
        # ---- q, k: Requant (12-bit) per (t, h), unit vectors (no saturation: |.| < 181.5)
        db = DB(ctx, p + "qk", cbw + t, self.Kw)
        for nm in "qk":
            y = db.col(p + "y" + nm + ".u", (lambda nm=nm: self.tw(W()["y" + nm])), R_blk(ctx, p + "y" + nm))
            q8 = db.col(p + nm + "8", (lambda nm=nm: self.tw(W()["r" + nm]["q"])), R_blk(ctx, p + nm + "8"))
            qh = db.col(p + nm + "h", (lambda nm=nm: self.tw(W()[nm + "h"])), R_blk(ctx, p + nm + "h"))
            e = self._th(db, f"r{nm}.e", (lambda nm=nm: W()["r" + nm]["e"]))
            s_ = self._th(db, f"r{nm}.s", (lambda nm=nm: W()["r" + nm]["s"]))
            mu = self._th(db, f"nu{nm}.mu", (lambda nm=nm: W()["nu" + nm]["mu"]))
            sr = {f: db.col(p + f"s{nm}." + f, (lambda f=f, nm=nm: self.per_th(sr_pack(W()["nu" + nm]["k"])[f].reshape(T, self.H))),
                            self.r_th(p + f"s{nm}." + f), kind=ROW, c=ld) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
            gd.rq_elem(db, y, q8, e, s_, G.QK_PRE)
            gd.sr_elem(db, q8 * mu, qh, sr)
        db.run()
        db = DB(ctx, p + "qk.rows", lH + t)
        for nm in "qk":
            flat = lambda d_: {k: (v.reshape(-1) if torch.is_tensor(v) and v.dim() == 2 else
                                   ([b.reshape(-1) for b in v] if k == "jb" else v)) for k, v in d_.items()}
            r = gd.rq_rows(ctx, db, p + f"r{nm}.", (lambda nm=nm: flat(W()["r" + nm])), 1, ld, (p, "asel" + nm), 0, 17, G.QK_PRE)
            nu = gd.nu_rows(ctx, db, p + f"nu{nm}.", (lambda nm=nm: flat(W()["nu" + nm])), (p, "sq" + nm),
                            gp.gtab.eps_tag["qk"], r["e"] + cal.e[(l, nm, "eY")], gt.UNIT181, G.QK_MB, 0)
            gd.sr_tuple_rows(ctx, db, p + f"s{nm}.", (lambda nm=nm: W()["nu" + nm]["k"].reshape(-1)), nu["k"])
        db.run()
        # ---- decay / gate: aligned rank-128 inputs, Requant8, then (T x w) logits and tables
        o0, ob, og = 3 * w_, 3 * w_ + self.D, 3 * w_ + self.D + self.H
        for nm, off, sh_key, r_key in (("fa", o0, "fsh", "rfa"), ("ga", og, "gsh", "rga")):
            db = DB(ctx, p + nm, ld + t, 1)
            acc = db.col("acc" + nm, (lambda off=off: rm(W()["acc"][:, off:off + self.D], ld)), R_virt(ctx, (p, "ina" + nm)))
            x = db.col(p + nm, (lambda nm=nm: rm(W()[nm], ld)), R_blk(ctx, p + nm))
            q = db.col(p + "q" + nm, (lambda r_key=r_key: rm(W()[r_key]["q"], ld)), R_blk(ctx, p + "q" + nm))
            shv = ((int(Ly.eWin[off:off + self.D].max()) - Ly.eWin[off:off + self.D]).to(torch.int64))
            sr = gd.sr_pub_cols(ctx, db, "al" + nm, shv, ld)
            gd.sr_elem(db, acc, x, sr)
            e = db.col(p + r_key + ".e", (lambda r_key=r_key: f32(W()[r_key]["e"])), R_blk(ctx, p + r_key + ".e"), kind=ROW, c=ld)
            s_ = db.col(p + r_key + ".s", (lambda r_key=r_key: f32(W()[r_key]["s"])), R_blk(ctx, p + r_key + ".s"), kind=ROW, c=ld)
            gd.rq_elem(db, x, q, e, s_)
            db.run()
        db = DB(ctx, p + "fg.rows", t)
        Eh = db.col(self.hc.p + "n2.Eh", lambda: f32(HW()["n2"]["Eh"]), R_blk(ctx, self.hc.p + "n2.Eh"))
        for r_key, pr in (("rfa", "pzr"), ("rga", "pgr")):
            r = gd.rq_rows(ctx, db, p + r_key + ".", (lambda r_key=r_key: W()[r_key]), 1, ld, (p, "asel" + r_key))
            pz = db.col(p + pr, (lambda r_key=r_key: f32(mdl_p2t(HW()["n2"]["Eh"] - W()[r_key]["e"]))), R_blk(ctx, p + pr))
            db.dom.lookup(tb.POW, Eh - r["e"] + tb.POW_OFF, pz)
            # the decay / gate logit's shift k = kc + (Eh - e): its row part is at most KZ_ROW_MAX, and the
            # public kc at most kz_kmax - KZ_ROW_MAX (checked below), so k <= kz_kmax (wrap-free)
            db.dom.lookup(5, G.KZ_ROW_MAX - (Eh - r["e"]))
        db.run()
        # logits z (decay) and zg (gate) over (T x w); beta over (T x H)
        for nm, acck, tab, rowk, pr, mx, Wn, bias in (
                ("z", "accf", gt.LAM, "rfa", "pzr", W_dummy(), "eWfb", True),
                ("zg", "accg", gt.SIG13, "rga", "pgr", None, "eWgb", False)):
            m_ = int(Ly.eWin[(o0 if nm == "z" else og):(o0 if nm == "z" else og) + self.D].max())
            db = DB(ctx, p + nm, cbw + t, self.Kw)
            acc = db.col(acck, (lambda acck=acck: self.tw(W()[acck])), R_virt(ctx, (p, acck)))
            q, o, wh = (db.col(p + nm + f, (lambda nm=nm, k=k: self.tw(W()[nm][k])), R_blk(ctx, p + nm + f))
                        for f, k in (("", "q"), ("o", "o"), ("wh", "wh")))
            outn = "lam" if nm == "z" else "sg"
            out = db.col(p + outn, (lambda outn=outn: self.tw(W()[outn])), R_blk(ctx, p + outn))
            kc = (-G.HC_E - getattr(Ly, Wn) - m_).to(torch.int64)
            if int(kc.max()) > G.kz_kmax(int(W_bias(Ly).abs().max()) if bias else 0) - G.KZ_ROW_MAX:
                raise ValueError(f"KDA logit {nm}: public shift beyond its wrap-free cap")
            kcc = colpub(db, nm + "kc", rm(kc.unsqueeze(0), cbw), cbw)
            pkc = colpub(db, nm + "pk", rm(p2_dev(kc).unsqueeze(0), cbw), cbw)
            prow = db.col(p + pr, (lambda pr=pr, rowk=rowk: f32(mdl_p2t(HW()["n2"]["Eh"] - W()[rowk]["e"]))),
                          R_blk(ctx, p + pr), kind=ROW, c=cbw, shared=True)
            erow = db.col(p + rowk + ".e", (lambda rowk=rowk: f32(W()[rowk]["e"])), R_blk(ctx, p + rowk + ".e"),
                          kind=ROW, c=cbw, shared=True)
            bi = colpub(db, "bz", rm(W_bias(Ly).unsqueeze(0), cbw), cbw) if bias else 0
            gd.satshift_elem(db, acc, q, o, wh, kcc + hEh(db, cbw) - erow, pkc * prow, bi, G.KZ_B)
            db.dom.lookup(tab, q + G.KZ_B, out)
            db.run()
        db = DB(ctx, p + "zb", lH + t, 1)
        acc = db.col("accb", lambda: f32(W()["accb"].reshape(-1)), R_virt(ctx, (p, "inab")))
        q, o, wh = (db.col(p + "zb" + f, (lambda k=k: f32(W()["zb"][k].reshape(-1))), R_blk(ctx, p + "zb" + f))
                    for f, k in (("", "q"), ("o", "o"), ("wh", "wh")))
        beta = db.col(p + "beta", lambda: f32(W()["beta"].reshape(-1)), R_blk(ctx, p + "beta"))
        kc = (-G.HC_E - Ly.eWin[ob:ob + self.H]).to(torch.int64)
        kcc = colpub(db, "bkc", kc, lH)
        pkc = colpub(db, "bpk", p2_dev(kc), lH)
        gd.satshift_elem(db, acc, q, o, wh, kcc + hEh(db, lH), pkc * hpEh(db, lH), 0, G.KZ_B)
        db.dom.lookup(gt.SIG8, q + G.KZ_B, beta)
        db.run()


def W_dummy():
    return None


def W_bias(Ly):
    return torch.round(Ly.dt * (1 << G.HC_E)).to(torch.int64)


class _KDAReduce:
    def _nat_route(self, name, cb_bits):
        """Gather column route: rho = (c (cb_bits = ld), h, t) natural -> claim_nat."""
        ld, lH = self.ld, self.lH

        def f(rho, vals):
            self.claim_nat(name, rho[:, :ld], rho[:, ld:ld + lH], rho[:, ld + lH:], vals[:, 0])
        return f

    def reductions(self):
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        t, T, cb, Kd, ld, lH, cbw = gp.t, self.T, gp.cb, gp.Kd, self.ld, self.lH, self.cbw
        P_ = ctx.P
        W = self.getw if P_ else None
        X = self.extra if P_ else None
        HW = self.hc.getw if P_ else None
        F, Gx, D_ = ctx.F, ctx.G, ctx.D
        mats = self.wmats() if P_ else {}
        hT = lH + t
        nat = lambda X_: f32(X_.reshape(-1))
        # ---- Requant / norm gathers
        rows_hT = lambda d_: (lambda: [b.reshape(-1) for b in d_()["jb"]])
        specs = [
            ("aselm", None, b"kda-gm", t, self.Kw, cbw, [(p + "wv", lambda: self.tw(W()["wv"]), R_blk(ctx, p + "wv"))],
             lambda c: c[0], None, p + "rm.jb", lambda: W()["rmo"]["jb"]),
            ("aselo", "sqo", b"kda-go", hT, 1, ld,
             [(p + "c3", lambda: nat(X()["c3"]), self._nat_route(p + "c3", ld)),
              (p + "c4", lambda: nat(X()["c4"]), self._nat_route(p + "c4", ld)),
              (p + "qo", lambda: nat(W()["ro"]["q"]), self._nat_route(p + "qo", ld))],
             lambda c: c[0] + c[1], 2, p + "ro.jb", rows_hT(lambda: W()["ro"])),
            ("aselq", "sqq", b"kda-gq", hT, 1, ld,
             [(p + "yq", lambda: nat(W()["yq"]), self._nat_route(p + "yq", ld)),
              (p + "q8", lambda: nat(W()["rq"]["q"]), self._nat_route(p + "q8", ld))],
             lambda c: c[0], 1, p + "rq.jb", rows_hT(lambda: W()["rq"])),
            ("aselk", "sqk", b"kda-gk", hT, 1, ld,
             [(p + "yk", lambda: nat(W()["yk"]), self._nat_route(p + "yk", ld)),
              (p + "k8", lambda: nat(W()["rk"]["q"]), self._nat_route(p + "k8", ld))],
             lambda c: c[0], 1, p + "rk.jb", rows_hT(lambda: W()["rk"])),
            ("aselrfa", None, b"kda-gfa", t, 1, ld, [(p + "fa", lambda: rm(W()["fa"], ld), R_blk(ctx, p + "fa"))],
             lambda c: c[0], None, p + "rfa.jb", lambda: W()["rfa"]["jb"]),
            ("aselrga", None, b"kda-gga", t, 1, ld, [(p + "ga", lambda: rm(W()["ga"], ld), R_blk(ctx, p + "ga"))],
             lambda c: c[0], None, p + "rga.jb", lambda: W()["rga"]["jb"]),
            ("aselH", None, b"kda-gH", lH + self.lch, 1, 2 * ld, [(p + "Hin", lambda: nat(W()["Hin"]), R_blk(ctx, p + "Hin"))],
             lambda c: c[0], None, p + "rH.jb", rows_hT(lambda: X()["rH"]))]
        for side in ("q", "k"):
            sh = lambda X_: f32(X_.permute(0, 2, 1, 3).reshape(-1))
            specs.append(("aselA" + side, None, b"kda-gA" + side.encode(), hT, 1, 7,
                          [("Acr" + side, (lambda side=side: sh(W()["Acr_" + side])), R_virt(ctx, (p, "Acr" + side))),
                           ("Asm" + side, (lambda side=side: sh(W()["Asm_" + side])), R_virt(ctx, (p, "Asm" + side)))],
                          lambda c: c[0] + c[1], None, p + f"rA{side}.jb", rows_hT(lambda side=side: W()["rA" + side])))
        for akey, skey, lab, nrows, K, cbx, cols, h, qi, jbn, gb in specs:
            (pa, va), = ctx.take((p, akey))
            sq = None
            if skey is not None:
                (ps, vs), = ctx.take((p, skey))
                sq = vs[:, 0]
            gather_rowsum(ctx, lab, nrows, pa, K, cbx, cols, h, qi, va[:, 0], sq, jbn, gb)
        # ---- state chain: H_in(ch) = H_out(ch - 1), H_in(0) = 0, at a random point
        self.chain()
        # ---- matmuls
        A_hc = (lambda: rm(HW()["n2"]["qp"], cb)) if P_ else None
        for key, Wn, cbo, Kout, A_name, A_fn, Kin, cbi in (
                ("inaq", "Wq", cbw, self.Kw, self.hc.p + "qp2", A_hc, Kd, cb),
                ("inak", "Wk", cbw, self.Kw, self.hc.p + "qp2", A_hc, Kd, cb),
                ("inav", "Wv", cbw, self.Kw, self.hc.p + "qp2", A_hc, Kd, cb),
                ("inafa", "Wfa", ld, 1, self.hc.p + "qp2", A_hc, Kd, cb),
                ("inaga", "Wga", ld, 1, self.hc.p + "qp2", A_hc, Kd, cb),
                ("inab", "Wb", lH, 1, self.hc.p + "qp2", A_hc, Kd, cb),
                ("accf", "Wfb", cbw, self.Kw, p + "qfa", lambda: rm(W()["rfa"]["q"], ld), 1, ld),
                ("accg", "Wgb", cbw, self.Kw, p + "qga", lambda: rm(W()["rga"]["q"], ld), 1, ld),
                ("acco", "Wo", cb, Kd, p + "qm", lambda: self.tw(W()["rmo"]["q"]), self.Kw, cbw)):
            cl = []
            for pt, vals in ctx.take((p, key)):
                if key == "inab":                                   # (T x H) domain: one block, H columns
                    cl.append((pt[:, :lH], pt[:, lH:], vals[:, 0]))
                    continue
                po, v = combine_blocks(ctx, pt[:, :cbo], vals, nbits(Kout))
                cl.append((po, pt[:, cbo:], v))
            matmul(ctx, b"kda-" + key.encode(), A_name, A_fn if P_ else None, Kin, T, p + Wn, mats.get(Wn), Kout, cbi, cl,
                   cbo=cbo)
        # ---- causal convolutions
        for i, nm in enumerate("qkv"):
            for pt, vals in ctx.take((p, "kap" + nm)):
                self.conv(i, nm, pt, vals)
        # ---- scores, state products
        for side, VK, XN, KN in (("q", "QV", "XQ", "kh"), ("k", "KV", "XK", "kh")):
            for pt, vals in ctx.take((p, "Acr" + side)):
                self.cross(VK, pt, vals[:, 0])
            for pt, vals in ctx.take((p, "Asm" + side)):
                self.same(XN, pt, vals[:, 0], side)
        for key, src in (("SQ", "q0"), ("SK", "k0")):
            for pt, vals in ctx.take((p, key)):
                self.state_mm(src, pt, vals)
        for key, src in (("INq", "Aq"), ("INk", "Ak")):
            for pt, vals in ctx.take((p, key)):
                self.attn_mm(src, pt, vals)
        for pt, vals in ctx.take((p, "KV")):
            self.kv_mm(pt, vals[:, 0])

    # ------------------------------------------------------------ pieces
    def _tw_point(self, pt, vals, cbo=None):
        """A (T x w) domain claim (per block) -> natural (rjv/rc (ld), rh (lH), rt) and value."""
        ctx = self.gp.ctx
        cbo = self.cbw if cbo is None else cbo
        tau = ctx.chal(nbits(self.Kw)) if self.Kw > 1 else np.zeros((ctx.D, 0), dtype=np.int64)
        v = ctx.blockcomb(tau, vals)
        rcol = cat(pt[:, :cbo], tau)
        return rcol[:, :self.ld], rcol[:, self.ld:], pt[:, cbo:], v

    def chain(self):
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        F, Gx, D_ = ctx.F, ctx.G, ctx.D
        W = self.getw if ctx.P else None
        n_in = 2 * self.ld + self.lH
        r = ctx.chal(n_in + self.lch)
        val = None
        if ctx.P:
            val = np.asarray(Gx.mle(f32(W()["Hin"].reshape(-1)), r), dtype=np.int64).reshape(-1, 1)
        val = ctx.send_vals(val, (D_, 1))[:, 0]
        ctx.claim(p + "Hin", r, {0: val})
        rin, rch = r[:, :n_in], r[:, n_in:]
        if self.lch == 0:
            # traced: a plain copy compared with F.zero would record nothing, and layer 1 would not constrain the
            # initial state's claim
            if (not ctx.P and F.c(val) != F.zero) or (ctx.P and tuple(int(x) for x in val % P) != F.zero):
                raise ValueError("initial state")
            return

        def tabs():
            e = Gx.to_host(Gx.eq_table(rch))                               # (D, nch)
            succ = np.zeros((D_, self.nch), dtype=np.int64)
            succ[:, :-1] = e[:, 1:]
            succ[:, self.ncs - 1::self.ncs] = 0                           # no link across a sequence boundary
            Hf = fold_last(Gx, W()["Hout"].reshape(self.nch, -1), rin)      # (D, nch)
            return [Tab(torch.from_numpy((succ % P).astype(np.int32)).cuda(), FULL), Tab(Hf, FULL)]
        rho, fin = prod_sc(ctx, b"kda-chain", self.lch, tabs, 2, val)
        if not ctx.P:
            if F.c(shift_seq_mle(D_, rch, rho, 1, self.lch, self.lcs)) != F.c(fin[0][:, 0]):
                raise ValueError("state chain successor table")
        ctx.claim(p + "Hout", cat(rin, rho), {0: fin[1][:, 0]})

    def conv(self, i, nm, pt, vals):
        """kappa(col, t) = sum_j Wc[j, col] x^(col, t - 3 + j) at a (T x w) point."""
        gp, p, ctx, Ly = self.gp, self.p, self.gp.ctx, self.Ly
        F, Gx, D_ = ctx.F, ctx.G, ctx.D
        W = self.getw if ctx.P else None
        rc, rh, rt, v = self._tw_point(pt, vals)
        rcol = cat(rc, rh)
        Wc = Ly.conv[i][0]                                                  # (4, w)
        t, T, lw = gp.t, self.T, self.lw

        def tabs():
            # Kt(s, c) = sum_j Sh_j(s) W_j(c), Sh_j(s) = eq(rt, s + 3 - j): on the GPU (int64 products of
            # field values < 2^31 are exact), (D, T, w) entries
            et = Gx.eq_table(rt).to(torch.int64)                            # (D, T)
            Wn = Wc.to(device="cuda", dtype=torch.int64) % P                # (4, w)
            Kt = torch.zeros((D_, T, self.w), dtype=torch.int64, device="cuda")
            S_ = self.S
            for j in range(4):
                d = 3 - j
                sh = torch.zeros((D_, T // S_, S_), dtype=torch.int64, device="cuda")
                sh[:, :, :S_ - d] = et.view(D_, T // S_, S_)[:, :, d:]      # within each sequence
                sh = sh.reshape(D_, T)
                Kt += sh[:, :, None] * Wn[j][None, None, :]
                Kt %= P
            return [Tab(Gx.eq_table(rcol), COL, lw, shared=True), Tab(f32(W()["x" + nm]["q"].reshape(-1)), FULL),
                    Tab(Kt.reshape(D_, -1).to(torch.int32), FULL)]
        rho, fin = ctx.sumcheck(b"kda-conv", lw + t, 1, [(COL, lw), (FULL, 0), (FULL, 0)], np.array(v),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        rcol2, rs = rho[:, :lw], rho[:, lw:]
        check_eq(ctx, b"kda-conv", fin[0], rcol, rcol2)
        if not ctx.P:
            tot = F.zero
            for j in range(4):
                wj = mle_host(ctx, Wc[j].to(torch.int64), rcol2)
                tot = F.add(tot, F.mul(F.c(wj), F.c(shift_seq_mle(D_, rt, rs, 3 - j, t, self.lS))))
            if tot != F.c(fin[2][:, 0]):
                raise ValueError("convolution kernel table")
        self.claim_nat(p + "x" + nm, rcol2[:, :self.ld], rcol2[:, self.ld:], rs, fin[1][:, 0])

    def cross(self, VK, pt, v):
        """Acr(s, h, t) = sum_{b, c} V(t, b, c) KE(s, b, c), KE(s, b, c) = k~(s, c) [s_hi = b], per (h, chunk)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        F, Gx, D_ = ctx.F, ctx.G, ctx.D
        W = self.getw if ctx.P else None
        ld, lH, lch = self.ld, self.lH, self.lch
        rs, rh, rt = pt[:, :7], pt[:, 7:7 + lH], pt[:, 7 + lH:]
        rtin, rch = rt[:, :7], rt[:, 7:]
        n = 4 + ld + lH + lch

        def tabs():
            w = W()
            V = hostv(w, VK).reshape(self.nch, 128, 16, self.H, self.D).permute(0, 3, 4, 2, 1)  # [ch][h][c][b][tin]
            Vf = fold_last(Gx, V, rtin)                                                        # (D, ch h c b)
            kt = w["kt"].reshape(self.nch, 16, 8, self.H, self.D).permute(0, 3, 4, 1, 2)       # [ch][h][c][b][slo]
            kf = fold_last(Gx, kt, rs[:, :3])                                                  # (D, ch h c b)
            eb = Gx.eq_table(rs[:, 3:])                                                        # (D, 16)
            kf = Gx.mul(kf, eb.repeat(1, kf.shape[1] // 16).contiguous())
            return [Tab(Gx.eq_table(cat(rh, rch)), ROW, 4 + ld, shared=True), Tab(Vf, FULL), Tab(kf, FULL)]
        rho, fin = ctx.sumcheck(b"kda-cross", n, 1, [(ROW, 4 + ld), (FULL, 0), (FULL, 0)], np.array(v),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        rb, rc, rh2, rch2 = rho[:, :4], rho[:, 4:4 + ld], rho[:, 4 + ld:4 + ld + lH], rho[:, 4 + ld + lH:]
        check_eq(ctx, b"kda-cross", fin[0], cat(rh, rch), cat(rh2, rch2))
        # QVf(b, c, h, ch) = sum_{j > b} eq(rtin_j, j) sum_i eq(rtin_i, i) QV_(j, b)(c, h, i, ch)
        wb = eq_pair_weights(ctx, rb, 16, rtin[:, 3:], 16, {self.vidx[(j, b)]: (b, j) for j, b in self.vpairs})
        ctx.wclaim(p + VK, cat(rc, rh2, rtin[:, :3], rch2), wb, fin[1][:, 0])
        # KE: sum_{s_hi} eq(rs_hi, s_hi) eq(rb, s_hi) k~(rc, rh2, (rs_lo, s_hi, rch2))
        def tabs2():
            w = W()
            kt = w["kt"].reshape(self.nch, 16, 8, self.H, self.D).permute(1, 0, 3, 4, 2)       # [b][ch][h][c][slo]
            kf = fold_last(Gx, kt.reshape(16, -1, 8), rs[:, :3]).reshape(D_, 16, -1)          # (D, 16, ch h c)
            pt_ = cat(rc, rh2, rch2)
            e = Gx.eq_table(pt_)
            vals = np.stack([np.asarray(Gx.dot(kf[:, b].contiguous(), e), dtype=np.int64) for b in range(16)], axis=1)
            wv = Gx.mul(Gx.eq_table(rs[:, 3:]), Gx.eq_table(rb))
            return [Tab(wv, FULL), Tab(torch.from_numpy((vals % P).astype(np.int32)).cuda(), FULL)]
        r2, f2 = prod_sc(ctx, b"kda-ke", 4, tabs2, 2, fin[2][:, 0])
        if not ctx.P:
            if eq3(F, r2, rs[:, 3:], rb) != F.c(f2[0][:, 0]):
                raise ValueError("cross score key table")
        self.claim_nat(p + "kt", rc, rh2, cat(rs[:, :3], r2, rch2), f2[1][:, 0])

    def same(self, XN, pt, v, side):
        """Asm(s, h, t) = [J(s) = J(t)] sum_c X(i_t, i_s, c, h, J) kh(c, h, (i_s, J)), pairs masked."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        F, Gx, D_ = ctx.F, ctx.G, ctx.D
        W = self.getw if ctx.P else None
        ld, lH = self.ld, self.lH
        rs, rh, rt = pt[:, :7], pt[:, 7:7 + lH], pt[:, 7 + lH:]
        ris, rjs = rs[:, :3], rs[:, 3:]
        rit, rjt, rch = rt[:, :3], rt[:, 3:7], rt[:, 7:]
        n = ld + lH + 3 + 4 + self.lch
        ok = (lambda a, b: b <= a) if side == "q" else (lambda a, b: b < a)
        mask = torch.tensor([[1 if ok(a, b) else 0 for b in range(8)] for a in range(8)], dtype=torch.int64, device="cuda")

        def tabs():
            w = W()
            Xs = hostv(w, XN)                                               # (NJ, a, b, H, D), pairs already masked
            Xp = Xs.permute(0, 2, 3, 4, 1)                                  # [J][b][h][c][a]
            Xf = fold_last(Gx, Xp, rit)                                     # (D, J b h c) -> want [J][b][h][c] = (c, h, i_s, J)
            Xf = Xf.reshape(D_, self.NJ, 8, self.H, self.D)
            kh = f32(w["kh"].reshape(-1))                                   # [J][i][h][c]
            # weight over [ch][j][i][h]: eq((rh, ris, rjs, rch), .) times eq(rjt, j), on the device
            Wt = Gx.eq_table(cat(rh, ris, rjs, rch))
            jx = (torch.arange(Wt.shape[1], device="cuda") >> (lH + 3)) & 15
            Wt = Gx.mul(Wt, Gx.eq_table(rjt)[:, jx].contiguous())
            return [Tab(Wt, ROW, ld, shared=True),
                    Tab(Xf.permute(0, 1, 2, 3, 4).reshape(D_, -1).contiguous(), FULL), Tab(kh, FULL)]
        rho, fin = ctx.sumcheck(b"kda-same", n, 1, [(ROW, ld), (FULL, 0), (FULL, 0)], np.array(v),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        rc, rh2, ri2, rj2, rch2 = (rho[:, :ld], rho[:, ld:ld + lH], rho[:, ld + lH:ld + lH + 3],
                                   rho[:, ld + lH + 3:ld + lH + 7], rho[:, ld + lH + 7:])
        if not ctx.P:
            exp = F.mul(F.mul(eq_point(F, rh, rh2), eq_point(F, ris, ri2)),
                        F.mul(eq3(F, rj2, rjs, rjt), eq_point(F, rch, rch2)))
            if exp != F.c(fin[0][:, 0]):
                raise ValueError("same-sub-chunk weight")
        wb = eq_pair_weights(ctx, rit, 8, ri2, 8, {i: ab for ab, i in self.xidx[XN].items()})
        ctx.wclaim(p + XN, cat(rc, rh2, rj2, rch2), wb, fin[1][:, 0])
        self.claim_nat(p + "kh", rc, rh2, cat(ri2, rj2, rch2), fin[2][:, 0])

    def _mm(self, label, rjv, rh, rt, v, A_fn, B_fn, nA):
        """sum over (x (nA bits), h, ch) of eq((rh, rch), (h, ch)) A(x, h, ch) B(x, h, ch)."""
        ctx = self.gp.ctx
        F, Gx = ctx.F, ctx.G
        rtin, rch = rt[:, :7], rt[:, 7:]
        n = nA + self.lH + self.lch

        def tabs():
            return [Tab(Gx.eq_table(cat(rh, rch)), ROW, nA, shared=True), Tab(A_fn(rtin), FULL), Tab(B_fn(rjv), FULL)]
        rho, fin = ctx.sumcheck(label, n, 1, [(ROW, nA), (FULL, 0), (FULL, 0)], np.array(v),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        check_eq(ctx, label, fin[0], cat(rh, rch), rho[:, nA:])
        return rho[:, :nA], rho[:, nA:nA + self.lH], rho[:, nA + self.lH:], fin, rtin

    def state_mm(self, src, pt, vals):
        """S(t, jv) = sum_c src(t, c) Hq(c, jv) per (h, chunk)."""
        p, ctx = self.p, self.gp.ctx
        Gx, W = ctx.G, (self.getw if ctx.P else None)
        rjv, rh, rt, v = self._tw_point(pt, vals)
        A_fn = lambda rtin: fold_last(Gx, W()[src].reshape(self.nch, 128, self.H, self.D).permute(0, 2, 3, 1), rtin)
        B_fn = lambda rjv: fold_last(Gx, W()["Hq"], rjv)                   # [ch][h][c]
        rc, rh2, rch2, fin, rtin = self._mm(b"kda-S" + src.encode(), rjv, rh, rt, v, A_fn, B_fn, self.ld)
        self.claim_nat(p + src, rc, rh2, cat(rtin, rch2), fin[1][:, 0])
        ctx.claim(p + "Hq", cat(rjv, rc, rh2, rch2), {0: fin[2][:, 0]})

    def attn_mm(self, src, pt, vals):
        """IN(t, jv) = sum_s A^(t, s) U(s, jv) per (h, chunk)."""
        p, ctx = self.p, self.gp.ctx
        Gx, W = ctx.G, (self.getw if ctx.P else None)
        rjv, rh, rt, v = self._tw_point(pt, vals)
        key = "rA" + src[1]
        A_fn = lambda rtin: fold_last(Gx, W()[key]["q"].reshape(self.nch, 128, self.H, 128).permute(0, 2, 3, 1), rtin)
        B_fn = lambda rjv: fold_last(Gx, W()["U"].reshape(self.nch, 128, self.H, self.D).permute(0, 2, 1, 3), rjv)
        rs, rh2, rch2, fin, rtin = self._mm(b"kda-I" + src.encode(), rjv, rh, rt, v, A_fn, B_fn, 7)
        ctx.claim(p + src, cat(rs, rh2, rtin, rch2), {0: fin[1][:, 0]})
        self.claim_nat(p + "U", rjv, rh2, cat(rs, rch2), fin[2][:, 0])

    def kv_mm(self, pt, v):
        """KV(c, jv) = sum_s kend(s, c) U(s, jv) per (h, chunk); pt over (jv, c, h, ch)."""
        gp, p, ctx = self.gp, self.p, self.gp.ctx
        F, Gx = ctx.F, ctx.G
        W = self.getw if ctx.P else None
        ld, lH = self.ld, self.lH
        rjv, rc, rh, rch = pt[:, :ld], pt[:, ld:2 * ld], pt[:, 2 * ld:2 * ld + lH], pt[:, 2 * ld + lH:]
        n = 7 + lH + self.lch

        def tabs():
            w = W()
            A = fold_last(Gx, w["kend"].reshape(self.nch, 128, self.H, self.D).permute(0, 2, 1, 3), rc)   # [ch][h][s]
            B = fold_last(Gx, w["U"].reshape(self.nch, 128, self.H, self.D).permute(0, 2, 1, 3), rjv)
            return [Tab(Gx.eq_table(cat(rh, rch)), ROW, 7, shared=True), Tab(A, FULL), Tab(B, FULL)]
        rho, fin = ctx.sumcheck(b"kda-KV", n, 1, [(ROW, 7), (FULL, 0), (FULL, 0)], np.array(v),
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        check_eq(ctx, b"kda-KV", fin[0], cat(rh, rch), rho[:, 7:])
        rs, rh2, rch2 = rho[:, :7], rho[:, 7:7 + lH], rho[:, 7 + lH:]
        self.claim_nat(p + "kend", rc, rh2, cat(rs, rch2), fin[1][:, 0])
        self.claim_nat(p + "U", rjv, rh2, cat(rs, rch2), fin[2][:, 0])


for _k, _v in list(_KDAReduce.__dict__.items()):
    if callable(_v) and not _k.startswith("__"):
        setattr(KDA, _k, _v)


# =================================================================== profiling (ZK_STEPT=1)
STEPT = {}


def _instrument(cls):
    """Wrap every method of cls to add its synchronized wall time to STEPT['cls.method']."""
    import time as _time
    import functools
    for name, fn in list(vars(cls).items()):
        if name.startswith("__") or not callable(fn) or isinstance(fn, (staticmethod, classmethod, type)):
            continue

        def wrap(fn=fn, key=f"{cls.__name__}.{name}"):
            @functools.wraps(fn)
            def w(*a, **k):
                torch.cuda.synchronize()
                t0 = _time.time()
                try:
                    return fn(*a, **k)
                finally:
                    torch.cuda.synchronize()
                    STEPT[key] = STEPT.get(key, 0.0) + _time.time() - t0
            return w
        setattr(cls, name, wrap())


if os.environ.get("ZK_STEPT") == "1":
    for _c in (HC, Mix, MLP, MoE, MLA, _MLAReduce, KDA, _KDAReduce):
        _instrument(_c)
