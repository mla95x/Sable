"""The whole GLM-5.3-Flash proof: embedding, every layer's two mHC sub-blocks (glm.py), the head
and greedy targets, the LogUp table side and the PCS opening.

Units of layer l, forward order:
  {l}.a.hc  {l}.a.<mixer>  {l}.a.mix  {l}.f.hc  {l}.f.<mlp|moe>  {l}.f.mix
The first sub-block reads the embedding rows (committed high limb, virtual rows h0 -> token
one-hot sumcheck against the committed embedding table).  The prove pass runs the head, then
the layers in reverse, then the embedding.  One sequence (B = 1), greedy decoding (theta = 0)."""
import collections
import math
import os
import time
import numpy as np
import torch
from .field import P, fred
from .poly import Poly
from .sumcheck import Tab, FULL, ROW, COL, Prog
from .proto import nbits, const_pt, cat, eq_point, _fev
from . import tables as tb
from . import gtables as gt
from . import glm_model as G
from . import glm as GL
from . import gadgets as gd
from . import logup
from . import gkr
from . import mlepub
from .proto import Ctx
from .glm import DB
# lookup grinding before (Z, beta): one bit more than the dense proof's (llm.GRIND_LOOKUP = 11), for the
# GLM chunks of up to logup.GLM_LIMIT lookups: 2 D / |F_q| * 2^-12 with D <= GLM_LIMIT + 2^27, ~2^-103.9
GRIND_LOOKUP = 12

DEV_SESSION = bool(int(os.environ.get("ZK_GLM_DEVSESSION", "1")))   # prove-pass forks: transcript on the device
KEEP_WIT = bool(int(os.environ.get("ZK_KEEP_WIT", "1")))             # a pass reuses the previous pass's last witness
from .llm import (mle_pub, R_blk, R_virt, R_pub, f32, rm, matmul, combine_blocks, check_eq, mle_host, log2, sr_pack,
                  SR_F, SRA_F, SRX_F, RQ_F, Timer)


class GP:
    """Shapes and handles shared by the sub-block objects."""

    def __init__(self, ctx, M, gtab, T, cb):
        self.ctx, self.M, self.gtab = ctx, M, gtab
        self.T, self.t, self.cb, self.n = T, log2(T), cb, M.cfg.hc
        self.d = M.cfg.d
        self.Kd = self.d >> cb


GL_MERGE = bool(int(os.environ.get("ZK_MERGE", "1")))      # one tree per class for a layer's groups


SCALARS = ("f_h", "Qr_seed", "eWlm", "Kz", "E_attn", "attn_scale")


def _canon(h, v):
    """Feed a canonical encoding of v (tensors, arrays, scalars, containers, plain objects) to hash h."""
    if torch.is_tensor(v):
        h.update(b"T" + str(v.dtype).encode() + repr(tuple(v.shape)).encode())
        if v.device.type != "meta":
            x = v.detach().cpu().contiguous()
            h.update((x.view(torch.int16) if x.dtype == torch.bfloat16 else x).numpy().tobytes())
    elif isinstance(v, np.ndarray):
        h.update(b"A" + str(v.dtype).encode() + repr(v.shape).encode() + np.ascontiguousarray(v).tobytes())
    elif isinstance(v, dict):
        h.update(b"D%d" % len(v))
        for k in sorted(v, key=str):
            h.update(repr(k).encode())
            _canon(h, v[k])
    elif isinstance(v, (list, tuple)):
        h.update(b"L%d" % len(v))
        for x in v:
            _canon(h, x)
    elif v is None or isinstance(v, (bool, int, float, str, bytes, np.generic)):
        h.update(type(v).__name__.encode() + repr(v).encode())
    else:
        h.update(b"O" + type(v).__name__.encode())
        _canon(h, {k: x for k, x in vars(v).items() if k != "light"})


def statement(M, toks, targets, cb, scalars=None):
    """The GLM proof's statement, the transcript label: GLM | h_circ | H(x) | H(y), h_circ the configuration,
    T (with tokens (B, S): S and B), cb and every public constant the verifier's model holds (scalars, calibration, the layers with
    their large matrices as shapes only: those are the weights, bound by C_W).  Tokens and targets are
    bound here, before any commitment or challenge.  scalars: the model's scalars when M lacks some (a
    distributed prover's coordinator holds rank 0's model; the head's scalars are the last rank's)."""
    import hashlib
    hc = hashlib.sha256(b"h_circ|")
    if toks.dim() == 1:                     # one sequence: the original statement (its recordings stay valid)
        _canon(hc, [vars(M.cfg), int(toks.shape[-1]), int(cb)])
        xs, ys = [toks], [targets]
    else:                                   # B sequences of S tokens (B, S): B and S bound in h_circ
        assert toks.dim() == 2 and targets.dim() == 2 and targets.shape[0] == toks.shape[0], \
            "tokens (B, S) and targets (B, ngen)"
        _canon(hc, [vars(M.cfg), int(toks.shape[1]), int(cb), "B", int(toks.shape[0])])
        xs, ys = list(toks), list(targets)
    sc = scalars if scalars is not None else {k: getattr(M, k) for k in SCALARS if hasattr(M, k)}
    _canon(hc, {k: sc[k] for k in SCALARS if k in sc})
    _canon(hc, dict(M.cal.e))
    for Ly in M.layers:
        _canon(hc, G.light_layer(Ly))
    from .mhash import TR_P2
    if TR_P2:
        # llm.statement's Poseidon2 layout (zk/recur/stmtmap.py, the outer layers): head | per sequence b,
        # seq_commit(x_b, y_b) | n_c | salt | padding, the head word aligned after the label prefix
        from .llm import seq_commit, _LABEL_PREFIX
        head = b"GLM|" + hc.digest()
        head += bytes(-(_LABEL_PREFIX + len(head)) % 4)
        lab = head + b"".join(seq_commit(np.asarray(x.cpu()), np.asarray(y.cpu())).astype("<u4").tobytes()
                              for x, y in zip(xs, ys)) + bytes(64)
        return lab + bytes((1 - _LABEL_PREFIX - len(lab)) % 4)
    hx = hashlib.sha256(np.asarray(toks.cpu()).astype("<i8").tobytes()).digest()
    hy = hashlib.sha256(np.asarray(targets.cpu()).astype("<i8").tobytes()).digest()
    return b"GLM|" + hc.digest() + hx + hy


def layout(ctx=None):
    """The proof-shaping settings read from the environment (domain splits, gather and sumcheck splits,
    merged trees, commit packing, leaf factoring): prover and verifier must use the same.  Also the proof's
    soundness parameters (bound into the transcript; docs/zk/commitment-unique-decoding.md): the commitment's
    queries, proof of work and class bounds (ctx.pcs_args over the gpcs defaults), the lookup grinding, the LogUp
    chunk limit and the table's row count, so a proof made under other parameters is rejected at its first message."""
    from . import proto, domain, llm, gpcs
    pa = dict(getattr(ctx, "pcs_args", None) or {})
    return {"ZK_DOM_GB": GL.DOM_BUDGET, "ZK_SPLIT_ELEMS": GL.SPLIT_ELEMS, "ZK_GATHER_ELEMS": GL.GATHER_ELEMS,
            "ZK_MERGE": [GL_MERGE, llm.MERGE_TREES], "ZK_PACK_ABS": proto.PACK_ABS,
            "ZK_NOFACTOR": not domain.FACTOR_LEAF,
            "params": {"queries": int(pa.get("queries", gpcs.QUERIES)), "grind": int(pa.get("grind", gpcs.GRIND)),
                       "cmin": int(gpcs.CMIN), "cmax": int(pa.get("cmax", gpcs.CMAX)), "nlow": int(gpcs.NLOW),
                       "flog": int(gpcs.FLOG), "caplog": int(gpcs.CAPLOG), "grind_lookup": int(GRIND_LOOKUP),
                       "glm_limit": int(logup.GLM_LIMIT), "glm_dyn_limit": int(logup.GLM_DYN_LIMIT), "log_rows": int(gt.LOG_ROWS), "nbeta": int(gkr.NBETA)}}


def producers(label, L):
    """The forks whose claims fork `label` opens (M{l}: layer l's last mix group, claimed by layer l + 1
    or the head and by layer l itself; emb: claimed by layer 0)."""
    if label == b"emb":
        return [b"L0"]
    l = int(label[1:])
    return [b"fin" if l == L - 1 else b"L%d" % (l + 1), b"L%d" % l]


def bind_producers(t, digests):
    """Absorb the final states of a consuming fork's producer forks [(label, digest)] before its first
    challenge: the claims it opens (points and values, sent in those forks) then fix its batching
    challenges, as they would in one transcript."""
    for lb, d in digests:
        t.absorb_state(b"claims-from|" + lb + b"|", d)


def fork_digest(f):
    """A fork's current state (Transcript or ForkResult), as Transcript.join absorbs it."""
    return f.state_digest()


def _digest(ctx, gnames):
    """Digest of units' commitments (their Merkle caps), as llm._wdigest."""
    import hashlib
    h = hashlib.sha256(b"C_W|")
    for g in gnames:
        for b in ctx.pcs.cap_bytes(g):
            h.update(b)
    return h.digest()


def memlog(what):
    """ZK_HOSTMEM=1: host memory of this process (RSS, the pinned pools, torch's pinned cache)."""
    if os.environ.get("ZK_HOSTMEM") != "1":
        return
    rss = 0
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                rss = int(ln.split()[1]) << 10
    hs = torch.cuda.host_memory_stats()
    G_ = 2 ** 30
    pool = lambda P: sum(c.numel() for c in P.chunks) / G_
    print(f"[mem] {what}: rss {rss / G_:.1f} wit {pool(GL.WITPOOL):.0f} ten {pool(GL.TENPOOL):.0f} "
          f"torch-pinned {hs.get('reserved_bytes.current', 0) / G_:.1f} (alloc {hs.get('allocated_bytes.current', 0) / G_:.1f}) GiB",
          flush=True)


def host_limbs(Xh, Xl):
    """A layer boundary (the stream limbs, on the GPU) kept on the host for the later passes: flat,
    int16 (12-bit limbs) in pinned memory, so both copies run at full speed."""
    out = []
    for X in (Xh, Xl):
        x = GL.Mix.flat(X)
        n = x.to(torch.int16)
        assert torch.equal(n.to(x.dtype), x), "boundary limb outside int16"
        h = G.pinned_empty(tuple(n.shape), torch.int16)
        h.copy_(n)
        out.append(h)
    return tuple(out)


class HostWit(dict):
    """A layer witness kept in host memory: reading an entry returns it on the GPU (nested dicts stay
    wrapped, lists are moved element-wise), so a domain holds only the tensors it reads.  Recent GPU
    copies are kept in an LRU of ZK_WIT_CACHE_GB (domains read some entries many times)."""
    _cache = collections.OrderedDict()      # (id(owner), key) -> GPU value
    _bytes = 0
    BUDGET = float(os.environ.get("ZK_WIT_CACHE_GB", "16")) * 2 ** 30

    @staticmethod
    def nbytes(x):
        """Bytes of the host copies in x (GPU-resident small tensors count 0)."""
        if isinstance(x, HostWit.HT):
            return x.t.numel() * torch.empty((), dtype=x.dt).element_size()
        if isinstance(x, (list, tuple)):
            return sum(HostWit.nbytes(v) for v in x)
        return 0

    @classmethod
    def clear_cache(cls):
        cls._cache.clear()
        cls._bytes = 0

    HT = GL.HostT                           # a host copy (int64 narrowed to int32 when it fits)

    @classmethod
    def wrap(cls, x):
        """A witness (nested dicts / lists) with its large GPU tensors copied to the pinned host pool
        (GL.HostPool, reset per layer); dicts become HostWit."""
        h = cls._hw(GL.park_value(x))
        torch.cuda.current_stream().synchronize()
        return h

    @classmethod
    def _hw(cls, x):
        if isinstance(x, dict):
            return HostWit({k: cls._hw(v) for k, v in dict.items(x)})
        if isinstance(x, (list, tuple)):
            return type(x)(cls._hw(v) for v in x)
        return x

    @staticmethod
    def dev(x):
        if isinstance(x, HostWit.HT):
            d = x.t.cuda(non_blocking=True)
            return d.to(x.dt) if d.dtype != x.dt else d
        if isinstance(x, (list, tuple)):
            return type(x)(HostWit.dev(v) for v in x)
        return x

    def host(self, k):
        """Entry k without a GPU copy: a parked tensor's host tensor (int32 when narrowed), else the entry."""
        v = dict.__getitem__(self, k)
        return v.t if isinstance(v, HostWit.HT) else self[k]

    def __getitem__(self, k):
        v = dict.__getitem__(self, k)
        if isinstance(v, HostWit) or HostWit.nbytes(v) == 0:
            return v
        return HostWit.cached((id(self), k), HostWit.nbytes(v), lambda: HostWit.dev(v))

    @classmethod
    def cached(cls, ck, nb, make):
        """The GPU value make() under key ck from the LRU (nb bytes), made and kept on a miss."""
        c = HostWit._cache
        if ck in c:
            c.move_to_end(ck)
            return c[ck][0]
        d = make()
        if nb <= HostWit.BUDGET:
            while c and HostWit._bytes + nb > HostWit.BUDGET:
                _, (_, nb_old) = c.popitem(last=False)
                HostWit._bytes -= nb_old
            c[ck] = (d, nb)
            HostWit._bytes += nb
        return d

    def get(self, k, default=None):
        return self[k] if k in self else default

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def values(self):
        return [self[k] for k in self.keys()]


class GLMProof:
    def __init__(self, ctx, M, gtab, tokens, targets, cb=10, cbv=None, wit_host=None, C_W=None):
        """C_W (verifier): the expected digest of the weight commitment; None: weight_digest() of M,
        which needs the full weights."""
        self.ctx, self.M, self.gtab = ctx, M, gtab
        self.C_W = C_W
        ctx.lu_limit = logup.GLM_LIMIT
        ctx.dyn_limit = logup.GLM_DYN_LIMIT
        if getattr(ctx, "chunks", None) is not None:
            ctx.chunks.limit = logup.GLM_LIMIT
        self.cfg = M.cfg
        # B sequences of S tokens (tokens (B, S), targets (B, ngen); 1-D: one sequence), rows b-major
        self.B, self.S = (int(tokens.shape[0]), int(tokens.shape[1])) if tokens.dim() == 2 else (1, tokens.numel())
        self.tokens = tokens.reshape(-1)
        self.targets = targets.reshape(-1)
        self.T = self.tokens.numel()
        self.ng = self.targets.numel()               # all sequences' generated rows
        self.ngs = self.ng // self.B                 # per sequence
        if tokens.dim() != targets.dim() or self.ng != self.B * self.ngs or not 1 <= self.ngs <= self.S:
            raise ValueError("tokens (B, S) / targets (B, ngen) with 1 <= ngen <= S, or both 1-D")
        for v, nm in ((self.B, "B"), (self.S, "S"), (self.ngs, "ngen")):
            if v & (v - 1):
                raise ValueError(f"{nm} must be a power of two")
        self.cb = cb
        self.gp = GP(ctx, M, gtab, self.T, cb)
        self.gp.B, self.gp.S = self.B, self.S        # read by the KDA and MLA proofs (rows b-major)
        V = self.cfg.V
        self.cbv = cbv if cbv is not None else min(10, (V & -V).bit_length() - 1)
        self.Kv = V >> self.cbv
        self.L = len(M.layers)
        self.tm = Timer(ctx.tr)
        self.wit = {}
        self.bnd = {}
        self._host = None            # host layer list when the layers live on the host
        # layer witnesses in host memory (read back per domain): the default from T = 2048 on
        if wit_host is None:
            env = os.environ.get("ZK_WIT_HOST")
            wit_host = bool(int(env)) if env is not None else self.T >= 2048
        self.wit_host = wit_host
        GL.PARK = wit_host                  # the largest witness tensors are built straight into host memory
        if wit_host and torch.cuda.is_available():
            # torch's cache may not take the whole card: CuPy kernels need driver memory (local memory
            # resizes at launch) next to it
            tot = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
            head = float(os.environ.get("ZK_GPU_HEADROOM_GB", "8")) * 2 ** 30
            torch.cuda.set_per_process_memory_fraction(max(0.5, 1 - head / tot))

    def keep_wit(self):
        """End of a pass: keep the current layer witness (its pinned pools are only reset by the next
        set_wit), so the next pass's set_wit of that layer reuses it instead of rebuilding it (the commit
        pass ends and the prove pass starts on a range's top layer; the prove pass ends and P5 starts on
        its bottom one).  GPU tensors units cached in it (keys "_...") are dropped."""
        self._kept = None
        if KEEP_WIT and self.wit_host and len(self.wit) == 1:
            (l, w), = self.wit.items()
            for sub in dict.values(w):
                if isinstance(sub, dict):
                    for k in [k for k in sub if isinstance(k, str) and k.startswith("_")]:
                        dict.__delitem__(sub, k)
            self._kept = (l, w)

    def set_wit(self, l, X):
        """self.wit = {l: witness of layer l on input X} (the previous witness freed first; the kept one
        of keep_wit if it is layer l's)."""
        kept, self._kept = getattr(self, "_kept", None), None
        if kept is not None and kept[0] == l:
            self.wit = {l: kept[1]}
            HostWit.clear_cache()
            return kept[1]["mixf"]["X"]
        self.wit = {}
        HostWit.clear_cache()
        GL.WITPOOL.reset()
        GL.TENPOOL.reset()
        memlog(f"set_wit {l}")
        w = self.layer_wit(l, X)
        self.wit = {l: HostWit(w) if self.wit_host else w}
        return w["mixf"]["X"]

    def use_layer(self, l):
        """Keep only layer l's weights on the GPU when the model's layers live on the host."""
        M = self.M
        if self._host is None:
            if not any(G.on_host(Ly) for Ly in M.layers):
                return
            M.layers = list(M.layers)
            self._host = list(M.layers)
        for i in range(len(M.layers)):
            if i != l and M.layers[i] is not self._host[i]:
                M.layers[i] = self._host[i]
        if M.layers[l] is self._host[l]:
            M.layers[l] = G.layer_to(self._host[l], "cuda")

    def release(self):
        if self._host is not None:
            self.M.layers = self._host
            self._host = None

    def wgroups(self, l=None):
        """Weight groups of layer l (all layers and the head / embedding tables when l is None)."""
        if l is None:
            return [g for i in range(self.L) for g in self.wgroups(i)] + ["Wlm", "emb"]
        return [f"{l}.W"] + ([f"{l}.We.{nm}" for nm in GL.MoE.EXPERTS] if self.M.layers[l].moe else [])

    # ------------------------------------------------------------ objects
    def units(self, l):
        """(hc_a, mixer, mix_a, hc_f, mlp, mix_f) of layer l (witness getters read self.wit[l])."""
        gp, M, ctx = self.gp, self.M, self.ctx
        Ly = M.layers[l]
        W = lambda key: (lambda: self.wit[l][key])
        if l == 0:
            src_a = GL.Src(ctx, "emb.Xh", emb=True, data=lambda: self.emb_data(), Kd=gp.Kd)
        else:
            src_a = GL.Src(ctx, f"{l - 1}.f.Xh", f"{l - 1}.f.Xl", data=lambda: self.prev_limbs(l), Kd=gp.Kd)
        pa, pf = f"{l}.a.", f"{l}.f."
        hca = GL.HC(gp, pa, Ly.hc[0], src_a, W("hca"))
        mixer = (GL.MLA if Ly.mla else GL.KDA)(gp, pa, Ly, hca, W("mixer"))
        mixa = GL.Mix(gp, pa, hca, src_a, *mixer.y_names(), W("mixa"), mixer.gety)
        src_f = mixa.out_src()
        hcf = GL.HC(gp, pf, Ly.hc[1], src_f, W("hcf"))
        mlp = (GL.MoE if Ly.moe else GL.MLP)(gp, pf, Ly, hcf, W("mlp"))
        mixf = GL.Mix(gp, pf, hcf, src_f, *mlp.y_names(), W("mixf"), mlp.gety)
        return hca, mixer, mixa, hcf, mlp, mixf

    def emb_data(self):
        X0 = self.M.emb[self.tokens.cuda()].to(torch.int64)
        Xh, Xl = gd.limbs(X0)
        return Xh, Xl, X0

    def prev_limbs(self, l):
        w = self.wit.get(l - 1)
        if w is not None and "mixf" in w:
            return GL.Mix.flat(w["mixf"]["Xh"]), GL.Mix.flat(w["mixf"]["Xl"])
        Xh, Xl = self.bnd[l - 1]                # host: one GPU copy per layer pass (every stream column reads it)
        return HostWit.cached(("bnd", l - 1), 4 * (Xh.numel() + Xl.numel()),
                              lambda: (Xh.cuda(non_blocking=True).to(torch.int32), Xl.cuda(non_blocking=True).to(torch.int32)))

    # ------------------------------------------------------------ witness
    def layer_wit(self, l, X):
        """Layer l's witness; with host witnesses each sub-block's part goes to host memory as soon as
        it is built (the GPU keeps only what the next part reads)."""
        self.use_layer(l)
        M, cb = self.M, self.cb
        Ly = M.layers[l]
        hw = HostWit.wrap if self.wit_host else (lambda d: d)
        w = {}
        hca = GL.hc_wit(M, Ly.hc[0], X, cb)
        qp, Eh, post, C = hca["n2"]["qp"], hca["n2"]["Eh"], hca["posth"], hca["C"][-1]
        w["hca"] = hw(hca)
        del hca
        mixer = GL.mla_wit(M, Ly, qp, Eh, S=self.S) if Ly.mla else GL.kda_wit(M, Ly, qp, Eh, cb, S=self.S)
        y = mixer["y"]
        w["mixer"] = hw(mixer)
        del mixer, qp, Eh
        mixa = GL.mix_wit(2 * post, C, X, y)
        X1 = mixa["X"]
        w["mixa"] = hw(mixa)
        del mixa, y
        hcf = GL.hc_wit(M, Ly.hc[1], X1, cb)
        qp, Eh, post, C = hcf["n2"]["qp"], hcf["n2"]["Eh"], hcf["posth"], hcf["C"][-1]
        w["hcf"] = hw(hcf)
        del hcf
        mlp = GL.moe_wit(M, Ly, qp, Eh, cb) if Ly.moe else GL.mlp_wit(M, Ly, qp, Eh, cb)
        y = mlp["y"]
        w["mlp"] = hw(mlp)
        del mlp, qp, Eh
        w["mixf"] = hw(GL.mix_wit(2 * post, C, X1, y))
        return w

    def layer_input(self, l):
        if l == 0:
            X0 = self.emb_data()[2]
            return X0.unsqueeze(1).expand(-1, self.cfg.hc, -1).contiguous()
        Xh, Xl = self.prev_limbs(l)
        return ((Xh.to(torch.int64) << 12) + Xl.to(torch.int64)).reshape(self.T, self.cfg.hc, -1)

    # ------------------------------------------------------------ declarations
    def declare(self):
        ctx, gp = self.ctx, self.gp
        cb, t = self.cb, gp.t
        ctx.group("emb.g", [("emb.Xh", gp.Kd, cb + t)])
        for l in range(self.L):
            G.check_shifts(self.M, self.M.layers[l])     # every dynamic SatShift stays wrap-free
            us = self.units(l)
            for u in us:
                u.declare()
            items = []
            for u in (us[0], us[1], us[3], us[4]):
                items += u.weight_items()
            ctx.group(f"{l}.W", items)
            if self.M.layers[l].moe:
                for nm in GL.MoE.EXPERTS:
                    ctx.group(f"{l}.We.{nm}", us[4].expert_items(nm))
        r = log2(self.ng)
        ctx.group("fin", [("f.x", gp.Kd, cb + r), ("f.q", gp.Kd, cb + r), ("f.qp", gp.Kd, cb + r)]
                  + [("f.r." + f, 1, r) for f in RQ_F] + [("f.r.jb", cb + nbits(gp.Kd), r)]
                  + [("f.n." + f, 1, r) for f in gd.NS_F] + [("f.z", self.Kv, self.cbv + r)]
                  + [("f.sz." + f, 1, r) for f in SRX_F])
        ctx.group("Wlm", [("Wlm", gp.Kd * self.Kv, cb + self.cbv, (gp.Kd, self.Kv))])
        ctx.group("emb", [("emb", self.Kv * gp.Kd, self.cbv + cb, (self.Kv, gp.Kd))])
        # the fixed LogUp table (tag, v0..v5), committed once per model: the verifier takes its
        # evaluations from the prover as claims on this unit (logup.table_side)
        ctx.group("tab", [(f"tab{j}", 1, tb.LOG_ROWS) for j in range(tb.NV + 1)])
        pcs = ctx.pcs
        if hasattr(pcs, "segment_decl"):
            for l in range(self.L):
                if GL_MERGE:
                    pcs.merge(self.groups(l))           # a layer's groups share one tree per class
                # a layer's groups and weights are reduced to one point per class at the end of
                # the layer's prove pass (gpcs.SEG): P3 / P4 do not rebuild its witness
                pcs.segment_decl(self.groups(l) + self.wgroups(l))

    def groups(self, l):
        us = self.units(l)
        return [us[0].p + "hc", us[1].gname, us[2].p + "mix", us[3].p + "hc", us[4].gname, us[5].p + "mix"]

    def weight_tensors(self, gname):
        M, cb = self.M, self.cb
        if gname == "Wlm":
            return {"Wlm": GL.wl(M.Wlm, cb, self.cbv)}
        if gname == "emb":
            return {"emb": GL.wl(M.emb, self.cbv, cb)}
        l = int(gname.split(".")[0])
        self.use_layer(l)
        us = self.units(l)
        if ".We." in gname:
            return us[4].expert_tensor(gname.split(".")[-1])
        out = {}
        for u in (us[0], us[1], us[3], us[4]):
            out.update(u.weight_tensors())
        return out

    def group_tensors(self, l, gname):
        for u in self.units(l):
            if gname in (getattr(u, "gname", None), u.p + "hc" if isinstance(u, GL.HC) else None,
                         u.p + "mix" if isinstance(u, GL.Mix) else None):
                return u.tensors()
        raise KeyError(gname)

    # ------------------------------------------------------------ head
    def fin_wit(self, XL):
        """Head over the last ng rows: x = floor((sum_i X_i + 2) / 4), RMSNorm, logits."""
        M, cb, cfg = self.M, self.cb, self.cfg
        rows = (torch.arange(self.B, device="cuda").unsqueeze(1) * self.S
                + torch.arange(self.S - self.ngs, self.S, device="cuda").unsqueeze(0)).reshape(-1)   # last ngen per sequence
        X = XL[rows]
        x = G.fdiv(X.sum(dim=1) + 2, 4)
        r = gd.rq_pack(x, cb, 0, 19)
        n = gd.ns_pack(r["q"], G.eps_int(cfg.d, cfg.eps, r["e"] - M.f_h))
        acc = G.imm(n["qp"], M.Wlm)
        k = M.Kz + n["Eh"]
        z = G.gsr(acc, k.unsqueeze(-1))
        assert torch.equal(z, G.head(M, X)), "head witness"
        y = self.targets.cuda()
        lt = (torch.arange(cfg.V, device="cuda").unsqueeze(0) < y.unsqueeze(1)).to(torch.int64)
        zmax = z.gather(1, y.unsqueeze(1)).squeeze(1)
        assert int((zmax.unsqueeze(1) - z - lt).min()) >= 0, "targets are not the greedy argmax"
        self.fin = dict(X=X, x=x, r=r, n=n, acc=acc, k=k, z=z, zmax=zmax, lt=lt)

    def fin_tensors(self):
        F_, cb, cbv = self.fin, self.cb, self.cbv
        out = {"f.x": rm(F_["x"], cb), "f.q": rm(F_["r"]["q"], cb), "f.qp": rm(F_["n"]["qp"], cb),
               "f.z": rm(F_["z"], cbv)}
        for f in RQ_F:
            out["f.r." + f] = f32(F_["r"][f])
        out["f.r.jb"] = torch.cat([f32(b) for b in F_["r"]["jb"]])
        for f in gd.NS_F:
            out["f.n." + f] = f32(F_["n"][f])
        sz = sr_pack(F_["k"])
        for f in SRX_F:
            out["f.sz." + f] = f32(sz[f])
        return out

    def fin_steps(self):
        ctx, gp, M = self.ctx, self.gp, self.M
        cb, cbv, Kd, n = self.cb, self.cbv, gp.Kd, gp.n
        r = log2(self.ng)
        Fw = (lambda: self.fin) if ctx.P else None
        L = self.L - 1
        last = f"{L}.f."
        rs = log2(self.ngs)                      # a row's bits: generated index (rs) | ones (log S - rs) | b (log B)
        hi = const_pt(ctx.D, [1] * (log2(self.S) - rs))
        D_ = ctx.D
        # x from the last streams over (cb + r) x Kd
        db = DB(ctx, "fin.x", cb + r, Kd)
        Xs = []
        for i in range(n):
            for nm, key in (("Xh", 0), ("Xl", 1)):
                def route(pt, vals, nm=nm, i=i):
                    p_ = cat(pt[:, :cb + rs], hi, pt[:, cb + rs:])
                    ctx.claim(last + nm, p_, {i * Kd + b: vals[:, b] for b in range(vals.shape[1])})
                Xs.append(db.col(f"fx{nm}{i}", (lambda key=key, i=i: rm(gd.limbs(Fw()["X"][:, i])[key], cb)), route))
        x = db.col("f.x", lambda: rm(Fw()["x"], cb), R_blk(ctx, "f.x"))
        tot = sum(((1 << 12) * Xs[2 * i] + Xs[2 * i + 1] for i in range(n)), Poly.const(0))
        db.dom.lookup(2, tot + 2 - 4 * x)
        q = db.col("f.q", lambda: rm(Fw()["r"]["q"], cb), R_blk(ctx, "f.q"))
        qp = db.col("f.qp", lambda: rm(Fw()["n"]["qp"], cb), R_blk(ctx, "f.qp"))
        e = db.col("f.r.e", lambda: f32(Fw()["r"]["e"]), R_blk(ctx, "f.r.e"), kind=ROW, c=cb, shared=True)
        s = db.col("f.r.s", lambda: f32(Fw()["r"]["s"]), R_blk(ctx, "f.r.s"), kind=ROW, c=cb, shared=True)
        mu = db.col("f.n.mu", lambda: f32(Fw()["n"]["mu"]), R_blk(ctx, "f.n.mu"), kind=ROW, c=cb, shared=True)
        gd.rq_elem(db, x, q, e, s)
        gd.ns_elem(db, q, qp, mu)
        db.run()
        # logits over (cbv + r) x Kv
        db = DB(ctx, "fin.z", cbv + r, self.Kv)
        acc = db.col("accz", lambda: rm(Fw()["acc"], cbv), R_virt(ctx, "accz"))
        z = db.col("f.z", lambda: rm(Fw()["z"], cbv), R_blk(ctx, "f.z"))
        srr = {f: db.col("f.sz." + f, (lambda f=f: f32(sr_pack(Fw()["k"])[f])), R_blk(ctx, "f.sz." + f),
                         kind=ROW, c=cbv, shared=True) for f in ("s", "R", "tR", "tB", "oB") + SRA_F}
        zmax = db.col("zmax", lambda: f32(Fw()["zmax"]), R_virt(ctx, "zmax"), kind=ROW, c=cbv, shared=True)
        y = self.targets.cuda()
        ltv = (torch.arange(self.cfg.V, device="cuda").unsqueeze(0) < y.unsqueeze(1)).to(torch.int64)

        ys = [int(v) for v in self.targets.reshape(-1).tolist()]

        def lt_eval(pt):
            # [v < y_r] by mlepub's closed form (the recursive verifier traces it, the targets as public inputs)
            Xr = lambda: rm(ltv, cbv).reshape(self.Kv, -1)
            return mle_pub(ctx, lambda: mlepub.vocab_indicator(pt, ys, cbv, self.Kv, "lt"),
                           lambda: np.stack([mle_host(ctx, Xr()[k], pt) for k in range(self.Kv)], axis=1))
        lt = db.col("lt", lambda: rm(ltv, cbv), R_pub(ctx, lt_eval))
        gd.sr_elem(db, acc, z, srr)
        db.dom.lookup(24, zmax - z - lt)
        db.run()
        db = DB(ctx, "fin.rows", r)
        Eh_ = None
        rr = gd.rq_rows(ctx, db, "f.r.", lambda: Fw()["r"], Kd, cb, "f.asel", 0, 19)
        nsc = gd.ns_rows(ctx, db, "f.n.", lambda: Fw()["n"], "f.sq", self.gtab.eps_tag["x"], rr["e"] - M.f_h)
        gd.sr_tuple_rows(ctx, db, "f.sz.", lambda: Fw()["k"], nsc["Eh"] + M.Kz)
        db.run()
        if not ctx.active:
            return
        F, Gx = ctx.F, ctx.G
        (pz, vz), = ctx.take("zmax")
        # zmax = z at the public targets
        def oh():
            OH = torch.zeros((self.ng, self.cfg.V), dtype=torch.int64, device="cuda")
            OH[torch.arange(self.ng, device="cuda"), y] = 1
            return rm(OH, cbv)

        def tabs():
            return [Tab(Gx.eq_table(pz), ROW, cbv, shared=True), Tab(oh(), FULL), Tab(rm(Fw()["z"], cbv), FULL)]
        rho, fin = ctx.sumcheck(b"zmax", cbv + r, self.Kv, [(ROW, cbv), (FULL, 0), (FULL, 0)], vz[:, 0],
                                tabs=tabs if ctx.proving else None, terms=[(np.array(F.one), [0, 1, 2])])
        check_eq(ctx, b"zmax", fin[0], pz, rho[:, cbv:])
        if not ctx.P:
            exp = mle_pub(ctx, lambda: mlepub.vocab_indicator(rho, ys, cbv, self.Kv, "eq"),
                          lambda: np.stack([mle_host(ctx, oh().reshape(self.Kv, -1)[k], rho) for k in range(self.Kv)],
                                           axis=1))
            if not np.array_equal(fred(exp), fred(np.asarray(fin[1]))):
                raise ValueError("one-hot of targets")
        ctx.claim("f.z", rho, fin[2])
        cl = []
        for pt, vals in ctx.take("accz"):
            po, v = combine_blocks(ctx, pt[:, :cbv], vals, nbits(self.Kv))
            cl.append((po, pt[:, cbv:], v))
        matmul(ctx, b"lm", "f.qp", (lambda: rm(Fw()["n"]["qp"], cb)) if ctx.P else None, Kd, self.ng,
               "Wlm", M.Wlm if ctx.P else None, self.Kv, cb, cl, cbo=cbv)
        (pa, va), = ctx.take("f.asel")
        (ps, vs), = ctx.take("f.sq")
        GL.gather_rowsum(ctx, b"fin-g", r, pa, Kd, cb,
                         [("f.x", lambda: rm(Fw()["x"], cb), R_blk(ctx, "f.x")),
                          ("f.q", lambda: rm(Fw()["r"]["q"], cb), R_blk(ctx, "f.q"))],
                         lambda c: c[0], 1, va[:, 0], vs[:, 0], "f.r.jb", lambda: Fw()["r"]["jb"])

    # ------------------------------------------------------------ embedding
    def emb_steps(self):
        """Limbs of the embedding rows; h0 claims -> the embedding table through the token one-hot."""
        ctx, gp, M = self.ctx, self.gp, self.M
        cb, t, Kd = self.cb, gp.t, gp.Kd
        E = (lambda: self.emb_data()) if ctx.P else None
        db = DB(ctx, "emb.limb", cb + t, Kd)
        xh = db.col("emb.Xh", lambda: rm(E()[0], cb), R_blk(ctx, "emb.Xh"))
        x0 = db.col("h0", lambda: rm(E()[2], cb), GL.R_emb(ctx, Kd))
        gd.limb_elem(db, xh, x0 - (1 << 12) * xh)
        db.run()
        if not ctx.active:
            return
        F, Gx = ctx.F, ctx.G
        cl = {}
        for pt, d_, Kd_ in ctx.take("h0"):
            # blocks b and b' with b = b' mod Kd are the same embedding block: merge (equal values)
            key = tuple(np.asarray(pt).reshape(-1).tolist())
            byb = cl.setdefault(key, (pt, {}))[1]
            for b, v in d_.items():
                bb = b % Kd_
                if bb in byb and not np.array_equal(fred(np.asarray(byb[bb])), fred(np.asarray(v))):
                    raise ValueError("embedding copies differ")
                byb[bb] = v
        claims = []
        for pt, byb in cl.values():
            vals = np.stack([byb[b] for b in range(Kd)], axis=1)
            po, v = combine_blocks(ctx, pt[:, :cb], vals, nbits(Kd))
            claims.append((po, pt[:, cb:], v))
        if not claims:
            return
        gam = ctx.chal(len(claims))
        claim = F.zero
        for i, (_, _, v) in enumerate(claims):
            claim = F.add(claim, F.mul(F.c(gam[:, i]), F.c(v)))
        x = self.tokens
        V, cbv = self.cfg.V, self.cbv

        def ohx(pm):
            e = Gx.eq_table(pm)
            out = torch.zeros((ctx.D, V), dtype=torch.int64, device="cuda")
            out.index_add_(1, x.cuda(), e.to(torch.int64)[:, :x.numel()])
            return (out % P).to(torch.int32)

        def tabs():
            out = []
            for po, pm, _ in claims:
                ef = Gx.eq_table(po)[:, :self.cfg.d].contiguous()
                Ef = Gx.rowdot(f32(M.emb).reshape(-1), ef, V, self.cfg.d)
                out += [Tab(ohx(pm), FULL), Tab(Ef, FULL)]
            return out
        terms = [(gam[:, i], [2 * i, 2 * i + 1]) for i in range(len(claims))]
        rho, fin = ctx.sumcheck(b"embed", cbv, self.Kv, [(FULL, 0)] * (2 * len(claims)), np.array(claim),
                                tabs=tabs if ctx.proving else None, terms=terms)
        for i, (po, pm, _) in enumerate(claims):
            if not ctx.P:
                # the one-hot rows of the tokens at (rho | pm), block by block: mlepub's closed form
                # (field arithmetic the recursive verifier traces, the tokens as public inputs)
                from . import mlepub
                ptv = np.concatenate([np.asarray(rho)[:, :cbv], np.asarray(pm)], axis=1)
                exp = mlepub.vocab_indicator(ptv, [int(v) for v in x.reshape(-1).tolist()], cbv, self.Kv, "eq")
                if not np.array_equal(fred(np.asarray(exp)), fred(np.asarray(fin[2 * i]))):
                    raise ValueError("token one-hot")
            vals = None
            if ctx.P:
                e1 = Gx.eq_table(po[:, :cb])
                r1 = Gx.rowdot(f32(M.emb).reshape(-1), e1, V * Kd, 1 << cb)
                et = Gx.eq_table(rho)
                etr = et.repeat_interleave(Kd, dim=1).repeat(1, self.Kv)
                pr = Gx.mul(r1, etr).to(torch.int64).reshape(ctx.D, self.Kv, 1 << cbv, Kd).sum(dim=2) % P
                vals = Gx.to_host(pr.reshape(ctx.D, -1).to(torch.int32))
            vals = ctx.send_vals(vals, (ctx.D, self.Kv * Kd))
            tau = po[:, cb:]
            for k in range(self.Kv):
                v = ctx.blockcomb(tau, vals[:, k * Kd:(k + 1) * Kd])
                if _fev(F, v) != F.c(fin[2 * i + 1][:, k]):
                    raise ValueError("embedding block values")
            ctx.claim("emb", cat(po[:, :cb], rho), vals)

    # ------------------------------------------------------------ passes
    def layer_steps(self, l):
        self.use_layer(l)
        hca, mixer, mixa, hcf, mlp, mixf = self.units(l)
        with self.tm("mix"):
            mixf.steps()
        with self.tm("mlp"):
            mlp.steps()
        with self.tm("hc"):
            hcf.steps()
        with self.tm("mix"):
            mixa.steps()
        with self.tm("mixer"):
            mixer.steps()
        with self.tm("hc"):
            hca.steps()
        return hca, mixer, mixa, hcf, mlp, mixf

    def run(self, sets_check=True):
        """Prover / verifier.  With a testctx.TCtx the commit pass and the table side are skipped
        (tuples are checked against the table directly)."""
        ctx = self.ctx
        P_ = ctx.P
        if int(self.tokens.min()) < 0 or int(self.tokens.max()) >= self.cfg.V or \
                int(self.targets.min()) < 0 or int(self.targets.max()) >= self.cfg.V:
            raise ValueError("statement: token outside the vocabulary")
        self.declare()
        self.send_layout()
        test = hasattr(ctx, "tcols")
        if P_:
            if not test:
                ctx.mode = "commit"
            for g in self.wgroups():
                ctx.commit(g, self.weight_tensors(g))
            if not test:
                tc = self.M.__dict__.setdefault("_tab_cache", {})
                tkey = ("tab", tb.LOG_ROWS, tuple(sorted(getattr(ctx, "pcs_args", {}).items())))
                if tkey in tc:
                    ctx.pcs.commit_caps("tab", tc[tkey][1])
                else:
                    ctx.commit("tab", self.tab_tensors())
                    tc[tkey] = (_digest(ctx, ["tab"]), ctx.pcs.cap_bytes("tab"))
            ctx.commit("emb.g", {"emb.Xh": rm(self.emb_data()[0], self.cb)})
            X = self.layer_input(0)
            for l in range(self.L):
                with self.tm("wit"), self.tm("c.wit"):
                    Xn = self.set_wit(l, X)
                if not test:
                    with self.tm("c.count"):
                        self.layer_steps(l)
                with self.tm("c.commit"):
                    for g in self.groups(l):
                        ctx.commit(g, self.group_tensors(l, g))
                w = self.wit[l]["mixf"]
                self.bnd[l] = host_limbs(w["Xh"], w["Xl"])
                X = Xn
            self.fin_wit(X)
            if not test:
                self.fin_steps()
                self.emb_steps()
            ctx.commit("fin", self.fin_tensors())
            if not test:
                tb.check_counts()
                nchk = ctx.chunks.finish()
                ctx.tr.send_bytes(ctx.chunks.assign_bytes())
                for i in range(nchk):
                    ctx.group(f"mult{i}", [(f"mult{i}", 1, tb.LOG_ROWS)])
                    ctx.commit(f"mult{i}", {f"mult{i}": ctx.chunks.get(i)})
                ctx.tr.grind_bytes(GRIND_LOOKUP)
                ctx.mode = "prove"
            self.keep_wit()
            self.wit = {}
            HostWit.clear_cache()
        else:
            for g in self.wgroups():
                ctx.commit(g)
            if not test:
                C_W = self.C_W if self.C_W is not None else self.weight_digest()
                if _digest(ctx, self.wgroups()) != C_W:
                    raise ValueError("weight commitment differs from C_W")
                ctx.commit("tab")
                if _digest(ctx, ["tab"]) != self.tab_digest():
                    raise ValueError("fixed unit tab: commitment differs from the model's")
            ctx.commit("emb.g")
            for l in range(self.L):
                for g in self.groups(l):
                    ctx.commit(g)
            ctx.commit("fin")
            if not test:
                ab = ctx.tr.send_bytes(None)
                from .recur_glm import p2rec
                p2rec.pin_bytes(ctx.tr, ab)     # recorded (layer 1): the parsed assignment is circuit structure
                ctx.assign = logup.parse_assign(ab)
                self.nchk = logup.check_assign(ctx.assign)     # chunks 0..nchk-1, each used
                for i in range(self.nchk):
                    ctx.group(f"mult{i}", [(f"mult{i}", 1, tb.LOG_ROWS)])
                    ctx.commit(f"mult{i}")
                if not ctx.tr.verify_grind_bytes(GRIND_LOOKUP):
                    raise ValueError("lookup grinding")
        ctx.Z, ctx.beta = ctx.chal(), ctx.chal(gkr.NBETA)
        # prove pass: one transcript fork per work unit, all seeded by this state, so the units are
        # independent (a prover may place them on different cards):
        #   fin  the head;  L{l}  layer l (its units and groups but its last mix group);
        #   M{l}  layer l's last mix group "{l}.f.mix", which the next layer (or the head) also claims;
        #   emb  the embedding;  tab  the LogUp table side and the openings of the table and the
        #   multiplicity units.  The main transcript then joins them in this order.
        main = ctx.tr
        forks = []

        def fork(label):
            ctx.tr.end_device()
            forks.append(label)
            ctx.use_tr(main.fork(label))
            if label[:1] == b"M" or label == b"emb":
                bind_producers(ctx.tr, [(lb, fork_digest(main.forks[lb])) for lb in producers(label, self.L)])
            if P_ and DEV_SESSION:
                ctx.tr.begin_device()
        fork(b"fin")
        with self.tm("fin"):
            self.fin_steps()
            ctx.open("fin", self.fin_tensors() if P_ else None)
            ctx.open("Wlm", self.weight_tensors("Wlm") if P_ else None)
        for l in range(self.L - 1, -1, -1):
            fork(b"L%d" % l)
            if P_:
                with self.tm("wit"):
                    self.set_wit(l, self.layer_input(l))
            us = self.layer_steps(l)
            for u in reversed(us[:-1]):
                u.open()
            for g in self.wgroups(l):
                ctx.open(g, self.weight_tensors(g) if P_ else None)
            fork(b"M%d" % l)
            us[-1].open()
            if not test and hasattr(ctx.pcs, "segment"):
                ctx.pcs.segment(l)              # layer l's units are all opened
                if P_:
                    ctx.pcs.flush_segments()    # its combined columns to host memory
        if P_:
            self.keep_wit()
        self.wit = {}
        HostWit.clear_cache()
        fork(b"emb")
        with self.tm("embed"):
            self.emb_steps()
            ctx.open("emb.g", {"emb.Xh": rm(self.emb_data()[0], self.cb)} if P_ else None)
            ctx.open("emb", self.weight_tensors("emb") if P_ else None)
        if not test:
            # the table side reads only the multiplicities, the table and Z, beta (all bound by the fork
            # seed): a fork of its own, so a distributed prover runs it next to the layers' forks
            fork(b"tab")
            with self.tm("table"):
                tcols = self.gtab.columns("cuda") if P_ else None
                if P_:
                    logup.table_side(ctx, tcols, ctx.chunks, None, None)
                    ctx.open("tab", {f"tab{j}": c for j, c in enumerate(tcols)})
                    for i in range(ctx.chunks.n()):
                        ctx.open(f"mult{i}", {f"mult{i}": ctx.chunks.get(i)})
                else:
                    S = [ctx.csum.get(i, ctx.F.zero) for i in range(self.nchk)]
                    logup.table_side(ctx, None, None, S, None)
                    ctx.open("tab")
                    for i in range(self.nchk):
                        ctx.open(f"mult{i}")
        ctx.tr.end_device()
        ctx.use_tr(main)
        main.join(forks)
        if not P_ and sets_check:
            ctx.check_sets()
            if getattr(ctx, "dcount", None) and os.environ.get("ZK_DYNLOG", "1") != "0":   # logging only
                dc = ctx.dcount
                print(f"[logup] dynamic sets: {len(dc)}, largest {max(dc.values()):,} lookups "
                      f"(set {max(dc, key=dc.get)}; limit {ctx.dyn_limit:,}; p = {P:,})", flush=True)
        with self.tm("pcs"):
            ctx.finish(self.provider if P_ and not test else None)
        if not P_:
            ctx.check_done()
            ctx.tr.end_verify()
        self.release()
        return True

    def tab_tensors(self):
        return {f"tab{j}": c for j, c in enumerate(self.gtab.columns("cuda"))}

    def send_layout(self):
        """The first message: layout() (bound by the transcript); the verifier rejects a proof made with
        other settings, naming them, instead of failing at a later check."""
        import json
        mine = layout(self.ctx)
        b = self.ctx.tr.send_bytes(b"layout|" + json.dumps(mine, sort_keys=True).encode() if self.ctx.P else None)
        if not self.ctx.P:
            from .recur_glm import p2rec
            p2rec.pin_bytes(self.ctx.tr, b)     # recorded (layer 1): the comparison below is Python, outside the trace
            try:
                theirs = json.loads(bytes(b).split(b"|", 1)[1])
            except (ValueError, IndexError):
                raise ValueError("proof: layout message") from None
            diff = {k: (theirs.get(k), v) for k, v in mine.items() if theirs.get(k) != json.loads(json.dumps(v))}
            if diff or set(theirs) != set(mine):
                raise ValueError(f"proof made with other layout settings (proof, verifier): {diff or theirs}")

    def weight_digest(self):
        """C_W of this model: the digest of its weight groups' commitment (the verifier's expected
        value when it holds the full weights; cached on M)."""
        cache = self.M.__dict__.setdefault("_tab_cache", {})
        key = ("C_W", tuple(sorted(getattr(self.ctx, "pcs_args", {}).items())))
        if key not in cache:
            from .transcript import Transcript
            c2 = Ctx("prove", Transcript(b"C_W", self.ctx.D), self.ctx.D, **getattr(self.ctx, "pcs_args", {}))
            p2 = GLMProof(c2, self.M, self.gtab, self.tokens, self.targets, cb=self.cb, cbv=self.cbv,
                          wit_host=False)
            p2.declare()
            c2.mode = "commit"
            for g in self.wgroups():
                c2.commit(g, p2.weight_tensors(g))
            cache[key] = _digest(c2, self.wgroups())
        return cache[key]

    def tab_digest(self):
        """Digest of the table unit's commitment for this model (cached on M): what the verifier
        expects the prover's caps to hash to."""
        cache = self.M.__dict__.setdefault("_tab_cache", {})
        key = ("tab", tb.LOG_ROWS, tuple(sorted(getattr(self.ctx, "pcs_args", {}).items())))
        if key not in cache:
            from .transcript import Transcript
            c2 = Ctx("prove", Transcript(b"C_T", self.ctx.D), self.ctx.D, **getattr(self.ctx, "pcs_args", {}))
            c2.group("tab", [(f"tab{j}", 1, tb.LOG_ROWS) for j in range(tb.NV + 1)])
            c2.mode = "commit"
            c2.commit("tab", self.tab_tensors())
            cache[key] = (_digest(c2, ["tab"]), c2.pcs.cap_bytes("tab"))
        return cache[key][0]

    def provider(self, skip=None):
        """Every group's tensors again, in commit order (the PCS opening passes recompute them)."""
        skip = skip or set()
        for g in self.wgroups():
            if g not in skip:
                yield g, self.weight_tensors(g)
        if "tab" not in skip and "tab" in self.ctx.pcs.units:
            yield "tab", self.tab_tensors()
        if "emb.g" not in skip:
            yield "emb.g", {"emb.Xh": rm(self.emb_data()[0], self.cb)}
        X = None                        # computed at the first layer not skipped
        for l in range(self.L):
            gl = self.groups(l)
            if all(g in skip for g in gl):
                X = None
                continue
            if X is None:
                X = self.layer_input(l)
            Xn = self.set_wit(l, X)
            for g in gl:
                if g not in skip:
                    yield g, self.group_tensors(l, g)
            X = Xn
            self.wit = {}
            HostWit.clear_cache()
        if "fin" not in skip:
            yield "fin", self.fin_tensors()
        for i in range(self.ctx.chunks.n()):
            if f"mult{i}" not in skip:
                yield f"mult{i}", {f"mult{i}": self.ctx.chunks.get(i)}
