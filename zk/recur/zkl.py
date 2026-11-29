"""Zero-knowledge final layer: proves that the domains of an outer layer's circuit (zk/recur/outer.py
build) hold, revealing nothing about their witness beyond the public input X.

The circuit is the one layer.prove proves; the protocol differs where layer.prove reveals witness data:

  padding rows   each domain gets random rows that its constraints and lookups skip: the last 2^NPADB = 64 rows
                 when every lookup numerator vanishes there for any witness (from the fixed columns) and the
                 statement columns are zero there (zkl.setup decides, the verification key keeps it), else one
                 more variable and the top half.  A claim on a base column at r is uniform in Fq when the
                 padding rows' eq(r, .) coefficients span Fq over F_p: with 64 rows, except with probability
                 at most 22 p^-4 (paper, lemma "uniform evaluations").  The
                 selector sel(x) = 1 - [x is a padding row] gates every constraint and lookup.
  committed      instead of LogUp-GKR, the lookups of a domain are grouped (G_LOOK per group) and each
  LogUp          group commits H = sum_l num_l / den_l (in Fq: 4 base columns), den_l = Z - (tag + sum_i
                 beta_i v_i); the relation sel (H prod den - sum_l num_l prod_{j != l} den_j) = 0 joins the
                 constraints, and the LogUp sum is part of the sumcheck below.
  one sumcheck   over all domains at once: domain d (n_d variables) uses the first n_d of NV, and
                   sum_x sum_d 2^(n_d - NV) F_d(x[:n_d]) = 0,
                   F_d = eq(tau[:n_d], x) sel (sum_i gamma_i C_i + sum_k gamma'_k R_k) + lam sel sum_k H_k,
                 so no per-domain sum is revealed (balanced lookups sum to zero over all domains).
  masked rounds  Libra: the prover commits g(x) = sum_j g_j(x_j) (random, degree DG per variable) and
                 sends G = sum_x g(x); the sumcheck runs on F + rho g, so every round message is uniform
                 given the claim; g(r) is opened from the commitment.
  claims         as soon as domain d's n_d variables are bound (before r_{n_d}), the prover sends its committed
                 columns (witness, fixed) and each base column of every H at r[:n_d] (the common-point opening
                 binds packed slots only if their claims precede the coordinates of their packing coefficients);
                 each is uniform in Fq when its padding rows' eq(r, .) coefficients span Fq over F_p (>= 64 rows
                 over >= 6 free variables, inert or extended); the verifier evaluates the statement columns
                 itself and checks the last round.
  commitment     zk/recur/zkpcs.py: the fixed columns (public, in the verification key), the witness columns
                 and the H base columns (hiding) in one common-point opening (PointPCS) at (r, 0); g's
                 coefficients in their own small vector (PCS with F_p^8 masks), opened at _gclaim's points.

hash           the layer's own transcript and Merkle trees are BLAKE3 (HASH; transcript() makes the transcript):
                 no circuit verifies this layer, so the hash costs nothing in a circuit, and the layer's hiding
                 (salted leaves) and its own binding and Fiat-Shamir do not rest on Poseidon2.  The circuit it
                 proves still checks a Poseidon2 proof (run with ZK_HASH=poseidon2).  ZK_ZKL_HASH=poseidon2: the
                 layer hashes with Poseidon2 instead (comparison runs)."""
import os
import numpy as np
import torch
from ..field import P, Ext
from ..fe import fe
from ..ext import gops
from ..gkr import NBETA, tuple_coefs
from ..sumcheck import FULL
from .. import domain as dm
from . import layer, zkpcs
from .zkpcs import rand_field

D = 4
HASH = os.environ.get("ZK_ZKL_HASH", "blake3")      # the layer's own hash (transcript and Merkle trees)
assert HASH in ("blake3", "poseidon2"), HASH
G_LOOK = 8                  # lookups per committed fraction column
NPADB = 6                   # 2^NPADB padding rows of a domain that is not extended
INV2 = (P + 1) // 2


def _deg(p):
    return p.degree() if p is not None else 0


class ZDom:
    """A domain in zero-knowledge form (structure only)."""

    def __init__(self, d, ext):
        assert d.K == 1 and all(c.kind == FULL for c in d.cols), f"zkl: {d.name}: FULL columns, one block"
        for p in list(d.constraints) + [q for lk in d.lookups for q in (lk[0], *lk[1], lk[2]) if q is not None]:
            assert all(i >= 0 for k in p.t for i in k), f"zkl: {d.name}: layer parameters"
        self.d, self.name, self.ext = d, d.name, bool(ext)
        # padding rows: an inert domain's last 2^NPADB rows (top t bits all one); an extended domain gets
        # n = max(d.n, NPADB) + 1 variables and every row from 2^d.n on (at least the upper half: >= NPADB free
        # variables, which the claims' uniformity needs, paper lemma "uniform evaluations")
        self.n = max(d.n, NPADB) + 1 if ext else d.n
        self.t = None if ext else d.n - NPADB
        self.p0 = 1 << d.n if ext else (1 << d.n) - (1 << NPADB)    # the first padding row
        assert ext or d.n >= NPADB + 2, f"zkl: {d.name}: too small to pad in place"
        self.roles = [layer._role(d, c) for c in d.cols]
        L = len(d.lookups)
        self.groups = [list(range(i, min(i + G_LOOK, L))) for i in range(0, L, G_LOOK)]
        self.claimed = [i for i, r in enumerate(self.roles) if r != "s"]        # finals sent
        dens = [max(_deg(t), *(_deg(v) for v in vs)) if vs else _deg(t) for t, vs, _ in d.lookups]
        nums = [_deg(num) if num is not None else 0 for _, _, num in d.lookups]
        gdeg = 0
        for g in self.groups:
            sd = sum(dens[l] for l in g)
            gdeg = max(gdeg, 1 + sd, *(nums[l] + sd - dens[l] for l in g))
        self.deg = 2 + max([_deg(c) for c in d.constraints] + [gdeg, 0])

    def sel(self, pt, F):
        """sel at pt (list of Fq tuples): inert, 1 - prod of the top t coordinates; extended, the indicator of
        rows below 2^d.n, prod_{i >= d.n} (1 - x_i)."""
        pr = F.one
        if self.ext:
            for x in pt[self.d.n:self.n]:
                pr = F.mul(pr, F.sub(F.one, x))
            return pr
        for x in pt[self.n - self.t:]:
            pr = F.mul(pr, x)
        return F.sub(F.one, pr)


def _subst(poly, known):
    """poly with the known columns' values substituted: {monomial of the other columns: coef}."""
    rest = {}
    for mono, coef in poly.t.items():
        cc, left = coef, []
        for i in mono:
            if i in known:
                cc = cc * known[i] % P
            else:
                left.append(i)
        rest[tuple(left)] = (rest.get(tuple(left), 0) + cc) % P
    return {k: v for k, v in rest.items() if v}


def _inert(d, spec=None):
    """Every lookup numerator vanishes on the last 2^NPADB rows for any witness that satisfies the constraints,
    given the fixed columns (a constraint that reduces to c w^k forces the witness column w to zero)."""
    if d.n < NPADB + 2:
        return False
    fixed = {}
    for i, c in enumerate(d.cols):
        if layer._role(d, c) == "f":
            a = c.data.cpu().numpy() if torch.is_tensor(c.data) else np.asarray(c.data)
            fixed[i] = np.asarray(a, dtype=np.int64) % P
    N = 1 << d.n
    if any(num is None for _, _, num in d.lookups):
        return False
    for i, c in enumerate(d.cols):           # statement data on a padding row would go unchecked (sel = 0 there)
        if layer._role(d, c) == "s":
            sd = None if spec is None else spec.get((d.name, c.name))
            if isinstance(sd, tuple):            # rows the statement can fill, for every statement (2026-11-23 audit)
                if np.any(np.asarray(sd[0], dtype=np.int64) >= N - (1 << NPADB)):
                    return False
                continue
            a = sd if sd is not None else (c.data.cpu().numpy() if torch.is_tensor(c.data) else np.asarray(c.data))
            if np.any(np.asarray(a, dtype=np.int64)[N - (1 << NPADB):] % P):
                return False
    for row in range(N - (1 << NPADB), N):
        known = {i: int(v[row]) for i, v in fixed.items()}
        while True:
            new = {}
            for c in d.constraints:
                r = _subst(c, known)
                if len(r) == 1:
                    (mono,) = r
                    if mono and len(set(mono)) == 1:
                        new[mono[0]] = 0
            new = {k: v for k, v in new.items() if k not in known}
            if not new:
                break
            known.update(new)
        if any(_subst(num, known) for _, _, num in d.lookups):
            return False
    return True


class Shape:
    """The proof's shapes: domains, the global variable count, the round degree, the vectors."""

    def __init__(self, doms, ext):
        self.zd = [ZDom(d, e) for d, e in zip(doms, ext)]
        self.NV = max(z.n for z in self.zd)
        self.DG = max(z.deg for z in self.zd)
        self.kb = max(1, self.DG.bit_length())             # g_j: 2^kb coefficient slots (DG + 1 used)
        self.jb = max(1, (4 * self.NV - 1).bit_length())
        self.ng = self.kb + self.jb
        self.wslots, self.fslots, self.hslots = [], [], []
        for di, z in enumerate(self.zd):
            for i in z.claimed:
                (self.wslots if z.roles[i] == "w" else self.fslots).append((di, i))
            for k in range(len(z.groups)):
                for b in range(D):
                    self.hslots.append((di, k, b))
        wsz = [self.zd[di].n for di, _ in self.wslots]
        fsz = [self.zd[di].n for di, _ in self.fslots]
        hsz = [self.zd[di].n for di, _, _ in self.hslots]
        # one point: data columns of 2^NV entries (every claim is at a prefix of the sumcheck's point r)
        self.L = self.NV + 1
        assert self.L <= zkpcs.LMAX, f"zkl: NV = {self.NV} needs columns of 2^{self.L} > 2^{zkpcs.LMAX}"
        self.vecs = {"F": zkpcs.PVec("F", fsz, False, self.L), "W": zkpcs.PVec("W", wsz, True, self.L),
                     "H": zkpcs.PVec("H", hsz, True, self.L)}
        # the Libra slot: claims at other points (_gclaim), its own small opening with F_p^8 masks
        self.LG = zkpcs.Vec.need([self.ng], True)
        self.gvec = zkpcs.Vec("G", [self.ng], True, self.LG)
        self.windex = {s: i for i, s in enumerate(self.wslots)}
        self.findex = {s: i for i, s in enumerate(self.fslots)}
        self.hindex = {s: i for i, s in enumerate(self.hslots)}

    def pcs(self, tr, prover, **kw):
        pc = zkpcs.PointPCS(tr, prover, self.L, **kw)
        for v in self.vecs.values():
            pc.add(zkpcs.PVec(v.name, v.sizes, v.hidden, v.L))
        return pc

    def gpcs(self, tr, prover, **kw):
        pc = zkpcs.PCS(tr, prover, self.LG, **kw)
        pc.add(zkpcs.Vec("G", [self.ng], True, self.LG))
        return pc


# ---------------------------------------------------------------------------------------------- arithmetic
class _TOps:
    """Fq arithmetic on device tensors (4, N) int32."""

    def __init__(self):
        self.G = gops(D)

    def add(self, a, b):
        return ((a.to(torch.int64) + b.to(torch.int64)) % P).to(torch.int32)

    def sub(self, a, b):
        return ((a.to(torch.int64) - b.to(torch.int64)) % P).to(torch.int32)

    def mul(self, a, b):
        return self.G.mul(a.contiguous(), b.contiguous())

    def smul(self, a, c):
        return self.G.scale(a.contiguous(), np.asarray(c, dtype=np.int64))

    def bmul(self, a, k):
        return a if k == 1 else ((a.to(torch.int64) * int(k)) % P).to(torch.int32)

    def cadd(self, a, c):
        cc = torch.from_numpy(np.asarray(c, dtype=np.int64) % P).to(a.device).view(D, 1)
        return ((a.to(torch.int64) + cc) % P).to(torch.int32)

    def const(self, c, like):
        return self.cadd(torch.zeros_like(like), c)


class _VOps:
    """Fq arithmetic on tuples (the verifier)."""

    def __init__(self):
        self.F = fe(D)

    def add(self, a, b):
        return self.F.add(a, b)

    def sub(self, a, b):
        return self.F.sub(a, b)

    def mul(self, a, b):
        return self.F.mul(a, b)

    def smul(self, a, c):
        return self.F.mul(a, self.F.c(c))

    def bmul(self, a, k):
        return self.F.smul(a, k)

    def cadd(self, a, c):
        return self.F.add(a, self.F.c(c))

    def const(self, c, like):
        return self.F.c(c)


def _peval(ops, poly, V, like):
    acc, const = None, 0
    for mono, coef in poly.t.items():
        if not mono:
            const = (const + coef) % P
            continue
        m = V[mono[0]]
        for i in mono[1:]:
            m = ops.mul(m, V[i])
        t = ops.bmul(m, coef)
        acc = t if acc is None else ops.add(acc, t)
    c = np.eye(D, 1, dtype=np.int64)[:, 0] * const
    return ops.const(c, like) if acc is None else (ops.cadd(acc, c) if const else acc)


def _fracs(ops, z, V, Zc, bco, like):
    """Per group: (numerator sum_l num_l prod_{j != l} den_j, denominator prod_l den_l)."""
    out = []
    one = np.eye(D, 1, dtype=np.int64)[:, 0]
    for g in z.groups:
        dens, nums = [], []
        for l in g:
            tag, vals, num = z.d.lookups[l]
            q = ops.sub(ops.const(Zc, like), _peval(ops, tag, V, like))
            for i, v in enumerate(vals):
                if v.t:
                    q = ops.sub(q, ops.smul(_peval(ops, v, V, like), bco[i]))
            dens.append(q)
            nums.append(_peval(ops, num, V, like) if num is not None else ops.const(one, like))
        pre = [None] * len(g)
        acc = None
        for i in range(len(g)):
            pre[i] = acc
            acc = dens[i] if acc is None else ops.mul(acc, dens[i])
        den, suf, numer = acc, None, None
        for i in range(len(g) - 1, -1, -1):
            others = pre[i] if suf is None else (suf if pre[i] is None else ops.mul(pre[i], suf))
            t = nums[i] if others is None else ops.mul(nums[i], others)
            numer = t if numer is None else ops.add(numer, t)
            suf = dens[i] if suf is None else ops.mul(suf, dens[i])
        out.append((numer, den))
    return out


def _F(ops, z, V, Hs, eqv, selv, gam, lam, Zc, bco, like):
    """F_d at the given values: eq sel (sum gamma C + sum gamma' (H den - num)) + lam sel sum H."""
    acc = None
    for i, c in enumerate(z.d.constraints):
        t = ops.smul(_peval(ops, c, V, like), gam[:, i])
        acc = t if acc is None else ops.add(acc, t)
    nc = len(z.d.constraints)
    hs = None
    for k, (numer, den) in enumerate(_fracs(ops, z, V, Zc, bco, like)):
        rk = ops.sub(ops.mul(Hs[k], den), numer)
        t = ops.smul(rk, gam[:, nc + k])
        acc = t if acc is None else ops.add(acc, t)
        hs = Hs[k] if hs is None else ops.add(hs, Hs[k])
    out = None
    if acc is not None:
        out = ops.mul(ops.mul(eqv, selv), acc)
    if hs is not None:
        t = ops.smul(ops.mul(selv, hs), lam)
        out = t if out is None else ops.add(out, t)
    return out if out is not None else ops.const(np.zeros(D, dtype=np.int64), like)


# ---------------------------------------------------------------------------------------------- setup
def _data(c):
    a = c.data
    from .lazycol import is_lazy
    if torch.is_tensor(a) or is_lazy(a):                # a lazy column (ZK_L1GPU) is generated on the device
        return a.cuda()
    return torch.from_numpy(np.ascontiguousarray(np.asarray(a))).cuda()


def _col(z, i, rand):
    """Column i of z (int32 device, 2^n): extended by zeros, its padding rows random when rand."""
    x = _data(z.d.cols[i]).reshape(-1).to(torch.int64) % P
    x = x.to(torch.int32)
    if z.ext:
        x = torch.cat([x, torch.zeros((1 << z.n) - x.numel(), dtype=x.dtype, device=x.device)])
    if rand:
        x = x.clone()
        x[z.p0:] = rand_field((1 << z.n) - z.p0)
    return x


def transcript(msgs=None, hash=None):
    """The layer's transcript (prover; verifier with the proof's messages msgs), hashing with HASH."""
    from ..transcript import Transcript
    return Transcript(b"zkl", D, msgs=msgs, hash=hash or HASH)


def _enc(x):
    """A canonical byte encoding of the key's parts (ints, strings, bytes, arrays, tuples, lists, dicts, None)."""
    if x is None or isinstance(x, (bool, int, str, float)):
        return repr(x).encode() + b";"
    if isinstance(x, (bytes, bytearray)):
        return b"B" + len(x).to_bytes(8, "little") + bytes(x)
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x.astype(np.int64) if x.dtype.kind in "iub" else x)
        return b"A" + repr((str(a.dtype), a.shape)).encode() + a.tobytes()
    if isinstance(x, dict):
        items = sorted(((_enc(k), _enc(v)) for k, v in x.items()))
        return b"D" + len(items).to_bytes(8, "little") + b"".join(k + v for k, v in items)
    if isinstance(x, (tuple, list)):            # distinct tags: verify treats a tuple and a list differently
        return (b"T" if isinstance(x, tuple) else b"L") + len(x).to_bytes(8, "little") + b"".join(_enc(v) for v in x)
    if isinstance(x, (np.integer,)):
        return _enc(int(x))
    raise TypeError(f"zkl key: cannot encode {type(x).__name__}")


def _poly(p):
    return sorted((tuple(int(i) for i in k), int(v)) for k, v in p.t.items())


def structure(doms, stmt_cols):
    """sha256 of what the verifier takes besides the key's commitments: every domain's columns (name, kind, size,
    role), constraints, lookups and padding-independent structure, and the statement spec (outer.build), so
    that a client holding the key's digest needs no other trusted input (2026-11-22 audit)."""
    import hashlib
    h = hashlib.sha256(b"zkl-structure|")
    for d in doms:
        h.update(_enc((d.name, d.n, d.K, bool(d.merge),
                       [(c.name, int(c.kind), int(c.c), bool(c.shared), c.role) for c in d.cols],
                       [_poly(p) for p in d.constraints],
                       [(_poly(t), [_poly(v) for v in vs], None if num is None else _poly(num)) for t, vs, num in d.lookups],
                       [bool(x) for x in d.dyn])))
    h.update(_enc(stmt_cols))
    return h.digest()


# proof of work before the final layer's LogUp challenges: 2D/|Fq| with D < 2^26 is 2^-96.95 per attempt; 14 bits give
# 110.95 (paper-zk tab:budget, final layer: "LogUp challenges (Z, beta), D < 2^26, 14-bit proof of work", 110.9 bits;
# unique-decoding regime, no list factor: docs/spec-2026-11-24-list-size.md).  setup() counts D (logup_slots) and
# refuses a circuit with D >= LOGUP_D_BOUND (docs/spec-2026-11-30-setup-asserts.md).
LOGUP_GRIND = 14
LOGUP_D_BOUND = 1 << 26                 # D < 2^26 lookup slots
LOGUP_TARGET = 110.9                    # bits of the budget row
if layer.logup_bits(LOGUP_D_BOUND - 1, LOGUP_GRIND) < LOGUP_TARGET:
    raise RuntimeError("zkl: LOGUP_D_BOUND does not meet LOGUP_TARGET")
LOGUP_LAST = [None]                     # the last setup's (D, bits) (tests; the setup log line)


def logup_slots(S):
    """D of the final layer's LogUp identity: every lookup of every domain on each of its 2^n rows in
    zero-knowledge form (padding rows included, whose terms sel removes), an upper bound on its distinct tuples; at
    most two per entry of the fraction base columns (G_LOOK = 8 lookups per 4 base columns)."""
    return sum(len(z.d.lookups) << int(z.n) for z in S.zd)


def check_shape(S, log=None):
    """The final layer's setup-time soundness checks on its shape: the LogUp tuple bound (D < LOGUP_D_BOUND, at
    least LOGUP_TARGET bits with LOGUP_GRIND; layer.LogUpBoundError) and the commitment's fold layout (GP4 for the
    single-length openings of zkpcs: L_f = L - FLOG >= 2 for the main opening and the Libra opening, which starts at
    level 1; gpcs.GPCSError).  Returns (D, bits)."""
    from .. import gpcs
    LOGUP_LAST[0] = None
    out = layer.check_logup_bound(logup_slots(S), LOGUP_D_BOUND - 1, LOGUP_TARGET, LOGUP_GRIND, "final layer", log)
    for L, start in ((S.L, 0), (S.LG, 1)):
        FL = L - zkpcs.FLOG
        gpcs.check_fold_plan(L, [], FL, gpcs.oracle_levels(FL, start), {}, start=start, flog=zkpcs.FLOG)
    LOGUP_LAST[0] = out
    return out


def _params(pcs_kw):
    """The soundness parameters, fixed in the key (the verifier does not take them from its environment)."""
    return dict(queries=int(pcs_kw.get("queries", zkpcs.QUERIES)), grind=int(pcs_kw.get("grind", zkpcs.GRIND)),
                R=zkpcs.R, logup_grind=int(LOGUP_GRIND), nbeta=int(NBETA))


def check_floor(vk):
    """A client's check that the key's soundness parameters meet the paper's budget (rate 1/2^R, R = 3: 89 queries,
    a 30-bit proof of work, 14-bit LogUp grinding): raises ValueError below it."""
    pr = vk["params"]
    q_min = zkpcs.QUERIES if pr["R"] == zkpcs.R else None
    if q_min is None or pr["queries"] < q_min or pr["grind"] < 30 or pr["logup_grind"] < LOGUP_GRIND:
        raise ValueError(f"zkl: the key's parameters {pr} are below the soundness budget")


def _key_params(vk, pcs_kw):
    """The key's parameters as PCS keywords; a caller's keywords or this process's constants must agree."""
    pr = vk["params"]
    for k in ("queries", "grind"):
        if k in pcs_kw and int(pcs_kw[k]) != pr[k]:
            raise ValueError(f"zkl: {k} {pcs_kw[k]} differs from the verification key's {pr[k]}")
    if pr["R"] != zkpcs.R or pr["nbeta"] != int(NBETA):     # (nx: checked by verify)
        raise ValueError(f"zkl: the verification key's rate / beta count differ from this build's")
    return dict(queries=pr["queries"], grind=pr["grind"]), pr["logup_grind"]


def _vk_bind(tr, vk):
    """The transcript must hash as the verification key's commitment does, and absorbs the whole key (its hash,
    the padding decisions, the fixed vector's cap, the soundness parameters and the structure digest) before
    anything else, so that every challenge depends on the key: a prover cannot choose among keys (shapes,
    client positions) after seeing challenges."""
    h = "poseidon2" if tr.p2 else "blake3"
    if vk.get("hash", "poseidon2") != h:
        raise ValueError(f"zkl: the transcript hashes with {h}, the verification key with {vk.get('hash', 'poseidon2')}")
    tr.absorb(b"zkl-vk|" + key_digest(vk))


def key_digest(vk):
    """sha256 of the whole verification key: what a client obtains from a trusted source (per model release,
    policy, shape and client position) and checks the key it is given against."""
    import hashlib
    ext = [bool(e) for e in vk["ext"]]
    return hashlib.sha256(_enc((vk["hash"], ext, bytes(vk["fcap"]), vk["params"], vk["struct"]))).digest()


def setup(doms, hash=None, spec=None, nx=None, checked=None, **pcs_kw):
    """The verification key: the padding decision per domain, the fixed vector's commitment and its hash, the
    soundness parameters (pcs_kw: queries, grind) and the digest of the domains' structure and the statement spec
    (structure(); spec: outer.build's, as the verifier will be given it).  Refuses a circuit that breaks the
    hypotheses (H5) of the per-tuple LogUp lemma (writers.check: one live writer per memory identifier, fewer than p
    reads per identifier and lookups per table tag; docs/spec-2026-11-29-k8-qwen.md); the padding rows this layer adds
    are gated by sel in every lookup, so the identity's terms are those of doms.

    checked: None (the check runs first, before the commitment), or a dict {key_digest: writer-check digest} of the
    keys this code has already checked (scripts/outer_cached keeps it per shape and client, refused under another
    code identity).  Then the key is made first and the check runs only when its digest is not in checked, and is
    added to it.  The check reads only what the key binds: the fixed columns (fcap), the domains' structure, the
    constraints and lookups and the statement spec (struct), never the witness or the statement's values, and
    key_digest is what a client trusts as the whole verifier circuit; so a key with a digest in checked is the
    circuit that passed (docs/spec-2026-11-29-zkl-kept-check.md)."""
    from ..transcript import Transcript
    from . import writers
    if checked is None:
        writers.check(doms, stmt=spec, log=lambda m: print(m, flush=True))
    hash = hash or HASH
    ext = [not _inert(d, spec) for d in doms]
    S = Shape(doms, ext)
    check_shape(S, log=lambda m: print(m, flush=True))       # LogUp tuple bound and fold layout (every setup)
    pc = S.pcs(Transcript(b"zkl-setup", D, hash=hash), True,       # the key's query count for the layout checks
               **{k: pcs_kw[k] for k in ("queries", "grind") if k in pcs_kw})
    cap = pc.commit("F", [_col(S.zd[di], i, False) for di, i in S.fslots], send=False)
    params = _params(pcs_kw)
    if nx is not None:                      # rows of the public input X (m, 4): fixed by the key
        params["nx"] = int(nx)
    vk = {"ext": ext, "fcap": cap, "hash": hash, "params": params, "struct": structure(doms, spec)}
    if checked is not None:
        kd = key_digest(vk)
        if kd in checked:
            writers.LAST[:] = [None, checked[kd]]
            print(f"[writers] final-layer key {kd.hex()[:16]}: passed the check when this code first made it "
                  f"(kept record, summary {checked[kd][:16]}); not re-run", flush=True)
        else:
            writers.check(doms, stmt=spec, log=lambda m: print(m, flush=True))
            if not writers.LAST[1]:
                raise RuntimeError("zkl.setup: the writer check left no digest")
            checked[kd] = writers.LAST[1]
    return vk


# ---------------------------------------------------------------------------------------------- prover
def _f4inv(ops, x):
    """x^(p^4 - 2) on device tensors."""
    e = P ** D - 2
    res, base = None, x
    while e:
        if e & 1:
            res = base if res is None else ops.mul(res, base)
        e >>= 1
        if e:
            base = ops.mul(base, base)
    return res


def _mask_poly(c, j, X, F):
    """g_j(X) = sum_k c[j, k] X^k (c: (NV, DG + 1, 4))."""
    acc = F.zero
    for k in range(c.shape[1] - 1, -1, -1):
        acc = F.add(F.mul(acc, X), F.c(c[j, k]))
    return acc


def prove(tr, doms, vk, X, **pcs_kw):
    """doms: the circuit's domains with their witness; vk: setup(doms); X: the public input (m, 4)."""
    F, ops = fe(D), _TOps()
    _vk_bind(tr, vk)
    G4 = ops.G
    tr.send(np.asarray(X, dtype=np.int64).reshape(-1, D))
    S = Shape(doms, vk["ext"])
    NV, DG = S.NV, S.DG
    pcs_kw, lgrind = _key_params(vk, pcs_kw)
    pc = S.pcs(tr, True, **pcs_kw)
    cols = {}
    for di, z in enumerate(S.zd):
        for i in range(len(z.d.cols)):
            cols[(di, i)] = _col(z, i, z.roles[i] == "w")
    assert pc.commit("F", [cols[s] for s in S.fslots], send=False) == vk["fcap"], "zkl: fixed columns"
    # Libra mask: coefficients c[j, k] (Fq), degree DG, as 4 base vectors in the slot layout
    cm = rand_field(NV * (DG + 1) * D).cpu().numpy().view(np.uint32).astype(np.int64).reshape(NV, DG + 1, D)
    gs = np.zeros((4 * NV) << S.kb, dtype=np.int64)
    for j in range(NV):
        for b in range(D):
            gs[((4 * j + b) << S.kb):((4 * j + b) << S.kb) + DG + 1] = cm[j, :, b]
    gslot = torch.from_numpy(np.concatenate([gs, np.zeros((1 << S.ng) - gs.size, dtype=np.int64)])
                             .astype(np.uint32).view(np.int32)).cuda()
    pc.commit("W", [cols[s] for s in S.wslots])
    gpc = S.gpcs(tr, True, **pcs_kw)
    gpc.commit("G", [gslot])
    tr.grind_bytes(lgrind)
    Zc = tr.challenge()
    beta = tr.challenge(NBETA)
    bco = tuple_coefs(beta, max([z.d.arity() for z in S.zd] + [1]))
    # committed fractions
    Hs = {}
    for di, z in enumerate(S.zd):
        if not z.groups:
            continue
        V = {i: G4.from_base(cols[(di, i)]) for i in range(len(z.d.cols))}
        like = V[0]
        npad = (1 << z.n) - z.p0
        for k, (numer, den) in enumerate(_fracs(ops, z, V, Zc, bco, like)):
            h = ops.mul(numer, _f4inv(ops, den))
            h = h.clone()
            h[:, -npad:] = rand_field(D * npad).reshape(D, npad)
            Hs[(di, k)] = h
    pc.commit("H", [Hs[(di, k)][b].contiguous() for di, k, b in S.hslots])
    Hbase = {key: h.clone() for key, h in Hs.items()}          # for the per-base-column claims at r
    gam = [tr.challenge(max(1, len(z.d.constraints) + len(z.groups))) for z in S.zd]
    lam = tr.challenge()
    tau = tr.challenge(NV)
    G = F.zero
    for j in range(NV):
        G = F.add(G, F.add(_mask_poly(cm, j, F.zero, F), _mask_poly(cm, j, F.one, F)))
    G = F.smul(G, pow(2, NV - 1, P))
    tr.send(np.array(G, dtype=np.int64).reshape(1, D))
    rho = F.c(tr.challenge())
    # sumcheck tables per domain, stacked (4, K, 2^n): columns, H groups, eq(tau), sel
    tabs, fast = [], []
    for di, z in enumerate(S.zd):
        sel = torch.ones(1 << z.n, dtype=torch.int32, device="cuda")
        sel[z.p0:] = 0
        parts = [G4.from_base(cols.pop((di, i))) for i in range(len(z.d.cols))] + \
            [Hs.pop((di, k)) for k in range(len(z.groups))] + [G4.eq_table(tau[:, :z.n]), G4.from_base(sel)]
        tabs.append(torch.stack(parts, dim=1).contiguous())
        del parts
        fz = _Fast(z, gam[di], lam, Zc, bco)
        nc = len(z.d.constraints)
        fz.gk = [F.c(gam[di][:, nc + k]) for k in range(len(z.groups))]
        fast.append(fz)
    del cols
    pts = np.arange(DG + 1, dtype=np.int64)
    fins = [None] * len(S.zd)
    pv = {"W": [None] * len(S.wslots), "F": [None] * len(S.fslots), "H": [None] * len(S.hslots)}
    rs = []
    claim = F.mul(rho, G)
    gpre = F.zero                                       # sum_{i<j} g_i(r_i)
    gsum = [F.add(_mask_poly(cm, j, F.zero, F), _mask_poly(cm, j, F.one, F)) for j in range(NV)]
    for j in range(NV):
        acc = [F.zero] * (DG + 1)
        for di, z in enumerate(S.zd):
            if j < z.n:
                for x, v in enumerate(fast[di].round(tabs[di], pts)):
                    acc[x] = F.add(acc[x], v)
            else:
                c = F.smul(fins[di], pow(INV2, j - z.n + 1, P))
                acc = [F.add(a, c) for a in acc]
        later = F.zero
        for i in range(j + 1, NV):
            later = F.add(later, gsum[i])
        for x in range(DG + 1):
            m = F.smul(F.add(gpre, _mask_poly(cm, j, F.base(x), F)), pow(2, NV - j - 1, P))
            if j < NV - 1:
                m = F.add(m, F.smul(later, pow(2, NV - j - 2, P)))
            acc[x] = F.add(acc[x], F.mul(rho, m))
        assert F.add(acc[0], acc[1]) == claim, f"zkl: round {j}"
        tr.send(np.array(acc, dtype=np.int64))
        r = tr.challenge()
        rs.append(r)
        claim = F.lagrange(acc, F.c(r))
        gpre = F.add(gpre, _mask_poly(cm, j, F.c(r), F))
        for di, z in enumerate(S.zd):
            if j < z.n:
                T = tabs[di]
                K, m2 = T.shape[1], T.shape[2]
                tabs[di] = G4.fold(T.reshape(D, K * m2), r).reshape(D, K, m2 // 2)
                if j == z.n - 1:
                    fins[di] = F.c(G4.to_host(fast[di].F_of(tabs[di]))[:, 0])
                    # the domain's claims at r[:n], sent now: before r_n, ..., r_{NV-1}, on which the
                    # common-point opening's packing coefficients of its slots depend (paper, lemma "packed claims")
                    tv = G4.to_host(tabs[di][:, :, 0])
                    vals = [tv[:, i] for i in z.claimed]
                    rpre = np.stack(rs, axis=1)
                    for k in range(len(z.groups)):         # each base column of H_k at r (uniform: its padding)
                        h = Hbase.pop((di, k))
                        vals += [np.asarray(G4.mle(h[b].contiguous(), rpre), dtype=np.int64) for b in range(D)]
                    vals = tr.send(np.array(vals, dtype=np.int64).reshape(-1, D))
                    _point_vals(S, di, z, vals, pv)
    rr = np.stack(rs, axis=1)
    gr = F.zero
    for j in range(NV):
        gr = F.add(gr, _mask_poly(cm, j, F.c(rr[:, j]), F))
    tr.send(np.array(gr, dtype=np.int64).reshape(1, D))
    del tabs
    pc.open_point(rr, pv)
    gpc.open({"G": [_gclaim(S, rr, np.array(gr, dtype=np.int64))]})


# ---------------------------------------------------------------------------------------------- fast rounds
_SPMV = r"""
#define P 0x7f000001ull
// out[r, k, i] = const[r, k] + sum_t sum_j M_t[k, j] V[j, col_t, i] (Fq values as 4 base coordinates; M_t the
// 4x4 matrix of multiplying by row r's coefficient of column col_t)
extern "C" __global__ void f4_spmv(const long long* rowptr, const int* cols, const unsigned* coef,
                                   const unsigned* cst, const unsigned* V, long long K, long long N,
                                   unsigned* out, long long nrows) {
    long long tot = nrows * N;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < tot;
         idx += (long long)gridDim.x * blockDim.x) {
        long long r = idx / N, i = idx - r * N;
        unsigned long long acc[4];
        for (int k = 0; k < 4; k++) acc[k] = cst[r * 4 + k];
        for (long long t = rowptr[r]; t < rowptr[r + 1]; t++) {
            long long c = cols[t];
            unsigned long long v[4];
            for (int j = 0; j < 4; j++) v[j] = V[(j * K + c) * N + i];
            const unsigned* m = coef + t * 16;
            for (int k = 0; k < 4; k++) {
                unsigned long long a = 0;
                for (int j = 0; j < 4; j++) a += (m[k * 4 + j] * v[j]) % P;
                acc[k] = (acc[k] + a) % P;
            }
        }
        for (int k = 0; k < 4; k++) out[(r * 4 + k) * N + i] = (unsigned)acc[k];
    }
}
"""
_SPK = []


def _spmv_kernel():
    if not _SPK:
        import cupy as cp
        _SPK.append(cp.RawModule(code=_SPMV).get_function("f4_spmv"))
    return _SPK[0]


def _mulmat(F, w):
    """The 4x4 matrix of x -> w x on base coordinates (column j: w e_j)."""
    return np.array([F.mul(F.c(w), F.c(np.eye(D, dtype=np.int64)[:, j])) for j in range(D)], dtype=np.int64).T


def _lin(poly):
    """(constant, {column: coefficient}, [(monomial, coefficient)] of degree >= 2)."""
    c, lin, nl = 0, {}, []
    for mono, v in poly.t.items():
        if not mono:
            c = (c + v) % P
        elif len(mono) == 1:
            lin[mono[0]] = (lin.get(mono[0], 0) + v) % P
        else:
            nl.append((mono, v))
    return c, lin, nl


class _Fast:
    """F_d of one domain on stacked tables V (4, K, N): columns, then H groups, eq, sel.  Every linear part
    (the gamma-combined constraints, the lookup denominators and numerators) is one sparse product
    (f4_spmv); monomials of degree >= 2 and the group products use the Fq kernels."""

    def __init__(self, z, gam, lam, Zc, bco):
        F = fe(D)
        self.z, self.F, self.G, self.lam = z, F, gops(D), F.c(lam)
        self.nc, self.ng = len(z.d.cols), len(z.groups)
        rows = []                                      # per row: (const Fq, {col: Fq coef}), nonlinear [(mono, Fq)]
        # 0: sum_i gamma_i C_i
        cst, lin, nl = F.zero, {}, {}
        for i, cp_ in enumerate(z.d.constraints):
            g = F.c(gam[:, i])
            c0, l0, n0 = _lin(cp_)
            cst = F.add(cst, F.smul(g, c0))
            for col, v in l0.items():
                lin[col] = F.add(lin.get(col, F.zero), F.smul(g, v))
            for mono, v in n0:
                nl[mono] = F.add(nl.get(mono, F.zero), F.smul(g, v))
        rows.append((cst, lin, list(nl.items())))
        one = F.one
        for tag, vals, num in z.d.lookups:            # denominators Z - tag - sum_i bco_i v_i
            c0, l0, n0 = _lin(tag)
            cst, lin, nl = F.sub(F.c(Zc), F.base(c0)), {k: F.neg(F.base(v)) for k, v in l0.items()}, \
                {m: F.neg(F.base(v)) for m, v in n0}
            for i, v in enumerate(vals):
                if not v.t:
                    continue
                bi = F.c(bco[i])
                c1, l1, n1 = _lin(v)
                cst = F.sub(cst, F.smul(bi, c1))
                for col, x in l1.items():
                    lin[col] = F.sub(lin.get(col, F.zero), F.smul(bi, x))
                for mono, x in n1:
                    nl[mono] = F.sub(nl.get(mono, F.zero), F.smul(bi, x))
            rows.append((cst, lin, list(nl.items())))
        for _, _, num in z.d.lookups:                 # numerators
            if num is None:
                rows.append((one, {}, []))
                continue
            c0, l0, n0 = _lin(num)
            rows.append((F.base(c0), {k: F.base(v) for k, v in l0.items()}, [(m, F.base(v)) for m, v in n0]))
        self.nl = [r[2] for r in rows]
        rp, cols, coef, cst = [0], [], [], []
        for c0, lin, _ in rows:
            for col, w in sorted(lin.items()):
                cols.append(col)
                coef.append(_mulmat(F, w).reshape(-1))
            rp.append(len(cols))
            cst.append(c0)
        dev = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a).astype(dt)).cuda()
        self.rp = dev(np.array(rp), np.int64)
        self.cols = dev(np.array(cols or [0]), np.int32)
        self.coef = dev(np.array(coef or [np.zeros(16)]) % P, np.uint32).view(torch.int32)
        self.cst = dev(np.array(cst, dtype=np.int64) % P, np.uint32).view(torch.int32)
        self.nrows = len(rows)

    def _spmv(self, V):
        import cupy as cp
        K, N = V.shape[1], V.shape[2]
        out = torch.empty((self.nrows, D, N), dtype=torch.int32, device="cuda")
        tot = self.nrows * N
        c = lambda t: cp.asarray(t)
        _spmv_kernel()((min((tot + 255) // 256, 1 << 16),), (256,),
                       (c(self.rp), c(self.cols), c(self.coef), c(self.cst), c(V), np.int64(K), np.int64(N), c(out),
                        np.int64(self.nrows)))
        return out

    def _addnl(self, acc, terms, V):
        G = self.G
        for mono, w in terms:
            m = V[:, mono[0], :]
            for i in mono[1:]:
                m = G.mul(m, V[:, i, :])
            acc = G.axpy(acc, m.contiguous(), np.array(w, dtype=np.int64))
        return acc

    def F_of(self, V):
        """F_d at every point of V (4, K, N) int32 contiguous -> (4, N)."""
        z, G = self.z, self.G
        L = len(z.d.lookups)
        out = self._spmv(V)
        C = self._addnl(out[0].contiguous(), self.nl[0], V) if z.d.constraints else None
        dens = [self._addnl(out[1 + l].contiguous(), self.nl[1 + l], V) for l in range(L)]
        nums = [self._addnl(out[1 + L + l].contiguous(), self.nl[1 + L + l], V) for l in range(L)]
        ops = _TOps()
        hs = None
        for k, grp in enumerate(z.groups):
            pre, acc = [None] * len(grp), None
            for i, l in enumerate(grp):
                pre[i] = acc
                acc = dens[l] if acc is None else G.mul(acc, dens[l])
            den, suf, numer = acc, None, None
            for i in range(len(grp) - 1, -1, -1):
                l = grp[i]
                oth = pre[i] if suf is None else (suf if pre[i] is None else G.mul(pre[i], suf))
                t = nums[l] if oth is None else G.mul(nums[l], oth)
                numer = t if numer is None else ops.add(numer, t)
                suf = dens[l] if suf is None else G.mul(suf, dens[l])
            Hk = V[:, self.nc + k, :]
            rk = ops.sub(G.mul(Hk, den), numer)
            g2 = np.asarray(self.gk[k], dtype=np.int64)
            C = G.scale(rk, g2) if C is None else G.axpy(C, rk, g2)
            hs = Hk.contiguous() if hs is None else ops.add(hs, Hk)
        eq, sel = V[:, self.nc + self.ng, :], V[:, self.nc + self.ng + 1, :]
        res = None
        if C is not None:
            res = G.mul(G.mul(eq, sel), C)
        if hs is not None:
            t = G.scale(G.mul(sel, hs), np.asarray(self.lam, dtype=np.int64))
            res = t if res is None else ops.add(res, t)
        return res if res is not None else torch.zeros((D, V.shape[2]), dtype=torch.int32, device="cuda")

    def round(self, T, pts):
        """The round polynomial at pts from the stacked tables T (4, K, 2m) bound so far."""
        F = self.F
        npts, m = len(pts), T.shape[2] // 2
        ch = max(1, (1 << 18) // npts)
        tot = torch.zeros((D, npts), dtype=torch.int64, device="cuda")
        ptd = torch.from_numpy(pts).cuda().view(1, 1, npts, 1)
        for a in range(0, m, ch):
            b = min(m, a + ch)
            x0 = T[:, :, 2 * a:2 * b:2].to(torch.int64)
            x1 = T[:, :, 2 * a + 1:2 * b:2].to(torch.int64)
            V = ((x0.unsqueeze(2) + ptd * ((x1 - x0) % P).unsqueeze(2)) % P).to(torch.int32)
            f = self.F_of(V.reshape(D, T.shape[1], -1).contiguous())
            tot += (f.to(torch.int64) & 0xFFFFFFFF).reshape(D, npts, b - a).sum(dim=2)
        tot = (tot % P).cpu().numpy()
        return [F.c(tot[:, x]) for x in range(npts)]


def _point_vals(S, di, z, vals, pv):
    """Slot values for the common-point opening from a domain's sent values (claimed columns, then 4 base
    values per fraction column)."""
    for j, i in enumerate(z.claimed):
        if z.roles[i] == "w":
            pv["W"][S.windex[(di, i)]] = vals[j]
        else:
            pv["F"][S.findex[(di, i)]] = vals[j]
    nc = len(z.claimed)
    for k in range(len(z.groups)):
        for b in range(D):
            pv["H"][S.hindex[(di, k, b)]] = vals[nc + D * k + b]


def _hval(F, vals):
    """H_k(r) = sum_b X^b H_k,b(r) from its base columns' values."""
    acc = F.zero
    for b in range(D):
        acc = F.add(acc, F.mul(F.c(np.eye(D, dtype=np.int64)[:, b]), F.c(vals[b])))
    return acc


def _add_claims(S, di, z, rr, vals, claims, one):
    pt = rr[:, :z.n]
    for j, i in enumerate(z.claimed):
        if z.roles[i] == "w":
            claims["W"].append(([(one, S.windex[(di, i)], pt)], vals[j]))
        else:
            claims["F"].append(([(one, S.findex[(di, i)], pt)], vals[j]))
    nc = len(z.claimed)
    for k in range(len(z.groups)):
        claims["H"].append(([(np.eye(D, dtype=np.int64)[:, b], S.hindex[(di, k, b)], pt) for b in range(D)],
                            vals[nc + k]))


def _gclaim(S, rr, gr):
    """g(r) = sum_j sum_b e_b sum_k c_b[j, k] r_j^k: per (j, b) the slot's MLE at (z(r_j), bits of 4j + b),
    z_i = r^(2^i) / (1 + r^(2^i)), times prod_i (1 + r_j^(2^i))."""
    F = fe(D)
    terms = []
    for j in range(S.NV):
        r = F.c(rr[:, j])
        zs, sc = [], F.one
        p = r
        for _ in range(S.kb):
            onep = F.add(F.one, p)
            zs.append(F.mul(p, F.inv(onep)))
            sc = F.mul(sc, onep)
            p = F.mul(p, p)
        for b in range(D):
            idx = 4 * j + b
            pt = np.array(zs + [F.base((idx >> i) & 1) for i in range(S.jb)], dtype=np.int64).T
            terms.append((np.array(F.mul(sc, F.c(np.eye(D, dtype=np.int64)[:, b])), dtype=np.int64), 0, pt))
    return terms, gr


# ---------------------------------------------------------------------------------------------- verifier
def verify(tv, vdoms, vk, stmt_cols, expected_digest=None, **pcs_kw):
    """Returns the public input X; raises ValueError.  stmt_cols: as layer.verify's (outer.build spec).
    expected_digest: the key's digest (bytes or hex) from a trusted source; a client must pass it (the key, domains
    and spec it is handed are then fixed by it), a prover checking its own proof may omit it."""
    if expected_digest is not None:
        want = expected_digest if isinstance(expected_digest, (bytes, bytearray)) else bytes.fromhex(expected_digest)
        if key_digest(vk) != bytes(want):
            raise ValueError("zkl: the verification key's digest differs from the trusted one")
    for k_, v_ in stmt_cols.items():
        if not (isinstance(v_, np.ndarray) or (isinstance(v_, tuple) and len(v_) == 2
                                                and all(isinstance(a, np.ndarray) for a in v_))):
            raise ValueError(f"zkl: statement spec entry {k_} malformed")
    F, E, ops = fe(D), Ext(D), _VOps()
    if len(vk["ext"]) != len(vdoms):
        raise ValueError("zkl: the verification key's padding decisions do not match the domains")
    if structure(vdoms, stmt_cols) != vk["struct"]:
        raise ValueError("zkl: the domains or the statement spec differ from the verification key's")
    check_shape(Shape(vdoms, vk["ext"]))            # LogUp tuple bound, fold layout: the verifier's own check
    pcs_kw, lgrind = _key_params(vk, pcs_kw)
    _vk_bind(tv, vk)
    X = tv.send(None)
    if np.ndim(X) != 2 or np.shape(X)[1] != D or ("nx" in vk["params"] and np.shape(X)[0] != vk["params"]["nx"]):
        raise ValueError("zkl: public input shape")
    S = Shape(vdoms, vk["ext"])
    NV, DG = S.NV, S.DG
    pc = S.pcs(tv, False, **pcs_kw)
    pc.commit("F", cap=np.frombuffer(vk["fcap"], dtype="<u4").reshape(-1, 8).astype(np.int64))
    pc.commit("W")
    gpc = S.gpcs(tv, False, **pcs_kw)
    gpc.commit("G")
    if not tv.verify_grind_bytes(lgrind):
        raise ValueError("zkl: LogUp grinding")
    Zc = tv.challenge()
    beta = tv.challenge(NBETA)
    bco = tuple_coefs(beta, max([z.d.arity() for z in S.zd] + [1]))
    pc.commit("H")
    gam = [tv.challenge(max(1, len(z.d.constraints) + len(z.groups))) for z in S.zd]
    lam = tv.challenge()
    tau = tv.challenge(NV)
    G = tv.send(None)
    if np.shape(G) != (1, D):
        raise ValueError("zkl: mask sum shape")
    rho = F.c(tv.challenge())
    claim = F.mul(rho, F.c(G[0]))
    rs, got = [], {}
    for j in range(NV):
        s = tv.send(None)
        if np.shape(s) != (DG + 1, D):
            raise ValueError("zkl: round shape")
        ev = [F.c(s[x]) for x in range(DG + 1)]
        if F.add(ev[0], ev[1]) != claim:
            raise ValueError(f"zkl: sumcheck round {j}")
        r = tv.challenge()
        rs.append(r)
        claim = F.lagrange(ev, F.c(r))
        for di, z in enumerate(S.zd):
            if j == z.n - 1:
                v = tv.send(None)
                if np.shape(v) != (len(z.claimed) + D * len(z.groups), D):
                    raise ValueError("zkl: claims shape")
                got[di] = v
    rr = np.stack(rs, axis=1)
    pv = {"W": [None] * len(S.wslots), "F": [None] * len(S.fslots), "H": [None] * len(S.hslots)}
    tot = F.zero
    for di, z in enumerate(S.zd):
        vals = got[di]
        pt = rr[:, :z.n]
        ptl = [F.c(pt[:, i]) for i in range(z.n)]
        V = {}
        for j, i in enumerate(z.claimed):
            V[i] = F.c(vals[j])
        for i, r in enumerate(z.roles):
            if r == "s":
                data = stmt_cols[(z.d.name, z.d.cols[i].name)]
                V[i] = layer.pub_mle(F, X, *data, pt) if isinstance(data, tuple) else F.c(layer.sparse_mle(E, data, pt))
        nc = len(z.claimed)
        Hv = [_hval(F, vals[nc + D * k:nc + D * k + D]) for k in range(len(z.groups))]
        eqv = F.eq([F.c(tau[:, i]) for i in range(z.n)], ptl)
        fd = _F(ops, z, V, Hv, eqv, z.sel(ptl, F), gam[di], lam, Zc, bco, None)
        tot = F.add(tot, F.smul(fd, pow(INV2, NV - z.n, P)))
        _point_vals(S, di, z, vals, pv)
    gr = tv.send(None)
    if np.shape(gr) != (1, D):
        raise ValueError("zkl: mask value shape")
    if F.add(tot, F.mul(rho, F.c(gr[0]))) != claim:
        raise ValueError("zkl: final sumcheck claim")
    pc.open_point(rr, pv)
    gpc.open({"G": [_gclaim(S, rr, gr[0])]})
    tv.end_verify()                         # no trailing messages: one accepted encoding per proof
    return X
