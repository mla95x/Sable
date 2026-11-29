"""Hiding multilinear commitment for the zero-knowledge final layer (zk/recur/zkl.py): BaseFold over
KoalaBear at rate 2^-R; commitment challenges in Fo (D = 8), as in zk/gpcs.py.  The Merkle trees hash with
the transcript's hash (Transcript(..., hash=...)): BLAKE3 for the final layer (no circuit verifies it, and
its hiding and binding then do not rest on Poseidon2), or Poseidon2.

A vector is a set of slots (base-field columns of 2^n entries) packed, largest first and aligned, into a
flat array of 2^m entries, cut into data columns of 2^Ld entries (the last ones zero; a slot of more than
2^Ld entries spans consecutive data columns).  A public vector (the circuit's fixed columns) commits its
data columns as they are (L = Ld).  A hiding vector (L = Ld + 2) holds, for data column h, a virtual
F_p^8-valued column U_h(b, y, t) over L variables: at b = 0 the base column D_h = (data (t = 0), R_h (t = 1)),
its upper half uniformly random, and at b = 1 the mask M_h = sum_k X^k M_h,k, uniform in F_p^8 (the mask
bit b is the lowest variable).  It commits U_h as 8 base columns: (D_h[0], M_h,0[0], D_h[1], M_h,0[1], ...)
and, for k = 1..7, (0, M_h,k[0], 0, M_h,k[1], ...), combined with the basis X^k wherever the opening combines
columns.  All vectors of a proof share L; every committed column has a codeword of 2^(L+R) symbols, and each
vector one Merkle tree whose leaf l holds symbols 4l..4l+3 of every committed column (zk/gpcs.py leaves and
caps), and for a hiding vector also NSALT random salt symbols per leaf.

Opening.  A claim is a linear combination of slot evaluations, sum_t coef_t slot_t(z_t), with one value.
  1. Coefficients alpha_c (Fo) batch the claims into sum_vec sum_x W_vec(x) U_vec(x) = sum_c alpha_c v_c,
     W_vec = sum_c alpha_c sum_t coef_t eq(p_t, .) (p_t: the slot's point in U's coordinates, b = 0).  One
     sumcheck runs over the L + K variables (K: the most column-index bits; a vector is zero beyond its
     columns), the mask bit b first.  At its end s the prover sends every U_vec(s).
  2. mu_vec (Fo) combine the vectors into Phi(y) = sum_vec mu_vec sum_h eq(s_hi, h) U_vec,h(s_0, y) over the
     L - 1 remaining variables; its codeword is the combination of the column codewords folded once by
     s_0.  BaseFold proves Phi(s_lo[1:]) = sum_vec mu_vec U_vec(s): a sumcheck of eq(s_lo[1:], y) Phi(y)
     with the codeword folded by its challenges, oracles at every second level, and the last 2^FLOG
     message in the clear; then grinding, and Q queries open every tree at one leaf and each oracle along
     the fold path.
Hiding (paper, lemma "masked opening"): the opening's view depends on the hiding vectors' data only through
the claimed values.  The first batched round shows <W, D> (the batched claim) and <W, M>; every later table of
a hiding vector is T_h = (1 - s_0) D_h + s_0 M_h, so everything after round 0 (round messages, U(s), Phi's
oracles, final message and opened oracle symbols) is a function of the T_h.  An opened leaf holds f(+-w) of
every committed column, which give D_h(w^2) and every M_h,k(w^2).  For a change delta of the data with the
same claimed values, R_h absorbs the at most 2 Q opened evaluations (a Vandermonde matrix times powers of w^2,
full rank while 2 Q <= 2^Ld) so that Delta_h = (delta_h, eta_R) vanishes there, and the mask change
eta_M = -((1 - s_0) / s_0) Delta_h, an F_p^8-valued vector, keeps every T_h; it is a valid change of M_h only
because M_h is uniform in F_p^8 (with a base-field mask, s_0 in F_p^8 lets T_h be split back into D_h and
M_h).  The salts make the Merkle caps hide the unopened leaves in the random-oracle model.  The caller makes
the claimed values uniform (zk/recur/zkl.py: random padding rows)."""
import numpy as np
import torch
from ..field import P
from ..fe import fe
from ..ext import gops, _grid, NT
from .. import kern, codec, rs, mhash
from ..kern import ptr, i64
from ..gpcs import leaf_state, leaf_digest_host, _check_path, cap_level, _paths, _paths_msg, _cap_rows, _combine_leaves, _itw2, lincomb, _expect
from ..gpcs import check_fold_plan, GPCSError

R = int(__import__("os").environ.get("ZK_ZKL_R", "3"))   # log2 1/rate (3: a data column of 2^20 entries fits)
# queries for 103.8 bits with GRIND (spec, soundness budget): each gives log2 1 / (sqrt(rate) + 0.0099) bits in the
# Johnson regime: 0.97 at rate 1/4, 1.46 at 1/8, 1.94 at 1/16
QUERIES = {2: 109, 3: 89, 4: 81}[R]   # unique-decoding regime: ((1 + rate) / 2)^Q <= 2^-73.3, with the 30-bit
                                      # proof of work >= 103.3 bits (docs/spec-2026-11-24-list-size.md)
GRIND = 30
LMAX = 24 - R       # a column's codeword has at most 2^24 symbols (two-adicity of KoalaBear)
FLOG = 5
DO = 8
NSALT = 8           # random salt rows in every leaf of a hiding vector (4 symbols each: 32 elements)


def emb(a):
    """Fq values (4, ...) or Fo values -> Fo (8, ...)."""
    a = np.asarray(a, dtype=np.int64) % P
    if a.shape[0] == DO:
        return a
    return np.concatenate([a, np.zeros((DO - a.shape[0],) + a.shape[1:], dtype=np.int64)])


_CHACHA = r"""
#define ROTL(a, b) (((a) << (b)) | ((a) >> (32 - (b))))
#define QR(a, b, c, d) a += b; d ^= a; d = ROTL(d, 16); c += d; b ^= c; b = ROTL(b, 12); \
                       a += b; d ^= a; d = ROTL(d, 8);  c += d; b ^= c; b = ROTL(b, 7);
// ChaCha20 (RFC 8439): block i of key k, counter c0 + i, nonce n; raw: the 16 output words of block i in
// out[16 i ..]; else the 2 field elements of block i in out[2 i ..], each 8 output words (256 bits) mod p.
extern "C" __global__ void chacha_field(const unsigned* k, unsigned c0, unsigned n0, unsigned n1, unsigned n2,
                                        long long nblk, unsigned* out, int raw) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= nblk) return;
    unsigned s[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u, k[0], k[1], k[2], k[3], k[4], k[5],
                      k[6], k[7], c0 + (unsigned)i, n0, n1, n2};
    unsigned x[16];
    for (int j = 0; j < 16; j++) x[j] = s[j];
    for (int r = 0; r < 10; r++) {
        QR(x[0], x[4], x[8], x[12]) QR(x[1], x[5], x[9], x[13]) QR(x[2], x[6], x[10], x[14]) QR(x[3], x[7], x[11], x[15])
        QR(x[0], x[5], x[10], x[15]) QR(x[1], x[6], x[11], x[12]) QR(x[2], x[7], x[8], x[13]) QR(x[3], x[4], x[9], x[14])
    }
    for (int j = 0; j < 16; j++) x[j] += s[j];
    if (raw) {
        for (int j = 0; j < 16; j++) out[16 * i + j] = x[j];
        return;
    }
    const unsigned long long P = 0x7f000001ull;
    for (int e = 0; e < 2; e++) {
        unsigned long long v = x[8 * e + 7] % P;
        for (int j = 6; j >= 0; j--) v = ((v << 32) | x[8 * e + j]) % P;
        out[2 * i + e] = (unsigned)v;
    }
}
"""
_CK = []


def chacha_blocks(key, nblk, c0=0, nonce=(0, 0, 0), raw=False):
    """ChaCha20 on the device: nblk blocks of key (8 words) from counter c0: raw output words (16 per block), or
    2 field elements per block, each 256 output bits reduced mod p (uint32 cupy array)."""
    import cupy as cp
    if not _CK:
        _CK.append(cp.RawKernel(_CHACHA, "chacha_field"))
    assert 0 < nblk and c0 + nblk <= 1 << 32
    out = cp.empty(nblk * (16 if raw else 2), dtype=cp.uint32)
    k = cp.asarray(np.asarray(key, dtype=np.uint32))
    T = 256
    _CK[0](((nblk + T - 1) // T,), (T,), (k, np.uint32(c0), np.uint32(nonce[0]), np.uint32(nonce[1]),
                                          np.uint32(nonce[2]), np.int64(nblk), out, np.int32(raw)))
    return out


def rand_field(n, dev="cuda"):
    """n uniform field elements (int32 device tensor): a ChaCha20 stream on the GPU under a fresh 256-bit key
    from the OS's CSPRNG, each element 256 stream bits reduced mod p (statistical distance below 2^-225 per
    element; 128 bits gave 2^-97, the largest term of the zero-knowledge bound over 2^30 elements: 2026-11-23
    audit); ZK_RNG=os: rejection sampling of os.urandom words on the host."""
    import os
    if n == 0:
        return torch.zeros(0, dtype=torch.int32, device=dev)
    if os.environ.get("ZK_RNG", "gpu") != "os" and str(dev).startswith("cuda"):
        key = np.frombuffer(os.urandom(32), dtype="<u4")
        out = chacha_blocks(key, (n + 1) // 2)[:n]
        return torch.from_dlpack(out.view(np.int32))
    out = np.empty(0, dtype=np.int64)
    while out.size < n:
        need = n - out.size
        w = np.frombuffer(os.urandom(4 * (need + need // 64 + 16)), dtype="<u4").astype(np.int64) & 0x7FFFFFFF
        out = np.concatenate([out, w[w < P][:need]])
    return torch.from_numpy(out.astype(np.uint32).view(np.int32)).to(dev)


class Vec:
    """A vector's layout: slots (log2 sizes) at aligned offsets of a flat array cut into columns of 2^Ld."""

    def __init__(self, name, sizes, hidden, L):
        self.name, self.sizes, self.hidden, self.L = name, list(sizes), hidden, L
        self.Ld = L - 2 if hidden else L
        self.off = [0] * len(sizes)
        off = 0
        for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
            s = 1 << sizes[i]
            off = (off + s - 1) // s * s
            self.off[i] = off
            off += s
        self.total = off
        self.m = max(self.Ld, (max(off, 1) - 1).bit_length())
        self.k = self.m - self.Ld
        self.ncols = max(1, (off + (1 << self.Ld) - 1) >> self.Ld)

    @staticmethod
    def need(sizes, hidden):
        """The column length L this vector would need for one column."""
        tot = sum(1 << s for s in sizes)
        return max(2, (max(tot, 1) - 1).bit_length()) + (2 if hidden else 0)

    def ulen(self):
        """Entries of the opening's tables (U without the mask bit): 2^(Ld+1+k) hiding, 2^m public."""
        return 1 << (self.m + 1) if self.hidden else 1 << self.m

    def ustart(self, off):
        """Table index of flat data index off (a hiding column's data is its lower half, t = 0)."""
        if not self.hidden:
            return off
        return (off & ((1 << self.Ld) - 1)) + ((off >> self.Ld) << (self.Ld + 1))

    def point(self, slot, z, D=DO):
        """slot evaluated at z (D, n): the point (D, L + k) in U's coordinates."""
        n = self.sizes[slot]
        z = np.asarray(z, dtype=np.int64) % P
        assert z.shape[1] == n, (z.shape, n)
        hi = self.off[slot] >> n
        bits = np.zeros((z.shape[0], self.m - n), dtype=np.int64)
        bits[0] = [(hi >> b) & 1 for b in range(self.m - n)]
        pt = np.concatenate([z, bits], axis=1)
        if self.hidden:              # (b = 0, data bits, t = 0, column bits)
            zc = np.zeros((z.shape[0], 1), dtype=np.int64)
            pt = np.concatenate([zc, pt[:, :self.Ld], zc, pt[:, self.Ld:]], axis=1)
        return pt

    def flat(self, slots):
        """Prover: the flat data (int32 device, 2^m entries) from the slots' data (device tensors)."""
        out = torch.zeros(1 << self.m, dtype=torch.int32, device="cuda")
        for i, s in enumerate(slots):
            x = s.reshape(-1)
            assert x.numel() == 1 << self.sizes[i]
            out[self.off[i]:self.off[i] + x.numel()] = x.to(torch.int32) if x.dtype != torch.int32 else x
        return out


def _encode(msg, L):
    """Column messages (ncols, 2^L) int32 -> codewords (ncols, 2^(L+R))."""
    pad = torch.zeros((msg.shape[0], 1 << (L + R - 1)), dtype=torch.int32, device=msg.device)
    pad[:, :1 << L] = msg
    return codec.encode(pad, L + R, 0)


def _tree(cw, p2):
    """Merkle levels of codeword rows (n, N): leaf l holds symbols 4l..4l+3 of every row; p2: Poseidon2
    (else BLAKE3), as zk/gpcs.py's trees."""
    state = torch.empty((cw.shape[1] // 4, 8), dtype=torch.int32, device=cw.device)
    old = mhash.use("poseidon2" if p2 else "blake3")
    try:
        for i in range(0, cw.shape[0], 64):
            leaf_state(cw[i:i + 64].contiguous(), state, 1 if i else 0)
        return codec.merkle_levels(state)
    finally:
        mhash.use(old)


def _check_leaves(p2, vals, pth, idx, cap):
    """Q opened leaves vals (Q, ncols, 4) with paths pth (Q, depth, 8) at leaf indices idx end at their cap
    entries (cap (rows, 8))."""
    if p2:
        return bool(mhash.paths(mhash.leaves(vals), pth, idx, cap).all())
    return all(_check_path(leaf_digest_host(vals[q]), pth[q], int(idx[q]), cap) for q in range(len(idx)))


def _cap_bytes(levels):
    lc = cap_level(levels[0].shape[0])
    return levels[lc].cpu().numpy().astype("<i4").tobytes()


class PCS:
    def __init__(self, tr, prover, L, queries=QUERIES, grind=GRIND):
        self.p2 = tr.p2                  # the trees' hash: the transcript's
        assert 3 <= L <= LMAX, L
        self.tr, self.prover, self.L, self.queries, self.grind = tr, prover, L, queries, grind
        self.vecs, self.caps, self.st = {}, {}, {}

    def add(self, vec):
        assert vec.L == self.L
        # hiding: the random half R_h of a data column must outnumber the 2 Q evaluations its opened leaves reveal
        assert not vec.hidden or 2 * self.queries <= 1 << vec.Ld, f"zkpcs: {vec.name}: 2 Q > 2^Ld"
        self.vecs[vec.name] = vec

    # ------------------------------------------------------------------ commit
    def commit(self, name, slots=None, send=True, cap=None):
        """Prover: slots' data; send=False: a vector committed before (the verification key), whose cap
        the verifier has.  Verifier: cap given (not sent) or read from the transcript."""
        v = self.vecs[name]
        if not self.prover:
            if cap is None:
                b = self.tr.send_bytes(None)
                cap = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.int64)
            _expect(cap.shape == (_cap_rows(1 << (self.L + R - 2)), 8), "zkpcs: cap size")
            self.caps[name] = cap
            return None
        Df = v.flat(slots)                                       # (2^m,) data, flat
        D = Df[:v.ncols << v.Ld].reshape(v.ncols, 1 << v.Ld)
        Mf = None
        if v.hidden:
            n2 = v.ncols << (v.Ld + 1)
            Dh = torch.cat([D, rand_field(v.ncols << v.Ld).reshape(v.ncols, 1 << v.Ld)], dim=1)   # (data, R_h)
            Ms = rand_field(DO * n2).reshape(DO, v.ncols, 1 << (v.Ld + 1))      # mask coordinates M_h,k
            Z = torch.zeros_like(Dh)
            msg = torch.stack([torch.stack([Dh if k == 0 else Z, Ms[k]], dim=2).reshape(v.ncols, 1 << self.L)
                               for k in range(DO)], dim=1).reshape(DO * v.ncols, 1 << self.L)   # column 8 h + k
            Df = torch.zeros(v.ulen(), dtype=torch.int32, device="cuda")
            Df[:n2] = Dh.reshape(-1)
            Mf = torch.zeros((DO, v.ulen()), dtype=torch.int32, device="cuda")        # the F_p^8 mask table
            Mf[:, :n2] = Ms.reshape(DO, -1)
        else:
            msg = D
        cw = _encode(msg.contiguous(), self.L)
        if v.hidden:
            # the salt rows must fall in the leaf's last 64-row chunk (the hybrid lemma's 256 bits of min-entropy in
            # the final chunk; 2026-11-23 audit): rows mod 64 in 57..63 would split them
            assert cw.shape[0] % 64 == 0 or cw.shape[0] % 64 <= 64 - NSALT, f"zkpcs: {cw.shape[0]} rows split the salt"
        cwt = torch.cat([cw, rand_field(NSALT * cw.shape[1]).reshape(NSALT, -1)]) if v.hidden else cw
        levels = _tree(cwt, self.p2)
        cb = _cap_bytes(levels)
        if send:
            self.tr.send_bytes(cb)
        self.st[name] = dict(Df=Df, Mf=Mf, msg=msg, cw=cw, cwt=cwt, levels=levels, cap=cb)
        return cb

    # ------------------------------------------------------------------ open
    def open(self, claims):
        """claims: {vec: [([(coef (4 or 8,), slot, z (D, n))], value (4 or 8,))]}, the values already sent
        (the verifier checks them through this opening).  Raises ValueError on a failed check."""
        tr, F8 = self.tr, fe(DO)
        names = list(self.vecs)
        flat = [(nm, c) for nm in names for c in claims.get(nm, [])]
        alpha = tr.challenge(len(flat), D=DO)                  # (8, nclaims)
        claim = F8.zero
        for i, (_, (_, v)) in enumerate(flat):
            claim = F8.add(claim, F8.mul(F8.c(alpha[:, i]), F8.c(emb(np.asarray(v).reshape(-1, 1))[:, 0])))
        K = max(self.vecs[nm].k for nm in names)
        nv = self.L + K
        # stage 1: the batched sumcheck
        if self.prover:
            G8 = gops(DO)
            tabs = {}
            for nm in names:
                v = self.vecs[nm]
                W = G8.zeros(v.ulen())
                for i, (vn, (terms, _)) in enumerate(flat):
                    if vn != nm:
                        continue
                    a = emb(alpha[:, i:i + 1])[:, 0]
                    for coef, slot, z in terms:
                        n = v.sizes[slot]
                        e = G8.eq_table(emb(z)) if n else G8.to_dev(np.eye(DO, 1, dtype=np.int64))
                        cf = F8.mul(F8.c(a), F8.c(emb(np.asarray(coef).reshape(-1, 1))[:, 0]))
                        o = v.off[slot]
                        if not v.hidden or n <= v.Ld:
                            u = v.ustart(o)
                            W[:, u:u + (1 << n)] = G8.add(W[:, u:u + (1 << n)], G8.scale(e, cf))
                        else:                            # spans the data halves of 2^(n - Ld) columns
                            nc, c0 = 1 << (n - v.Ld), o >> v.Ld
                            Wv = W.view(DO, -1, 2, 1 << v.Ld)
                            blk = Wv[:, c0:c0 + nc, 0, :].contiguous().view(DO, -1)
                            Wv[:, c0:c0 + nc, 0, :] = G8.add(blk, G8.scale(e, cf)).view(DO, nc, 1 << v.Ld)
                st = self.st[nm]
                tabs[nm] = [W, st["Df"], st["Mf"]]
        rs_ = []
        red = claim
        for j in range(nv):
            if self.prover:
                ev = [F8.zero] * 3
                for nm in names:
                    W, U, M = tabs[nm]
                    if M is not None:                    # round 0 of a hiding vector: the mask bit
                        a, b = F8.c(G8.dot(U, W)), F8.c(G8.dot(M, W))
                        part = [a, F8.zero, F8.sub(a, F8.smul(b, 2))]
                    elif W.shape[1] == 1:                # past the vector's variables: (1 - x)^2 w u
                        wu = F8.mul(F8.c(G8.to_host(W)[:, 0]), F8.c(G8.to_host(U)[:, 0]))
                        part = [wu, F8.zero, wu]
                    else:
                        W0, W1 = W[:, 0::2].contiguous(), W[:, 1::2].contiguous()
                        W2 = ((2 * W1.to(torch.int64) - W0.to(torch.int64)) % P).to(torch.int32)
                        sl = (lambda t, i: t[i::2]) if U.dim() == 1 else (lambda t, i: t[:, i::2])
                        U0, U1 = sl(U, 0).contiguous(), sl(U, 1).contiguous()
                        U2 = ((2 * U1.to(torch.int64) - U0.to(torch.int64)) % P).to(torch.int32)
                        part = [F8.c(x) for x in G8.dots([(U0, W0), (U1, W1), (U2, W2)])]
                    ev = [F8.add(e, q) for e, q in zip(ev, part)]
                evs = tr.send(np.array(ev, dtype=np.int64))
            else:
                evs = tr.send(None)
                _expect(np.shape(evs) == (3, DO), "zkpcs: batched round shape")
            ev = [F8.c(evs[k]) for k in range(3)]
            if F8.add(ev[0], ev[1]) != red:
                raise ValueError("zkpcs: batched sumcheck round")
            x = tr.challenge(D=DO)
            rs_.append(x)
            red = F8.lagrange(ev, F8.c(x))
            if self.prover:
                one_x = F8.sub(F8.one, F8.c(x))
                for nm in names:
                    W, U, M = tabs[nm]
                    if M is not None:
                        U2 = G8.zeros(U.numel())
                        G8.axpy(U2, U, one_x)
                        G8.axpy(U2, M, F8.c(x))
                        tabs[nm] = [G8.scale(W, one_x), U2, None]
                    elif W.shape[1] == 1:
                        tabs[nm] = [G8.scale(W, one_x), G8.scale(U, one_x), None]
                    else:
                        tabs[nm] = [G8.fold(W, x), G8.base_fold(U, x) if U.dim() == 1 else G8.fold(U, x), None]
        s = np.stack(rs_, axis=1)                               # (8, nv)
        if self.prover:
            uv = np.array([G8.to_host(tabs[nm][1])[:, 0] for nm in names], dtype=np.int64)
            uv = tr.send(uv)
            del tabs
        else:
            uv = tr.send(None)
            _expect(np.shape(uv) == (len(names), DO), "zkpcs: values shape")
        # the verifier's check of the batched sumcheck: sum_vec W_vec(s) U_vec(s)
        if not self.prover:
            tot = F8.zero
            for vi, nm in enumerate(names):
                v = self.vecs[nm]
                w = F8.zero
                for i, (vn, (terms, _)) in enumerate(flat):
                    if vn != nm:
                        continue
                    for coef, slot, z in terms:
                        p = emb(v.point(slot, z))
                        e = F8.eq([F8.c(p[:, t]) for t in range(p.shape[1])],
                                  [F8.c(s[:, t]) for t in range(p.shape[1])])
                        for t in range(p.shape[1], nv):           # zero beyond the vector's columns
                            e = F8.mul(e, F8.sub(F8.one, F8.c(s[:, t])))
                        w = F8.add(w, F8.mul(F8.mul(F8.c(emb(alpha[:, i:i + 1])[:, 0]),
                                                    F8.c(emb(np.asarray(coef).reshape(-1, 1))[:, 0])), e))
                tot = F8.add(tot, F8.mul(w, F8.c(uv[vi])))
            if tot != red:
                raise ValueError("zkpcs: batched claims")
        # stage 2: BaseFold of Phi
        mu = tr.challenge(len(names), D=DO)
        coefs = {}
        V = F8.zero
        for vi, nm in enumerate(names):
            v = self.vecs[nm]
            # sum_h eq(s_hi, h) U_h with the zero padding factor of the unused high variables
            hi = s[:, self.L:]
            e = np.zeros((DO, v.ncols), dtype=np.int64)
            pad = F8.c(mu[:, vi])
            for t in range(v.k, K):
                pad = F8.mul(pad, F8.sub(F8.one, F8.c(hi[:, t])))
            for h in range(v.ncols):
                eh = pad
                for t in range(v.k):
                    eh = F8.mul(eh, F8.c(hi[:, t]) if (h >> t) & 1 else F8.sub(F8.one, F8.c(hi[:, t])))
                e[:, h] = eh
            coefs[nm] = _expand(F8, e) if v.hidden else e
            V = F8.add(V, F8.mul(F8.c(mu[:, vi]), F8.c(uv[vi])))
        return self._basefold(s, coefs, V)

    def _basefold(self, s, coefs, V, prefold=True):
        """BaseFold of the combined message (coefs: per vector, per committed column) at the point s[:, :L]
        with claimed value V.  prefold: level 0 is folded by s_0 itself (the batched sumcheck's challenge, whose
        eq factor its claim already holds); else every level is folded by a fresh challenge."""
        tr, F8, L = self.tr, fe(DO), self.L
        names = list(self.vecs)
        FL = L - FLOG                       # levels folded
        olv = [lv for lv in range(2, FL, 2)]
        # (GP4) for this single-length opening (no classes enter): L_f = L - FLOG >= 2 and above the start level, the
        # oracles at the even levels below it (docs/spec-2026-11-30-setup-asserts.md); raises GPCSError
        check_fold_plan(L, [], FL, olv, {}, start=1 if prefold else 0, flog=FLOG)
        tw_n = L + R
        rr = s[:, :L]
        chal = [F8.c(rr[:, 0])] if prefold else []
        if self.prover:
            G8 = gops(DO)
            cw = G8.zeros(1 << tw_n)
            T = G8.zeros(1 << L)
            for nm in names:
                st, cf = self.st[nm], coefs[nm]
                lincomb(cw, [st["cw"][h].contiguous() for h in range(cf.shape[1])], cf)
                lincomb(T, [st["msg"][h].contiguous() for h in range(cf.shape[1])], cf)
            if prefold:
                cw = _cw_fold(G8, cw, tw_n, 0, rr[:, 0])
                T = G8.fold(T, rr[:, 0])
                Et = G8.eq_table(rr[:, 1:])
            else:
                Et = G8.eq_table(rr)
        prf = F8.one
        claim = V
        oracles = {}
        for i in range(1 if prefold else 0, FL):
            ri = F8.c(rr[:, i])
            if self.prover:
                T0, T1 = T[:, 0::2].contiguous(), T[:, 1::2].contiguous()
                E0, E1 = Et[:, 0::2].contiguous(), Et[:, 1::2].contiguous()
                T2 = ((2 * T1.to(torch.int64) - T0.to(torch.int64)) % P).to(torch.int32)
                E2 = ((2 * E1.to(torch.int64) - E0.to(torch.int64)) % P).to(torch.int32)
                ev = G8.dots([(T0, E0), (T1, E1), (T2, E2)])
                evs = tr.send(np.array(ev, dtype=np.int64))
            else:
                evs = tr.send(None)
                _expect(np.shape(evs) == (3, DO), "zkpcs: basefold round shape")
            ev = [F8.c(evs[k]) for k in range(3)]
            if F8.add(ev[0], ev[1]) != claim:
                raise ValueError("zkpcs: basefold sumcheck round")
            x = tr.challenge(D=DO)
            xf = F8.c(x)
            chal.append(xf)
            claim = F8.lagrange(ev, xf)
            prf = F8.mul(prf, F8.eq1(ri, xf))
            lv = i + 1
            if self.prover:
                T, Et = G8.fold(T, x), G8.fold(Et, x)
                cw = _cw_fold(G8, cw, tw_n, i, x)
                if lv in olv:
                    levels = _tree(cw, self.p2)
                    tr.send_bytes(_cap_bytes(levels))
                    oracles[lv] = (cw, levels)
            elif lv in olv:
                b = tr.send_bytes(None)
                oracles[lv] = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.int64)
        if len(chal) != FL or sorted(oracles) != olv:   # (GP4) an oracle per even level, sent before the next fold
            raise GPCSError("zkpcs: fold oracles / challenges differ from the plan (GP4)")
        if self.prover:
            Mf = tr.send(G8.to_host(T).T).T
        else:
            Mf = tr.send(None).T
            _expect(Mf.shape == (DO, 1 << (L - FL)), "zkpcs: final message shape")
        # claim = prod_i eq(rr_i, x_i) (folded part) * sum_y eq(rr[FL:], y) Mf(y): the eq factors of the
        # folded variables are in prf and the round values were scaled by it
        fin = gops(DO).E.mle_eval(Mf, rr[:, FL:]) if FL < L else Mf[:, 0]
        if F8.mul(prf, F8.c(fin)) != claim:
            raise ValueError("zkpcs: basefold final claim")
        if self.prover:
            tr.grind_bytes(self.grind)
        elif not tr.verify_grind_bytes(self.grind):
            raise ValueError("zkpcs: grinding")
        qs = tr.challenge_bits(L + R - 2, self.queries)
        if self.prover:
            for lv in olv:
                cw, levels = oracles[lv]
                li = torch.from_numpy(qs >> lv).to(cw.device)
                sym = (li.view(-1, 1) * 4 + torch.arange(4, device=cw.device).view(1, -1)).reshape(-1)
                tr.record(cw[:, sym].reshape(DO, -1, 4).permute(1, 0, 2).cpu().numpy().view(np.uint32).astype(np.int64))
                tr.record_bytes(_paths(levels, li, cap_level(levels[0].shape[0])).cpu().numpy().astype("<i4").tobytes())
            li = torch.from_numpy(qs).to("cuda")
            sym = (li.view(-1, 1) * 4 + torch.arange(4, device="cuda").view(1, -1)).reshape(-1)
            for nm in names:
                st = self.st[nm]
                nrow = st["cwt"].shape[0]                         # columns (and salts)
                vals = st["cwt"][:, sym].reshape(nrow, -1, 4).permute(1, 0, 2)
                tr.record(vals.cpu().numpy().view(np.uint32).astype(np.int64))
                tr.record_bytes(_paths(st["levels"], li, cap_level(st["levels"][0].shape[0])).cpu().numpy()
                                .astype("<i4").tobytes())
            return True
        Q = len(qs)
        odata = {}
        for lv in olv:
            vals = tr.record(None)
            nl = 1 << (tw_n - 2 - lv)
            pth = _paths_msg(tr.record_bytes(None), Q, nl)
            _expect(np.shape(vals) == (Q, DO, 4) and oracles[lv].shape == (_cap_rows(nl), 8), "zkpcs: oracle shape")
            if not _check_leaves(self.p2, vals, pth, qs >> lv, oracles[lv]):
                raise ValueError("zkpcs: oracle merkle path")
            odata[lv] = vals
        inj = np.zeros((Q, DO, 4), dtype=np.int64)
        for nm in names:
            cf = coefs[nm]
            ns = NSALT if self.vecs[nm].hidden else 0
            vals = tr.record(None)
            _expect(np.shape(vals) == (Q, cf.shape[1] + ns, 4), "zkpcs: leaf shape")
            pth = _paths_msg(tr.record_bytes(None), Q, 1 << (tw_n - 2))
            if not _check_leaves(self.p2, vals, pth, qs, self.caps[nm]):
                raise ValueError(f"zkpcs: merkle path {nm}")
            inj = (inj + _combine_leaves(cf, vals[:, :cf.shape[1]])) % P
        _fold_checks(F8, qs, tw_n, FL, olv, chal, Mf, odata, inj)
        return True


def _expand(F8, e):
    """Coefficients of a hiding vector's virtual columns (DO, ncols) -> of its committed columns (DO, 8 ncols):
    column 8 h + k gets e_h X^k."""
    out = np.zeros((DO, DO * e.shape[1]), dtype=np.int64)
    for h in range(e.shape[1]):
        for k in range(DO):
            out[:, DO * h + k] = F8.mul(F8.c(e[:, h]), F8.c(np.eye(DO, dtype=np.int64)[:, k]))
    return out


def _cw_fold(G8, cw, tw_n, level, x):
    """Fold a level-`level` codeword of the 2^tw_n domain by x."""
    m = cw.shape[1] // 2
    o = torch.empty((DO, m), dtype=torch.int32, device=cw.device)
    kern.launch(G8.f["cw_fold"], _grid(m), NT,
                [ptr(cw), i64(cw.stride(0)), ptr(_itw2(G8, tw_n, level)), *G8.r8(x), ptr(o), i64(o.stride(0)), i64(m)])
    return o


def _fold_checks(F8, qs, tw_n, FL, olv, chal, M, odata, inj):
    """Each query's combined leaf (4 symbols of level 0) folded down the levels against the oracle leaves
    and the final codeword (encode of M)."""
    tw = rs.twiddles(tw_n)
    Mp = np.zeros((DO, 1 << (tw_n - FL - 1)), dtype=np.int64)
    Mp[:, :M.shape[1]] = M
    Menc = rs.encode_ref(Mp, tw_n - FL)
    inv2 = (P + 1) // 2
    for qi in range(len(qs)):
        q = int(qs[qi])
        base = 4 * q
        held = [F8.c(inj[qi, :, s]) for s in range(4)]
        for L in range(FL):
            nh = []
            for t in range(len(held) // 2):
                a, b = held[2 * t], held[2 * t + 1]
                si = base // 2 + t
                f0 = F8.smul(F8.add(a, b), inv2)
                f1 = F8.smul(F8.sub(a, b), pow(2 * int(tw[L][si]) % P, P - 2, P))
                nh.append(F8.add(f0, F8.mul(chal[L], F8.sub(f1, f0))))
            held, base = nh, base // 2
            Ln = L + 1
            if Ln in olv:
                ov = odata[Ln][qi]
                ob = 4 * (q >> Ln)
                if F8.c(ov[:, base - ob]) != held[0]:
                    raise ValueError("zkpcs: fold consistency")
                held, base = [F8.c(ov[:, si]) for si in range(4)], ob
        for si, h in enumerate(held):
            if F8.c(Menc[:, base + si]) != h:
                raise ValueError("zkpcs: final codeword consistency")


# ================================================================================================ common point
class PVec:
    """A vector of the common-point opening: slots packed, largest first and aligned, into data columns of
    2^Ld entries (Ld = L - 1, every slot at most 2^Ld); a committed column is (data (t = 0) || upper half
    (t = 1)), the upper half uniform for a hiding vector and zero for the public one."""

    def __init__(self, name, sizes, hidden, L):
        self.name, self.sizes, self.hidden, self.L = name, list(sizes), hidden, L
        self.Ld = L - 1
        assert all(n <= self.Ld for n in self.sizes), (name, max(self.sizes), self.Ld)
        self.off = [0] * len(sizes)
        off = 0
        for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
            s_ = 1 << sizes[i]
            off = (off + s_ - 1) // s_ * s_
            self.off[i] = off
            off += s_
        self.ncols = max(1, (off + (1 << self.Ld) - 1) >> self.Ld)
        self.k = max(0, (self.ncols - 1).bit_length())

    def col_values(self, F8, r, vals):
        """Each data column's evaluation at r (Ld coordinates) from its slots' evaluations at r[:n]."""
        out = [F8.zero for _ in range(self.ncols)]
        for i, (n, o) in enumerate(zip(self.sizes, self.off)):
            h, w = o >> self.Ld, (o & ((1 << self.Ld) - 1)) >> n
            e = F8.c(emb(np.asarray(vals[i]).reshape(-1, 1))[:, 0])
            for j in range(n, self.Ld):
                rj = F8.c(r[:, j])
                e = F8.mul(e, rj if (w >> (j - n)) & 1 else F8.sub(F8.one, rj))
            out[h] = F8.add(out[h], e)
        return out


class PointPCS(PCS):
    """Hiding commitment opened at one point: every claim is a slot's evaluation at a prefix r[:n] of one point
    r (zk/recur/zkl.py's claims), so each data column's evaluation at (r, t = 0) is a known combination of its
    slots' claims, and one BaseFold opening of
        Phi' = sum_vec mu_vec sum_h eq(z, h) U_vec,h + zeta Psi
    at (r, 0) proves them all (no batching sumcheck).  Psi = sum_k X^k Psi_k is an F_p^8-valued random message
    (8 base columns, committed with salts) and the prover sends Psi(r, 0).  Hiding (paper, lemma "masked
    opening"): everything BaseFold reveals is a function of Phi', which the change eta_Psi = -eta_Phi / zeta
    keeps fixed for any change of the data with the same claims; the random upper halves keep the opened leaf
    symbols of the data columns, and hence of Psi, fixed (at most 4 Q points per column, 4 Q <= 2^Ld).
    Binding: a column's evaluation combines its slots' claims with coefficients eq(r[n:Ld], offset bits); the
    caller must fix each slot's claim before r_n, ..., r_{Ld-1} are drawn (zkl sends a domain's claims as soon
    as its variables are bound), or false claims of one column could cancel."""

    def __init__(self, tr, prover, L, queries=QUERIES, grind=GRIND):
        super().__init__(tr, prover, L, queries=queries, grind=grind)

    def add(self, vec):
        assert vec.L == self.L
        assert not vec.hidden or 4 * self.queries <= 1 << vec.Ld, f"zkpcs: {vec.name}: 4 Q > 2^Ld"
        self.vecs[vec.name] = vec

    def commit(self, name, slots=None, send=True, cap=None):
        v = self.vecs[name]
        if not self.prover:
            if cap is None:
                b = self.tr.send_bytes(None)
                cap = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.int64)
            _expect(cap.shape == (_cap_rows(1 << (self.L + R - 2)), 8), "zkpcs: cap size")
            self.caps[name] = cap
            return None
        Dm = torch.zeros((v.ncols, 1 << v.Ld), dtype=torch.int32, device="cuda")
        flat = Dm.view(-1)
        for i, x in enumerate(slots):
            x = x.reshape(-1)
            assert x.numel() == 1 << v.sizes[i]
            flat[v.off[i]:v.off[i] + x.numel()] = x.to(torch.int32) if x.dtype != torch.int32 else x
        up = rand_field(v.ncols << v.Ld).reshape(v.ncols, 1 << v.Ld) if v.hidden else torch.zeros_like(Dm)
        return self._commit_msg(name, torch.cat([Dm, up], dim=1), v.hidden, send)

    def _commit_msg(self, name, msg, salted, send=True):
        cw = _encode(msg.contiguous(), self.L)
        if salted:                          # the salt rows in the leaf's last 64-row chunk (see PCS.commit)
            assert cw.shape[0] % 64 == 0 or cw.shape[0] % 64 <= 64 - NSALT, f"zkpcs: {cw.shape[0]} rows split the salt"
        cwt = torch.cat([cw, rand_field(NSALT * cw.shape[1]).reshape(NSALT, -1)]) if salted else cw
        levels = _tree(cwt, self.p2)
        cb = _cap_bytes(levels)
        if send:
            self.tr.send_bytes(cb)
        self.st[name] = dict(msg=msg, cw=cw, cwt=cwt, levels=levels, cap=cb)
        return cb

    def open_point(self, r, vals):
        """r: the point (D, Ld) (Fq or Fo values); vals: {vector: [each slot's claimed evaluation at r[:n]]},
        the values already sent.  Raises ValueError on a failed check."""
        tr, F8 = self.tr, fe(DO)
        r = emb(r)
        Ld = self.L - 1
        assert r.shape[1] == Ld
        pt = np.concatenate([r, np.zeros((DO, 1), dtype=np.int64)], axis=1)       # (r, t = 0)
        psi = PVec("psi", [], True, self.L)
        psi.ncols = DO
        self.vecs["psi"] = psi
        if self.prover:
            self._commit_msg("psi", rand_field(DO << self.L).reshape(DO, 1 << self.L), True)
            G8 = gops(DO)
            e = G8.eq_table(pt)
            pv = [F8.c(G8.dot(self.st["psi"]["msg"][k].contiguous(), e)) for k in range(DO)]
            vpsi = F8.zero
            for k in range(DO):
                vpsi = F8.add(vpsi, F8.mul(pv[k], F8.c(np.eye(DO, dtype=np.int64)[:, k])))
            vpsi = F8.c(tr.send(np.array(vpsi, dtype=np.int64).reshape(1, DO))[0])
        else:
            self.commit("psi")
            x = tr.send(None)
            _expect(np.shape(x) == (1, DO), "zkpcs: Psi value shape")
            vpsi = F8.c(x[0])
        names = [nm for nm in self.vecs if nm != "psi"]
        K = max(self.vecs[nm].k for nm in names)
        z = tr.challenge(max(K, 1), D=DO)
        mu = tr.challenge(len(names), D=DO)
        zeta = F8.c(tr.challenge(D=DO))
        coefs, V = {}, F8.zero
        for vi, nm in enumerate(names):
            v = self.vecs[nm]
            cv = v.col_values(F8, r, vals[nm])
            e = np.zeros((DO, v.ncols), dtype=np.int64)
            for h in range(v.ncols):
                eh = F8.c(mu[:, vi])
                for t in range(K):
                    zt = F8.c(z[:, t])
                    eh = F8.mul(eh, zt if (h >> t) & 1 else F8.sub(F8.one, zt))
                e[:, h] = eh
                V = F8.add(V, F8.mul(F8.c(e[:, h]), cv[h]))
            coefs[nm] = e
        coefs["psi"] = np.array([F8.mul(zeta, F8.c(np.eye(DO, dtype=np.int64)[:, k])) for k in range(DO)],
                                dtype=np.int64).T
        V = F8.add(V, F8.mul(zeta, vpsi))
        return self._basefold(pt, coefs, V, prefold=False)
