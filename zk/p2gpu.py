"""Poseidon2 over KoalaBear (width 16, zk/poseidon2.py) on the GPU: one permutation per thread,
Montgomery arithmetic in 32-bit words.  permute(states) for (N, 16) uint32 device arrays; the
sponge and Merkle modes of the outer layers build on it; leaf_chunk and node_hash hash the main
commitment's Merkle trees (zk/mhash.py) on int32 torch tensors."""
import cupy as cp
import numpy as np
from .field import P
from . import poseidon2 as P2

R = (1 << 32) % P                       # Montgomery radix 2^32
_PINV = (-pow(P, -1, 1 << 32)) % (1 << 32)


def _mont(x):
    return (int(x) * R) % P


_SRC = r"""
#define P 0x7f000001u
#define PINV %(pinv)du
__device__ __forceinline__ unsigned mmul(unsigned a, unsigned b) {
    unsigned long long t = (unsigned long long)a * b;
    unsigned m = (unsigned)t * PINV;
    unsigned long long u = (t + (unsigned long long)m * P) >> 32;
    return u >= P ? (unsigned)(u - P) : (unsigned)u;
}
__device__ __forceinline__ unsigned madd(unsigned a, unsigned b) { unsigned s = a + b; return s >= P ? s - P : s; }
__device__ __forceinline__ unsigned msub(unsigned a, unsigned b) { return a >= b ? a - b : a + P - b; }
__device__ __forceinline__ unsigned cube(unsigned x) { return mmul(mmul(x, x), x); }
__device__ __forceinline__ unsigned mneg(unsigned a) { return a ? P - a : 0u; }
__device__ __forceinline__ unsigned half(unsigned x) { return (x & 1u) ? (x + P) >> 1 : x >> 1; }
// x / 2^k for k <= 24: p = 1 mod 2^24, so x + m p with m = -x mod 2^k is divisible by 2^k
__device__ __forceinline__ unsigned div2k(unsigned x, int k) {
    unsigned m = (0u - x) & ((1u << k) - 1u);
    unsigned r = (unsigned)(((unsigned long long)x + (unsigned long long)m * P) >> k);
    return r >= P ? r - P : r;
}
// sum + V[j] x (zk/poseidon2.py V16: -2, 1, 2, 1/2, 3, 4, -1/2, -3, -4, 2^-8, 2^-3, 2^-24, -2^-8,
// -2^-3, -2^-4, -2^-24; negative ones as a subtraction); multiplying a Montgomery representation by
// an integer is the same product
__device__ __forceinline__ unsigned vterm(int j, unsigned sum, unsigned x) {
    unsigned d = madd(x, x);
    switch (j) {
        case 0: return msub(sum, d);
        case 1: return madd(sum, x);
        case 2: return madd(sum, d);
        case 3: return madd(sum, half(x));
        case 4: return madd(sum, madd(d, x));
        case 5: return madd(sum, madd(d, d));
        case 6: return msub(sum, half(x));
        case 7: return msub(sum, madd(d, x));
        case 8: return msub(sum, madd(d, d));
        case 9: return madd(sum, div2k(x, 8));
        case 10: return madd(sum, div2k(x, 3));
        case 11: return madd(sum, div2k(x, 24));
        case 12: return msub(sum, div2k(x, 8));
        case 13: return msub(sum, div2k(x, 3));
        case 14: return msub(sum, div2k(x, 4));
        default: return msub(sum, div2k(x, 24));
    }
}
// x < 2^35 -> x mod p (2^31 = 2^24 - 1 mod p)
__device__ __forceinline__ unsigned red35(unsigned long long x) {
    unsigned r = (unsigned)(x & 0x7fffffffu) + (unsigned)(x >> 31) * 0xffffffu;
    return r >= P ? r - P : r;
}
__constant__ unsigned EI[64], EF[64], II[20], V[16];

__device__ __forceinline__ void ext_lin(unsigned *s) {
    // each block of 4 times [2 3 1 1; 1 2 3 1; 1 1 2 3; 3 1 1 2], then plus the column sums
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned *x = s + 4 * k;
        unsigned t01 = madd(x[0], x[1]), t23 = madd(x[2], x[3]);
        unsigned t0123 = madd(t01, t23);
        unsigned t01123 = madd(t0123, x[1]), t01233 = madd(t0123, x[3]);
        unsigned y3 = madd(t01233, madd(x[0], x[0]));
        unsigned y1 = madd(t01123, madd(x[2], x[2]));
        unsigned y0 = madd(t01123, t01);
        unsigned y2 = madd(t01233, t23);
        x[0] = y0; x[1] = y1; x[2] = y2; x[3] = y3;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned c = madd(madd(s[j], s[4 + j]), madd(s[8 + j], s[12 + j]));
        s[j] = madd(s[j], c); s[4 + j] = madd(s[4 + j], c); s[8 + j] = madd(s[8 + j], c); s[12 + j] = madd(s[12 + j], c);
    }
}

// the permutation of s, in Montgomery form
__device__ __forceinline__ void perm_m(unsigned *s) {
    ext_lin(s);
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) s[j] = cube(madd(s[j], EI[16 * r + j]));
        ext_lin(s);
    }
    #pragma unroll 4
    for (int r = 0; r < 20; r++) {
        s[0] = cube(madd(s[0], II[r]));
        unsigned long long acc = 0;              // the sum reduced once
        #pragma unroll
        for (int j = 0; j < 16; j++) acc += s[j];
        const unsigned sum = red35(acc);
        #pragma unroll
        for (int j = 0; j < 16; j++) s[j] = vterm(j, sum, s[j]);
    }
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) s[j] = cube(madd(s[j], EF[16 * r + j]));
        ext_lin(s);
    }
}
__device__ __forceinline__ unsigned to_m(unsigned x) { return mmul(x, %(r2)du); }
__device__ __forceinline__ unsigned from_m(unsigned x) { return mmul(x, 1u); }

extern "C" __global__ void p2_permute(unsigned *st, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned s[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) s[j] = to_m(st[16 * i + j]);
    perm_m(s);
    #pragma unroll
    for (int j = 0; j < 16; j++) st[16 * i + j] = from_m(s[j]);
}

// Merkle leaves of the main commitment (zk/mhash.py): leaf l of a chunk of ncols <= 64 codeword
// rows is the sponge of symbols 4l..4l+3 of each row, row-major (4 ncols elements);
// chain = 0: state[l] = digest; chain = 1: state[l] = compress(state[l], digest).
extern "C" __global__ void p2_leaf_chunk(const unsigned *cw, long long stride, int ncols,
                                         long long nleaves, unsigned *state, int chain) {
    for (long long leaf = (long long)blockIdx.x * blockDim.x + threadIdx.x; leaf < nleaves;
         leaf += (long long)gridDim.x * blockDim.x) {
        unsigned s[16];
        #pragma unroll
        for (int j = 0; j < 16; j++) s[j] = 0;
        for (int c = 0; c < ncols; c += 2) {          // a rate block: the symbols of rows c and c + 1
            uint4 a = *reinterpret_cast<const uint4*>(cw + c * stride + 4 * leaf);
            s[0] = to_m(a.x); s[1] = to_m(a.y); s[2] = to_m(a.z); s[3] = to_m(a.w);
            if (c + 1 < ncols) {
                uint4 b = *reinterpret_cast<const uint4*>(cw + (c + 1) * stride + 4 * leaf);
                s[4] = to_m(b.x); s[5] = to_m(b.y); s[6] = to_m(b.z); s[7] = to_m(b.w);
            }
            perm_m(s);
        }
        unsigned *st = state + leaf * 8;
        if (chain) {
            #pragma unroll
            for (int j = 0; j < 8; j++) { s[8 + j] = s[j]; s[j] = to_m(st[j]); }
            perm_m(s);
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) st[j] = from_m(s[j]);
    }
}

// out[i] = compress(in[2i], in[2i + 1]) on 8-element digests
extern "C" __global__ void p2_node_hash(const unsigned *in, long long nout, unsigned *out) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nout) return;
    unsigned s[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) s[j] = to_m(in[16 * i + j]);
    perm_m(s);
    #pragma unroll
    for (int j = 0; j < 8; j++) out[8 * i + j] = from_m(s[j]);
}
"""

_mod = None


def _module():
    global _mod
    if _mod is None:
        src = _SRC % dict(pinv=_PINV, r2=(R * R) % P)
        _mod = cp.RawModule(code=src, options=("-std=c++17",))
        for name, arr in (("EI", P2.RC16_EXT_INITIAL), ("EF", P2.RC16_EXT_FINAL), ("II", P2.RC16_INTERNAL), ("V", P2.V16)):
            ptr = _mod.get_global(name)
            vals = np.array([_mont(v) for v in np.asarray(arr).reshape(-1)], dtype=np.uint32)
            cp.ndarray(vals.shape, cp.uint32, ptr).set(vals)
    return _mod


def permute(st):
    """st: (N, 16) uint32 cupy array of values below p, permuted in place; returns it."""
    k = _module().get_function("p2_permute")
    n = st.shape[0]
    k(((n + 255) // 256,), (256,), (st, np.int64(n)))
    return st


def leaf_chunk(rows, state, chain):
    """rows (n <= 64, N) int32 codeword rows (torch) -> the leaf states (N/4, 8) (see p2_leaf_chunk)."""
    from . import kern
    n, N = rows.shape
    nl = N // 4
    kern.launch(_module().get_function("p2_leaf_chunk"), min((nl + 255) // 256, 1 << 16), 256,
                [kern.ptr(rows), kern.i64(rows.stride(0)), kern.i32(n), kern.i64(nl), kern.ptr(state),
                 kern.i32(chain)])


def node_hash(cur, nxt):
    """cur (2m, 8) int32 torch digests -> nxt (m, 8), the compression of each pair."""
    from . import kern
    m = nxt.shape[0]
    kern.launch(_module().get_function("p2_node_hash"), (m + 255) // 256, 256,
                [kern.ptr(cur), kern.i64(m), kern.ptr(nxt)])
