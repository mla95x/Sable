// Warp-cooperative transcript steps on a device B3S (b3s.h).  All 32 lanes of one warp call
// these with the same arguments and take the same branches; lane j < 16 holds word j of the
// current block, so a block is filled in one parallel step and compressions read their message
// through shuffles (registers only).  Bit-identical to tr_absorb / tr_challenge of b3s.h.
// With -DTR_P2 the same steps run the Poseidon2 sponge of p2s.cuh: every lane computes the same
// state, lane 0 writes the results.
#pragma once
#include "b3s.h"

#define B3W_ALL 0xffffffffu

__device__ __forceinline__ int b3w_lane() { return threadIdx.x & 31; }

#ifdef TR_P2
// The sponge state is spread over the warp: lane l holds element l & 15 (lanes 16..31 mirror 0..15),
// so a permutation runs its 16 S-boxes in parallel and mixes through width-16 shuffles.  The lane's
// round constants are loaded once per b3w_load.
struct B3W {
  uint32_t x;              // state element lane & 15 (Montgomery form)
  uint32_t nin, nout;
  uint32_t ei[4], ef[4], v;
  B3S* g;
};

__device__ __forceinline__ int p2w_i() { return threadIdx.x & 15; }
__device__ __forceinline__ uint32_t p2w_get(uint32_t x, int j) { return __shfl_sync(B3W_ALL, x, j, 16); }
__device__ __forceinline__ uint32_t p2w_xor(uint32_t x, int m) { return __shfl_xor_sync(B3W_ALL, x, m, 16); }

// p2s_ext_lin on the distributed state
__device__ __forceinline__ uint32_t p2w_ext_lin(uint32_t x) {
  const int i = p2w_i(), b = i & ~3;
  const uint32_t x0 = p2w_get(x, b), x1 = p2w_get(x, b + 1), x2 = p2w_get(x, b + 2), x3 = p2w_get(x, b + 3);
  const uint32_t t01 = p2s_add(x0, x1), t23 = p2s_add(x2, x3), t0123 = p2s_add(t01, t23);
  uint32_t y;
  switch (i & 3) {
    case 0: y = p2s_add(p2s_add(t0123, x1), t01); break;
    case 1: y = p2s_add(p2s_add(t0123, x1), p2s_add(x2, x2)); break;
    case 2: y = p2s_add(p2s_add(t0123, x3), t23); break;
    default: y = p2s_add(p2s_add(t0123, x3), p2s_add(x0, x0)); break;
  }
  uint32_t c = p2s_add(y, p2w_xor(y, 4));
  c = p2s_add(c, p2w_xor(c, 8));
  return p2s_add(y, c);
}

__device__ __forceinline__ void p2w_perm(B3W& f) {
  uint32_t x = p2w_ext_lin(f.x);
#pragma unroll
  for (int r = 0; r < 4; r++) x = p2w_ext_lin(p2s_cube(p2s_add(x, f.ei[r])));
  const bool z = p2w_i() == 0;
#pragma unroll 4
  for (int r = 0; r < 20; r++) {
    const uint32_t t = p2s_cube(p2s_add(x, P2S_II[r]));
    x = z ? t : x;
    uint32_t sum = p2s_add(x, p2w_xor(x, 1));
    sum = p2s_add(sum, p2w_xor(sum, 2));
    sum = p2s_add(sum, p2w_xor(sum, 4));
    sum = p2s_add(sum, p2w_xor(sum, 8));
    x = p2s_add(sum, p2s_mul(x, f.v));
  }
#pragma unroll
  for (int r = 0; r < 4; r++) x = p2w_ext_lin(p2s_cube(p2s_add(x, f.ef[r])));
  f.x = x;
}

__device__ __forceinline__ void b3w_load(B3W& f, B3S* s) {
  const int i = p2w_i();
  f.g = s;
  f.x = s->s[i];
  f.nin = s->nin;
  f.nout = s->nout;
  for (int r = 0; r < 4; r++) { f.ei[r] = P2S_EI[16 * r + i]; f.ef[r] = P2S_EF[16 * r + i]; }
  f.v = P2S_V[i];
}

__device__ __forceinline__ void b3w_store(const B3W& f) {
  __syncwarp();
  if (b3w_lane() < 16) f.g->s[b3w_lane()] = f.x;
  if (b3w_lane() == 0) { f.g->nin = f.nin; f.g->nout = f.nout; }
  __syncwarp();
}

// p2s_elem
__device__ __forceinline__ void p2w_elem(B3W& f, uint32_t v) {
  f.nout = 0;
  if ((uint32_t)p2w_i() == f.nin) f.x = p2s_to_m(v);
  if (++f.nin == 8) {
    p2w_perm(f);
    f.nin = 0;
  }
}

// p2s_squeeze (the same value in every lane)
__device__ __forceinline__ uint32_t p2w_squeeze(B3W& f) {
  if (f.nin || !f.nout) {
    p2w_perm(f);
    f.nin = 0;
    f.nout = 8;
  }
  return p2s_from_m(p2w_get(f.x, 8 - f.nout--));
}

// p2s_absorb_words: the words are read 32 at a time, one per lane
template <class Word>
__device__ __forceinline__ void p2w_absorb_words(B3W& f, Word word, uint64_t n) {
  const uint64_t nw = (n + 3) / 4;
  const int l = b3w_lane();
  bool ok = n % 4 == 0;
  for (uint64_t b = 0; b < nw && ok; b += 32)
    ok = __all_sync(B3W_ALL, b + l >= nw || word(b + l) < P2S_P);
  p2w_elem(f, (uint32_t)(2 * n + (ok ? 0 : 1)));
  for (uint64_t b = 0; b < nw; b += 32) {
    const uint32_t wl = b + l < nw ? word(b + l) : 0u;
    const int m = nw - b < 32 ? (int)(nw - b) : 32;
    for (int q = 0; q < m; q++) {
      const uint32_t w = __shfl_sync(B3W_ALL, wl, q);
      if (ok) {
        p2w_elem(f, w);
      } else {
        p2w_elem(f, w & 0xffffu);
        p2w_elem(f, w >> 16);
      }
    }
  }
}

// absorb the stream of an 8-byte LE length n and n bytes; get(s) returns stream byte s
template <class Get>
__device__ __forceinline__ void b3w_absorb(B3W& f, Get get, uint64_t L) {
  const uint64_t n = L - 8;
  p2w_absorb_words(f, [&](uint64_t j) -> uint32_t {
    uint32_t w = 0;
    for (int b = 0; b < 4; b++)
      if (4 * j + b < n) w |= (get(8 + 4 * j + b) & 0xffu) << (8 * b);
    return w;
  }, n);
}

__device__ __forceinline__ void b3w_challenge(B3W& f, int k, uint32_t* vals) {
  for (int i = 0; i < k; i++) {
    const uint32_t v = p2w_squeeze(f);
    if (b3w_lane() == 0) vals[i] = v;
  }
  __syncwarp();
}

// one transcript send of the words word(0..nb/4)
template <class Word>
__device__ __forceinline__ void b3w_send_words(B3W& f, Word word, uint64_t nb) {
  p2w_absorb_words(f, word, nb);
}
#else

struct B3W {
  uint32_t cv[8];
  uint32_t bw;             // lane j < 16: pending block word j (bytes beyond len are 0)
  uint64_t cc;             // blocks compressed
  uint32_t len;            // pending block length
  B3S* g;
};

__device__ __forceinline__ void b3w_load(B3W& f, B3S* s) {
  const int l = b3w_lane();
  f.g = s;
#pragma unroll
  for (int i = 0; i < 8; i++) f.cv[i] = s->cv[i];
  f.bw = l < 16 ? ((const uint32_t*)s->block)[l] : 0u;
  f.cc = s->counter;
  f.len = s->block_len;
}

__device__ __forceinline__ void b3w_store(const B3W& f) {
  const int l = b3w_lane();
  B3S* s = f.g;
  __syncwarp();
  if (l < 16) ((uint32_t*)s->block)[l] = f.bw;
  if (l == 0) {
#pragma unroll
    for (int i = 0; i < 8; i++) s->cv[i] = f.cv[i];
    s->counter = f.cc;
    s->block_len = f.len;
  }
  __syncwarp();
}

__device__ __forceinline__ void b3w_msg(const B3W& f, uint32_t m[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) m[i] = __shfl_sync(B3W_ALL, f.bw, i);
}

// compress the full pending block into the chaining value
__device__ __forceinline__ void b3w_block_done(B3W& f) {
  uint32_t m[16], o[16];
  b3w_msg(f, m);
  b3s_compress(f.cv, m, f.cc, 64, 0u, o);
#pragma unroll
  for (int i = 0; i < 8; i++) f.cv[i] = o[i];
  f.cc++;
  f.len = 0;
  f.bw = 0;
}

// absorb L bytes; get(s) returns stream byte s (called by every lane, s may be out of range)
template <class Get>
__device__ __forceinline__ void b3w_absorb(B3W& f, Get get, uint64_t L) {
  const int l = b3w_lane();
  uint64_t pos = 0;
  while (pos < L) {
    if (f.len == 64) b3w_block_done(f);
    uint32_t n = 64 - f.len;
    if (L - pos < n) n = (uint32_t)(L - pos);
    uint32_t w = f.bw;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int p = 4 * (l & 15) + b;
      const bool in = l < 16 && p >= (int)f.len && p < (int)(f.len + n);
      const uint32_t v = get(in ? pos + (uint64_t)(p - (int)f.len) : pos);
      if (in) w |= (v & 0xffu) << (8 * b);
    }
    f.bw = w;
    f.len += n;
    pos += n;
  }
}

// Transcript.challenge_base(k) into vals (written by lane 0): the digest of 4 (k - got + 4) bytes
// is read 8 words at a time; its first min(32, 4 (k - got + 4)) bytes are re-absorbed after
// "squeeze".
__device__ __forceinline__ void b3w_challenge(B3W& f, int k, uint32_t* vals) {
  const int l = b3w_lane();
  int got = 0;
  {                                // one squeeze of k + 8 + ceil(k / 16) words (transcript.chal_words)
    const int nw = k + 8 + (k + 15) / 16;
    uint32_t w[16];
    b3w_msg(f, w);
    uint32_t fw = 0;               // lane i < 8: word i of the first output block
    int taken = 0;
    for (int blk = 0; 8 * blk < nw; blk++) {
      uint32_t o[16];
      b3s_compress(f.cv, w, (uint64_t)(blk >> 1), f.len, B3S_CHUNK_END | B3S_ROOT, o);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint32_t d = o[(blk & 1) * 8 + i];
        if (blk == 0 && l == i) fw = d;
        const uint32_t x = d & 0x7FFFFFFFu;
        if (8 * blk + i < nw && x < MP && got + taken < k) {
          if (l == 0) vals[got + taken] = x;
          taken++;
        }
      }
    }
    // update(state, "squeeze"), update(state, the first 32 bytes)
    const uint64_t nf = 32;
    b3w_absorb(f, [&](uint64_t s) -> uint32_t {
      const uint32_t sq = s < 4 ? 0x65757173u : 0x00657a65u;   // "sque" "eze"
      const int q = s < 7 ? 0 : (int)((s - 7) >> 2);
      const uint32_t wd = __shfl_sync(B3W_ALL, fw, q & 7);
      if (s < 7) return sq >> (8 * (s & 3));
      return wd >> (8 * ((s - 7) & 3));
    }, 7 + nf);
    got += taken;
  }
  if (l == 0)
    for (int i = got; i < k; i++) vals[i] = 0;   // a shortfall (about 2^-44): the verifier rejects
  __syncwarp();
}

// stream = the 8-byte LE length nb, then the bytes of words src[0..]: one transcript send
template <class Word>
__device__ __forceinline__ void b3w_send_words(B3W& f, Word word, uint64_t nb) {
  b3w_absorb(f, [&](uint64_t s) -> uint32_t {
    if (s < 8) return (uint32_t)(nb >> (8 * s));
    const uint64_t t = s - 8;
    return word(t >> 2) >> (8 * (t & 3));
  }, 8 + nb);
}

#endif  // TR_P2

// transcript round: absorb nw field words (as bytes; copied to msg), then a D-challenge into r
__device__ __forceinline__ void b3w_round(B3S* st, const uint32_t* sums, int nw, uint32_t* msg, uint32_t* r, int D) {
  B3W f;
  b3w_load(f, st);
  const volatile uint32_t* vs = (const volatile uint32_t*)sums;
  if (msg)
    for (int i = b3w_lane(); i < nw; i += 32) msg[i] = vs[i];
  b3w_send_words(f, [&](uint64_t i) -> uint32_t { return i < (uint64_t)nw ? vs[i] : 0u; }, 4 * (uint64_t)nw);
  if (r) b3w_challenge(f, D, r);
  b3w_store(f);
}
