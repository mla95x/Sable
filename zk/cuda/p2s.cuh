// The Fiat-Shamir hash with ZK_HASH=poseidon2 (built with -DTR_P2: b3s.h includes this file in place
// of its BLAKE3 code, and the state type keeps its name B3S): a duplex sponge over Poseidon2
// KoalaBear width 16 (zk/poseidon2.py), rate 8, with the transcript API of b3s.h, compiled both for
// the host (ctypes library) and the device (NVRTC).
//   An element is absorbed by overwriting the next rate cell; the permutation runs when 8 are
//   pending.  A squeeze permutes first if inputs are pending or the outputs are used up, then
//   returns the rate cells in order.
//   A message of n bytes is absorbed as a header element, then its payload: if n % 4 == 0 and every
//   little-endian 32-bit word is below p (field messages, Poseidon2 digests), header 2n and one
//   element per word; otherwise header 2n + 1 and the zero-padded words as two 16-bit elements
//   (low, high).  The encoding is injective and prefix-free.
//   Challenges are squeezed elements (uniform, no rejection).  Query positions and the proof of work
//   read the low 24 bits of squeezed elements (2^24 divides p - 1, so they are uniform up to 2^-31):
//   a position of nbits is the concatenation of ceil(nbits / 24) such chunks (low chunk first),
//   and a proof of work of `bits` passes when the low min(24, rest) bits of each of its
//   ceil(bits / 24) elements are zero.
// The state holds the sponge in Montgomery form (radix 2^32).
#pragma once
#ifdef __CUDACC__
#define P2HD __device__
#define P2NI __device__ __noinline__   // one copy per module: the fused sumcheck kernels build quickly
#define P2C __constant__
#else
#define P2HD
#define P2NI inline
#define P2C static const
#include <cstdint>
#include <cstring>
#endif
#include "p2c.cuh"

#define P2S_P 0x7f000001u

struct B3S {
  uint32_t s[16];          // sponge state (Montgomery form)
  uint32_t nin;            // rate cells overwritten since the last permutation
  uint32_t nout;           // squeezable rate cells left
  uint32_t pad_[2];
};

P2HD inline uint32_t p2s_mul(uint32_t a, uint32_t b) {
  uint64_t t = (uint64_t)a * b;
  uint32_t m = (uint32_t)t * P2S_PINV;
  uint64_t u = (t + (uint64_t)m * P2S_P) >> 32;
  return u >= P2S_P ? (uint32_t)(u - P2S_P) : (uint32_t)u;
}
P2HD inline uint32_t p2s_add(uint32_t a, uint32_t b) { uint32_t s = a + b; return s >= P2S_P ? s - P2S_P : s; }
P2HD inline uint32_t p2s_cube(uint32_t x) { return p2s_mul(p2s_mul(x, x), x); }
P2HD inline uint32_t p2s_to_m(uint32_t x) { return p2s_mul(x, P2S_R2); }
P2HD inline uint32_t p2s_from_m(uint32_t x) { return p2s_mul(x, 1u); }

P2HD inline void p2s_ext_lin(uint32_t* s) {
  // each block of 4 times [2 3 1 1; 1 2 3 1; 1 1 2 3; 3 1 1 2], then plus the column sums
  for (int k = 0; k < 4; k++) {
    uint32_t* x = s + 4 * k;
    uint32_t t01 = p2s_add(x[0], x[1]), t23 = p2s_add(x[2], x[3]);
    uint32_t t0123 = p2s_add(t01, t23);
    uint32_t t01123 = p2s_add(t0123, x[1]), t01233 = p2s_add(t0123, x[3]);
    uint32_t y3 = p2s_add(t01233, p2s_add(x[0], x[0]));
    uint32_t y1 = p2s_add(t01123, p2s_add(x[2], x[2]));
    uint32_t y0 = p2s_add(t01123, t01);
    uint32_t y2 = p2s_add(t01233, t23);
    x[0] = y0; x[1] = y1; x[2] = y2; x[3] = y3;
  }
  for (int j = 0; j < 4; j++) {
    uint32_t c = p2s_add(p2s_add(s[j], s[4 + j]), p2s_add(s[8 + j], s[12 + j]));
    s[j] = p2s_add(s[j], c); s[4 + j] = p2s_add(s[4 + j], c);
    s[8 + j] = p2s_add(s[8 + j], c); s[12 + j] = p2s_add(s[12 + j], c);
  }
}

// the permutation, in Montgomery form
P2NI void p2s_perm(uint32_t* s) {
  p2s_ext_lin(s);
  for (int r = 0; r < 4; r++) {
    for (int j = 0; j < 16; j++) s[j] = p2s_cube(p2s_add(s[j], P2S_EI[16 * r + j]));
    p2s_ext_lin(s);
  }
  for (int r = 0; r < 20; r++) {
    s[0] = p2s_cube(p2s_add(s[0], P2S_II[r]));
    uint32_t sum = 0;
    for (int j = 0; j < 16; j++) sum = p2s_add(sum, s[j]);
    for (int j = 0; j < 16; j++) s[j] = p2s_add(sum, p2s_mul(s[j], P2S_V[j]));
  }
  for (int r = 0; r < 4; r++) {
    for (int j = 0; j < 16; j++) s[j] = p2s_cube(p2s_add(s[j], P2S_EF[16 * r + j]));
    p2s_ext_lin(s);
  }
}

P2HD inline void b3s_init(B3S* st) {
  for (int i = 0; i < 16; i++) st->s[i] = 0;
  st->nin = 0; st->nout = 0; st->pad_[0] = 0; st->pad_[1] = 0;
}

P2HD inline void p2s_elem(B3S* st, uint32_t x) {
  st->nout = 0;
  st->s[st->nin++] = p2s_to_m(x);
  if (st->nin == 8) {
    p2s_perm(st->s);
    st->nin = 0;
  }
}

P2HD inline uint32_t p2s_squeeze(B3S* st) {
  if (st->nin || !st->nout) {
    p2s_perm(st->s);
    st->nin = 0;
    st->nout = 8;
  }
  return p2s_from_m(st->s[8 - st->nout--]);
}

// one message of n bytes whose little-endian 32-bit word j (zero-padded) is word(j)
template <class Word>
P2HD inline void p2s_absorb_words(B3S* st, Word word, uint64_t n) {
  const uint64_t nw = (n + 3) / 4;
  bool f = n % 4 == 0;
  for (uint64_t j = 0; j < nw && f; j++) f = word(j) < P2S_P;
  p2s_elem(st, (uint32_t)(2 * n + (f ? 0 : 1)));
  for (uint64_t j = 0; j < nw; j++) {
    const uint32_t w = word(j);
    if (f) {
      p2s_elem(st, w);
    } else {
      p2s_elem(st, w & 0xffffu);
      p2s_elem(st, w >> 16);
    }
  }
}

P2HD inline uint32_t p2s_word(const uint8_t* d, uint64_t n, uint64_t j) {
  uint32_t w = 0;
  for (int b = 0; b < 4; b++)
    if (4 * j + b < n) w |= (uint32_t)d[4 * j + b] << (8 * b);
  return w;
}

// transcript: absorb(data), one message
P2HD inline void tr_absorb(B3S* st, const uint8_t* d, uint64_t n) {
  p2s_absorb_words(st, [&](uint64_t j) -> uint32_t { return p2s_word(d, n, j); }, n);
}

// transcript: k base-field challenges
P2HD inline void tr_challenge(B3S* st, int k, uint32_t* vals) {
  for (int i = 0; i < k; i++) vals[i] = p2s_squeeze(st);
}

// a query position of nbits <= 48 bits
P2HD inline uint64_t p2s_bits(B3S* st, int nbits) {
  uint64_t q = 0;
  for (int sh = 0; sh < nbits; sh += 24) q |= (uint64_t)(p2s_squeeze(st) & 0xffffffu) << sh;
  return nbits >= 64 ? q : q & ((1ull << nbits) - 1);
}

// proof of work: after absorbing the 8-byte nonce message, the low bits of the squeezed elements are 0
// circuit: also require every squeezed element to differ from p - 1 = 127 * 2^24, whose low 24 bits are 0
// but which the recursive circuit cannot decompose (it bounds the high part by 126, zk/recur/p2chip.py);
// the prover grinds with circuit = true, the verifier accepts either
P2HD inline bool p2s_grind_ok2(const B3S* st, uint64_t nonce, int bits, bool circuit) {
  B3S c = *st;
  uint8_t nb[8];
  for (int i = 0; i < 8; i++) nb[i] = (uint8_t)(nonce >> (8 * i));
  tr_absorb(&c, nb, 8);
  bool ok = true;
  for (int r = bits; r > 0; r -= 24) {
    const int k = r < 24 ? r : 24;
    const uint32_t e = p2s_squeeze(&c);
    ok = ok && (e & ((1u << k) - 1)) == 0 && !(circuit && e == P2S_P - 1);
  }
  return ok;
}
P2HD inline bool p2s_grind_ok(const B3S* st, uint64_t nonce, int bits) { return p2s_grind_ok2(st, nonce, bits, false); }
