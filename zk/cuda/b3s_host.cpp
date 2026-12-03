#include <omp.h>
#include "b3s.h"

extern "C" {
// One segment of the Poseidon2 rows of zk/recur/p2dom.py for n rows: column j < 16 is input j (sin,
// (n, 16)); step s (st[5 s ..]: kind, dst, t0, nt, c) sets column dst to c + sum of tc[2 t + 1] * column
// tc[2 t] over terms t0 <= t < t0 + nt, cubed when kind is 1; sout (n, 16) gets the output forms
// of (of[3 i ..]: t0, nt, c); cols (ncols, n) gets the columns.
void p2w_seg_c(int64_t n, const uint32_t* sin, int nst, const int64_t* st, const int64_t* tc,
               const int64_t* of, int ncols, int32_t* cols, uint32_t* sout) {
  const uint64_t P = 2130706433ULL;
  auto form = [&](const uint64_t* v, int64_t t0, int64_t nt, int64_t c) {
    uint64_t a = (uint64_t)c;
    for (int64_t t = t0; t < t0 + nt; t++) a = (a + v[tc[2 * t]] * (uint64_t)tc[2 * t + 1]) % P;
    return a;
  };
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    uint64_t v[256];
    for (int j = 0; j < 16; j++) v[j] = sin[16 * i + j];
    for (int s = 0; s < nst; s++) {
      const int64_t* q = st + 5 * s;
      uint64_t a = form(v, q[2], q[3], q[4]);
      if (q[0]) a = a * a % P * a % P;
      v[q[1]] = a;
    }
    for (int j = 0; j < ncols; j++) cols[(int64_t)j * n + i] = (int32_t)v[j];
    for (int j = 0; j < 16; j++) sout[16 * i + j] = (uint32_t)form(v, of[3 * j], of[3 * j + 1], of[3 * j + 2]);
  }
}
uint64_t b3s_size() { return sizeof(B3S); }
void b3s_init_c(B3S* s) { b3s_init(s); }
#ifdef TR_P2
void p2s_absorb_c(B3S* s, const uint8_t* d, uint64_t n) { tr_absorb(s, d, n); }
void p2s_challenge_c(B3S* s, int k, uint32_t* vals) { tr_challenge(s, k, vals); }
void p2s_bits_c(B3S* s, int nbits, int k, uint64_t* out) { for (int i = 0; i < k; i++) out[i] = p2s_bits(s, nbits); }
int p2s_grind_ok_c(const B3S* s, uint64_t nonce, int bits) { return p2s_grind_ok(s, nonce, bits); }
void p2s_perm_c(uint32_t* x, int64_t n) {          // n canonical states of 16 (tests)
  for (int64_t i = 0; i < n; i++) {
    uint32_t* s = x + 16 * i;
    for (int j = 0; j < 16; j++) s[j] = p2s_to_m(s[j]);
    p2s_perm(s);
    for (int j = 0; j < 16; j++) s[j] = p2s_from_m(s[j]);
  }
}
// Permutations t0 <= t < t1 of a list, in order: input j of t reads out[r] (r >= 0: an earlier
// output 16 t' + j') or ov[-1 - r] (r < 0), with r = alt[16 t + j] when bit[t] and that is not
// INT64_MIN, else src[16 t + j]; xin gets the inputs and out the outputs (canonical).
void p2s_eval_c(int64_t t0, int64_t t1, const int64_t* src, const int64_t* alt, const uint8_t* bit,
                const uint32_t* ov, uint32_t* out, uint32_t* xin) {
  for (int64_t t = t0; t < t1; t++) {
    uint32_t s[16];
    for (int j = 0; j < 16; j++) {
      int64_t r = src[16 * t + j];
      if (bit[t] && alt[16 * t + j] != INT64_MIN) r = alt[16 * t + j];
      xin[16 * t + j] = r >= 0 ? out[r] : ov[-1 - r];
      s[j] = p2s_to_m(xin[16 * t + j]);
    }
    p2s_perm(s);
    for (int j = 0; j < 16; j++) out[16 * t + j] = p2s_from_m(s[j]);
  }
}
// p2s_eval_c on nth threads (bit-identical): thread k takes the blocks b with b % nth == k (blk permutations
// each) in increasing order and waits for the inputs it reads (done[t'] of the referenced permutation t' < t,
// set with release order after out[16 t' ..] is written).  Every permutation reads only earlier ones, and each
// thread runs its blocks in order, so the wait always ends.
void p2s_eval_par_c(int64_t t0, int64_t t1, const int64_t* src, const int64_t* alt, const uint8_t* bit,
                    const uint32_t* ov, uint32_t* out, uint32_t* xin, int nth, int64_t blk, uint8_t* done) {
  #pragma omp parallel num_threads(nth)
  {
    int k = omp_get_thread_num(), T = omp_get_num_threads();
    for (int64_t b0 = t0 + (int64_t)k * blk; b0 < t1; b0 += (int64_t)T * blk) {
      int64_t b1 = b0 + blk < t1 ? b0 + blk : t1;
      for (int64_t t = b0; t < b1; t++) {
        uint32_t s[16];
        for (int j = 0; j < 16; j++) {
          int64_t r = src[16 * t + j];
          if (bit[t] && alt[16 * t + j] != INT64_MIN) r = alt[16 * t + j];
          uint32_t v;
          if (r >= 0) {
            int64_t d = r >> 4;
            if (d >= t0) while (!__atomic_load_n(&done[d], __ATOMIC_ACQUIRE)) __builtin_ia32_pause();
            v = out[r];
          } else v = ov[-1 - r];
          xin[16 * t + j] = v;
          s[j] = p2s_to_m(v);
        }
        p2s_perm(s);
        for (int j = 0; j < 16; j++) out[16 * t + j] = p2s_from_m(s[j]);
        __atomic_store_n(&done[t], 1, __ATOMIC_RELEASE);
      }
    }
  }
}
// lev[t] = 1 + the largest lev of the permutations t reads (src, and alt where set) for t0 <= t < t1, in order
// (permutations read only earlier ones): the dependency levels, for an evaluation order (p2s_eval_ord_c).
void p2s_levels_c(int64_t t0, int64_t t1, const int64_t* src, const int64_t* alt, int32_t* lev) {
  for (int64_t t = t0; t < t1; t++) {
    int32_t m = 0;
    for (int j = 0; j < 16; j++) {
      int64_t r = src[16 * t + j];
      if (r >= 0 && lev[r >> 4] > m) m = lev[r >> 4];
      r = alt[16 * t + j];
      if (r != INT64_MIN && r >= 0 && lev[r >> 4] > m) m = lev[r >> 4];
    }
    lev[t] = m + 1;
  }
}
// p2s_eval_par_c over the n permutations ord[0 .. n) (a permutation of [t0, t1) in a topological order, e.g. by
// level), thread k taking the blocks b with b % nth == k of that order: bit-identical, but a thread's next
// permutation is rarely waiting (the layer-1 structure is ~45 long chains: in index order the threads wait).
void p2s_eval_ord_c(int64_t t0, int64_t n, const int64_t* ord, const int64_t* src, const int64_t* alt,
                    const uint8_t* bit, const uint32_t* ov, uint32_t* out, uint32_t* xin, int nth, int64_t blk,
                    uint8_t* done) {
  #pragma omp parallel num_threads(nth)
  {
    int k = omp_get_thread_num(), T = omp_get_num_threads();
    for (int64_t b0 = (int64_t)k * blk; b0 < n; b0 += (int64_t)T * blk) {
      int64_t b1 = b0 + blk < n ? b0 + blk : n;
      for (int64_t i = b0; i < b1; i++) {
        int64_t t = ord[i];
        uint32_t s[16];
        for (int j = 0; j < 16; j++) {
          int64_t r = src[16 * t + j];
          if (bit[t] && alt[16 * t + j] != INT64_MIN) r = alt[16 * t + j];
          uint32_t v;
          if (r >= 0) {
            int64_t d = r >> 4;
            if (d >= t0) while (!__atomic_load_n(&done[d], __ATOMIC_ACQUIRE)) __builtin_ia32_pause();
            v = out[r];
          } else v = ov[-1 - r];
          xin[16 * t + j] = v;
          s[j] = p2s_to_m(v);
        }
        p2s_perm(s);
        for (int j = 0; j < 16; j++) out[16 * t + j] = p2s_from_m(s[j]);
        __atomic_store_n(&done[t], 1, __ATOMIC_RELEASE);
      }
    }
  }
}
#else
void b3s_update_c(B3S* s, const uint8_t* d, uint64_t n) { b3s_update(s, d, n); }
void b3s_digest_c(const B3S* s, uint8_t* out, uint64_t n) { b3s_digest(s, out, n); }
#endif
}
