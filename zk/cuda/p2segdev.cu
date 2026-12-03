// The Poseidon2 permutation rows of zk/recur/p2dom.py on the GPU (zk/recur/p2segdev.py): a port of p2w_seg_c
// (zk/cuda/b3s_host.cpp), one thread per row, with the same program arrays and the same u64 reductions, so the
// columns are bit-identical.  Column j < 16 of a segment is input j; step s (st[5 s ..]: kind, dst, t0, nt, c)
// sets column dst to c + sum of tc[2 t + 1] * column tc[2 t] over terms t0 <= t < t0 + nt, cubed when kind is
// 1; the segment's outputs are the forms of[3 j ..] (t0, nt, c).  Values are stored in u32 (below p).
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
#define SMP 2130706433ULL

__device__ __forceinline__ u64 seg_form(const u32* v, const i64* __restrict__ tc, i64 t0, i64 nt, i64 c) {
  u64 a = (u64)c;
  for (i64 t = t0; t < t0 + nt; t++) a = (a + (u64)v[tc[2 * t]] * (u64)tc[2 * t + 1]) % SMP;
  return a;
}

// Rows lo <= r < hi of segment k, from the permutation inputs xin (rows, 16): segments 0..k-1 are run to
// obtain segment k's inputs (no columns stored), then segment k's ncols columns are written to
// cols[j * (hi - lo) + r - lo].  Programs of all segments are concatenated: segment s's steps start at
// st + 5 sst[s] (nst[s] of them), its output forms at of + 3 * 16 s; tc is shared.
extern "C" __global__ void p2seg(const u32* __restrict__ xin, i64 lo, i64 hi, int k,
                                 const i64* __restrict__ st, const int* __restrict__ sst, const int* __restrict__ nst,
                                 const i64* __restrict__ tc, const i64* __restrict__ of, int ncols,
                                 int* __restrict__ cols) {
  i64 r = lo + (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hi) return;
  u32 v[256];
  u32 s[16];
  for (int j = 0; j < 16; j++) s[j] = xin[16 * r + j];
  for (int seg = 0; seg <= k; seg++) {
    for (int j = 0; j < 16; j++) v[j] = s[j];
    const i64* q0 = st + 5 * (i64)sst[seg];
    for (int i = 0; i < nst[seg]; i++) {
      const i64* q = q0 + 5 * i;
      u64 a = seg_form(v, tc, q[2], q[3], q[4]);
      if (q[0]) a = a * a % SMP * a % SMP;
      v[q[1]] = (u32)a;
    }
    if (seg < k) {
      const i64* o = of + 3 * 16 * (i64)seg;
      for (int j = 0; j < 16; j++) s[j] = (u32)seg_form(v, tc, o[3 * j], o[3 * j + 1], o[3 * j + 2]);
    }
  }
  const i64 n = hi - lo;
  for (int j = 0; j < ncols; j++) cols[(i64)j * n + (r - lo)] = (int)v[j];
}
