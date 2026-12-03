// GPU evaluation of the recursive verifier's op DAG (zk/recur/dagdev.py): one launch per dependency level,
// one thread per node.  The arithmetic is a line-by-line port of vc_eval_dag (zk/cuda/vcore.cpp), with the
// same u64 reductions, so the node values are bit-identical to the host core's, edge cases included
// (inv(0) = 0, scalars taken as u64, emb zeroing limbs 4-7, D per node).  Values are stored as u32 limbs
// (canonical, below p), 8 per node.
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
typedef signed char i8;
#define DMP 0x7f000001ull

struct DX { u64 v[8]; };

__device__ __forceinline__ u64 d_ad(u64 a, u64 b) { u64 r = a + b; return r >= DMP ? r - DMP : r; }
__device__ __forceinline__ u64 d_sb(u64 a, u64 b) { return a >= b ? a - b : a + DMP - b; }
__device__ __forceinline__ u64 d_ml(u64 a, u64 b) { return (a * b) % DMP; }
__device__ u64 d_pw(u64 a, u64 e) { u64 r = 1; a %= DMP; while (e) { if (e & 1) r = d_ml(r, a); a = d_ml(a, a); e >>= 1; } return r; }
__device__ __forceinline__ u64 d_invb(u64 a) { return d_pw(a, DMP - 2); }

__device__ __forceinline__ DX d_zero() { DX r; for (int i = 0; i < 8; i++) r.v[i] = 0; return r; }
__device__ __forceinline__ DX d_add(const DX& a, const DX& b, int GD) { DX r = d_zero(); for (int i = 0; i < GD; i++) r.v[i] = d_ad(a.v[i], b.v[i]); return r; }
__device__ __forceinline__ DX d_sub(const DX& a, const DX& b, int GD) { DX r = d_zero(); for (int i = 0; i < GD; i++) r.v[i] = d_sb(a.v[i], b.v[i]); return r; }
__device__ __forceinline__ DX d_smul(const DX& a, u64 s, int GD) { DX r = d_zero(); for (int i = 0; i < GD; i++) r.v[i] = d_ml(a.v[i], s); return r; }

__device__ __forceinline__ void d_f2m(u64 a0, u64 a1, u64 b0, u64 b1, u64& r0, u64& r1) {
  r0 = (a0 * b0 % DMP + 3 * (a1 * b1 % DMP)) % DMP;
  r1 = (a0 * b1 % DMP + a1 * b0 % DMP) % DMP;
}
__device__ void d_f4m(const u64* a, const u64* b, u64* r) {
  u64 x0, x1, y0, y1, m0, m1;
  d_f2m(a[0], a[1], b[0], b[1], x0, x1);
  d_f2m(a[2], a[3], b[2], b[3], y0, y1);
  d_f2m(d_ad(a[0], a[2]), d_ad(a[1], a[3]), d_ad(b[0], b[2]), d_ad(b[1], b[3]), m0, m1);
  r[0] = d_ad(x0, d_ml(3, y1)); r[1] = d_ad(x1, y0);
  r[2] = d_sb(d_sb(m0, x0), y0); r[3] = d_sb(d_sb(m1, x1), y1);
}
__device__ __forceinline__ void d_f4mu(const u64* a, u64* r) { u64 t0 = d_ml(3, a[3]), t1 = a[2], t2 = a[0], t3 = a[1]; r[0] = t0; r[1] = t1; r[2] = t2; r[3] = t3; }
__device__ DX d_mul(const DX& a, const DX& b, int GD) {
  DX r = d_zero();
  if (GD == 4) { d_f4m(a.v, b.v, r.v); return r; }
  u64 x[4], y[4], m[4], s0[4], s1[4], yu[4];
  d_f4m(a.v, b.v, x); d_f4m(a.v + 4, b.v + 4, y);
  for (int i = 0; i < 4; i++) { s0[i] = d_ad(a.v[i], a.v[i + 4]); s1[i] = d_ad(b.v[i], b.v[i + 4]); }
  d_f4m(s0, s1, m); d_f4mu(y, yu);
  for (int i = 0; i < 4; i++) { r.v[i] = d_ad(x[i], yu[i]); r.v[i + 4] = d_sb(d_sb(m[i], x[i]), y[i]); }
  return r;
}
__device__ void d_f2inv(u64 a0, u64 a1, u64& r0, u64& r1) {
  u64 n = d_invb(d_sb(d_ml(a0, a0), d_ml(3, d_ml(a1, a1))));
  r0 = d_ml(a0, n); r1 = d_ml(d_sb(0, a1), n);
}
__device__ void d_f4inv(const u64* a, u64* r) {
  u64 s0, s1, t0, t1, i0, i1, c0, c1, d0, d1;
  d_f2m(a[0], a[1], a[0], a[1], s0, s1);
  d_f2m(a[2], a[3], a[2], a[3], t0, t1);
  d_f2inv(d_sb(s0, d_ml(3, t1)), d_sb(s1, t0), i0, i1);
  d_f2m(a[0], a[1], i0, i1, c0, c1);
  d_f2m(a[2], a[3], i0, i1, d0, d1);
  r[0] = c0; r[1] = c1; r[2] = d_sb(0, d0); r[3] = d_sb(0, d1);
}
__device__ DX d_inv(const DX& a, int GD) {
  DX r = d_zero();
  if (GD == 4) { d_f4inv(a.v, r.v); return r; }
  u64 aa[4], bb[4], bu[4], n[4], ni[4];
  d_f4m(a.v, a.v, aa); d_f4m(a.v + 4, a.v + 4, bb); d_f4mu(bb, bu);
  for (int i = 0; i < 4; i++) n[i] = d_sb(aa[i], bu[i]);
  d_f4inv(n, ni);
  d_f4m(a.v, ni, r.v); d_f4m(a.v + 4, ni, r.v + 4);
  for (int i = 4; i < 8; i++) r.v[i] = d_sb(0, r.v[i]);
  return r;
}

// Nodes order[lo..hi) (one dependency level: every operand already evaluated).
__device__ __forceinline__ void dag_node(i64 t, const int* __restrict__ order, const i8* __restrict__ kind,
                                         const i8* __restrict__ Dn, const int* __restrict__ A, const int* __restrict__ B,
                                         const i64* __restrict__ SC, u32* __restrict__ val) {
  const i64 i = order[t];
  const int k = kind[i];
  if (k < 2 || k > 11) return;
  const int GD = Dn[i];
  const i64 a = A[i], b = B[i];
  DX x = d_zero(), y = d_zero(), r = d_zero();
  if (a >= 0 && k != 11)
    for (int j = 0; j < 8; j++) x.v[j] = val[8 * a + j];
  if ((k == 3 || k == 4 || k == 7 || k == 10 || k == 11) && b >= 0)
    for (int j = 0; j < 8; j++) y.v[j] = val[8 * b + j];
  switch (k) {
    case 2: r = x; for (int j = 4; j < 8; j++) r.v[j] = 0; break;
    case 3: r = d_add(x, y, GD); break;
    case 4: r = d_sub(x, y, GD); break;
    case 5: r = d_sub(d_zero(), x, GD); break;
    case 6: r = d_smul(x, (u64)SC[i], GD); break;
    case 7: r = d_mul(x, y, GD); break;
    case 8: r = d_inv(x, GD); break;
    case 9: r = d_smul(x, (u64)val[8 * b], GD); break;
    case 10: r = d_add(d_smul(x, (u64)SC[i], GD), y, GD); break;
    case 11: r = y; break;
  }
  for (int j = 0; j < 8; j++) val[8 * i + j] = (u32)r.v[j];
}

extern "C" __global__ void dag_level(const int* __restrict__ order, i64 lo, i64 hi, const i8* __restrict__ kind,
                                     const i8* __restrict__ Dn, const int* __restrict__ A, const int* __restrict__ B,
                                     const i64* __restrict__ SC, u32* __restrict__ val) {
  i64 t = lo + (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= hi) return;
  dag_node(t, order, kind, Dn, A, B, SC, val);
}

// Levels l0 <= l < l1 (nodes order[off[l] .. off[l + 1])) by one block, a barrier between levels (the block's
// global writes are visible to it after __syncthreads): a run of narrow levels in one launch instead of one each.
extern "C" __global__ void dag_levels_block(const int* __restrict__ order, const i64* __restrict__ off, i64 l0, i64 l1,
                                            const i8* __restrict__ kind, const i8* __restrict__ Dn,
                                            const int* __restrict__ A, const int* __restrict__ B,
                                            const i64* __restrict__ SC, u32* __restrict__ val) {
  for (i64 l = l0; l < l1; l++) {
    const i64 lo = off[l], hi = off[l + 1];
    for (i64 t = lo + threadIdx.x; t < hi; t += blockDim.x) dag_node(t, order, kind, Dn, A, B, SC, val);
    __syncthreads();
  }
}


extern "C" __global__ void dag_level_pos(const int* __restrict__ order, i64 lo, i64 hi, const i8* __restrict__ kind,
                                     const i8* __restrict__ Dn, const i64* __restrict__ A, const i64* __restrict__ B,
                                     const i64* __restrict__ SC, u32* __restrict__ val) {
  i64 t = lo + (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= hi) return;
  // operands by position t (the chunk's arrays are in level order); the node, for its value, is order[t]
  const i64 i = (i64)(unsigned)order[t];
  const int k = kind[t];
  if (k < 2 || k > 11) return;
  const int GD = Dn[t];
  const i64 a = A[t], b = B[t];
  DX x = d_zero(), y = d_zero(), r = d_zero();
  if (a >= 0 && k != 11)
    for (int j = 0; j < 8; j++) x.v[j] = val[8 * a + j];
  if ((k == 3 || k == 4 || k == 7 || k == 10 || k == 11) && b >= 0)
    for (int j = 0; j < 8; j++) y.v[j] = val[8 * b + j];
  switch (k) {
    case 2: r = x; for (int j = 4; j < 8; j++) r.v[j] = 0; break;
    case 3: r = d_add(x, y, GD); break;
    case 4: r = d_sub(x, y, GD); break;
    case 5: r = d_sub(d_zero(), x, GD); break;
    case 6: r = d_smul(x, (u64)SC[t], GD); break;
    case 7: r = d_mul(x, y, GD); break;
    case 8: r = d_inv(x, GD); break;
    case 9: r = d_smul(x, (u64)val[8 * b], GD); break;
    case 10: r = d_add(d_smul(x, (u64)SC[t], GD), y, GD); break;
    case 11: r = y; break;
  }
  for (int j = 0; j < 8; j++) val[8 * i + j] = (u32)r.v[j];
}


// dag_level_pos with a per-shape stream plan (dagdev.StreamPlan): the operands of positions lo..hi (level order)
// as uint32 node ids (0xFFFFFFFF: none) and uint32 scalars, read by position t; the node is order[t].
__device__ __forceinline__ void dag_node_pos32(i64 t, const u32* __restrict__ order, const i8* __restrict__ kind,
                                               const i8* __restrict__ Dn, const u32* __restrict__ A,
                                               const u32* __restrict__ B, const u32* __restrict__ SC,
                                               u32* __restrict__ val) {
  const i64 i = (i64)order[t];
  const int k = kind[t];
  if (k < 2 || k > 11) return;
  const int GD = Dn[t];
  const u32 a = A[t], b = B[t];
  const u32 NONE = 0xFFFFFFFFu;
  DX x = d_zero(), y = d_zero(), r = d_zero();
  if (a != NONE && k != 11)
    for (int j = 0; j < 8; j++) x.v[j] = val[8 * (i64)a + j];
  if ((k == 3 || k == 4 || k == 7 || k == 10 || k == 11) && b != NONE)
    for (int j = 0; j < 8; j++) y.v[j] = val[8 * (i64)b + j];
  switch (k) {
    case 2: r = x; for (int j = 4; j < 8; j++) r.v[j] = 0; break;
    case 3: r = d_add(x, y, GD); break;
    case 4: r = d_sub(x, y, GD); break;
    case 5: r = d_sub(d_zero(), x, GD); break;
    case 6: r = d_smul(x, (u64)SC[t], GD); break;
    case 7: r = d_mul(x, y, GD); break;
    case 8: r = d_inv(x, GD); break;
    case 9: r = d_smul(x, (u64)val[8 * (i64)b], GD); break;
    case 10: r = d_add(d_smul(x, (u64)SC[t], GD), y, GD); break;
    case 11: r = y; break;
  }
  for (int j = 0; j < 8; j++) val[8 * i + j] = (u32)r.v[j];
}

extern "C" __global__ void dag_level_pos32(const u32* __restrict__ order, i64 lo, i64 hi, const i8* __restrict__ kind,
                                       const i8* __restrict__ Dn, const u32* __restrict__ A, const u32* __restrict__ B,
                                       const u32* __restrict__ SC, u32* __restrict__ val) {
  i64 t = lo + (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= hi) return;
  dag_node_pos32(t, order, kind, Dn, A, B, SC, val);
}

// dag_levels_block for the streamed operands: levels l0 <= l < l1 with positions off[l] .. off[l + 1] in the chunk.
extern "C" __global__ void dag_levels_block_pos32(const u32* __restrict__ order, const i64* __restrict__ off, i64 l0,
                                                  i64 l1, const i8* __restrict__ kind, const i8* __restrict__ Dn,
                                                  const u32* __restrict__ A, const u32* __restrict__ B,
                                                  const u32* __restrict__ SC, u32* __restrict__ val) {
  for (i64 l = l0; l < l1; l++) {
    const i64 lo = off[l], hi = off[l + 1];
    for (i64 t = lo + threadIdx.x; t < hi; t += blockDim.x) dag_node_pos32(t, order, kind, Dn, A, B, SC, val);
    __syncthreads();
  }
}
