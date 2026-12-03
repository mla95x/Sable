// MLA gathered latent (glm.MLA._gathered): out[d][t kvr + c] = sum_{a, u} coef[a][u][d] ch[min(4 sl[t][slot_a] + u, T - 1)][c]
// over the active slots a.  ch holds small integers (|ch| < 2^15, checked by the caller), so the sum of
// < 2^11 products with coefficients < 2^31 stays below 2^57 in int64 and is reduced once.
#include "field.cuh"

extern "C" __global__ void mla_gather(const long long* __restrict__ ch, const long long* __restrict__ sl,
                                      const int* __restrict__ slots, const int* __restrict__ coef,
                                      int nact, int T, int kvr, int Ks, int* __restrict__ out) {
    const long long n = (long long)T * kvr;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < n;
         idx += (long long)gridDim.x * blockDim.x) {
        const int t = (int)(idx / kvr), c = (int)(idx % kvr);
        long long acc[EXT_D];
#pragma unroll
        for (int d = 0; d < EXT_D; d++) acc[d] = 0;
        for (int a = 0; a < nact; a++) {
            const long long base = 4 * sl[(long long)t * Ks + slots[a]];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                long long p = base + u;
                p = p < T - 1 ? p : T - 1;
                const long long v = ch[p * kvr + c];
                const int* cf = coef + (a * 4 + u) * EXT_D;
#pragma unroll
                for (int d = 0; d < EXT_D; d++) acc[d] += (long long)cf[d] * v;
            }
        }
#pragma unroll
        for (int d = 0; d < EXT_D; d++) {
            long long r = acc[d] % (long long)MP;
            out[d * n + idx] = (int)(r < 0 ? r + (long long)MP : r);
        }
    }
}
