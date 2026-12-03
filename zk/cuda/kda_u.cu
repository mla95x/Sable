// KDA pseudo-values of one chunk (glm_model.kda_chunks): for t = 0 .. n-1, per head h and value channel j,
//   ink = sum_{s < t} A[t, h, s] U[s, h, j]
//   P   = gsr(SK[t, h, j], L2E - 7 - P_FRAC - f[h]) + gsr(ink, L2E - P_FRAC - ek[t, h])     (-P_B <= P < P_B: the proof's 20-bit range)
//   U[t, h, j] = clamp(gsr(b[t, h] ((v[t, h, j] << P_FRAC) - P), 8 + P_FRAC), -U_B, U_B)
// One block per head, one thread per j: thread j only reads its own column of U, so no barrier.
// Strides are in elements; INk and Pp (may be null) receive ink and P.

#define KDA_N 128

__device__ __forceinline__ long long gsr64(long long x, int k) {
    return k > 0 ? (x + (1LL << (k - 1))) >> k : x * (1LL << (-k));
}

extern "C" __global__ void kda_u(const long long* A, long long sAt, long long sAh, long long sAs,
                                 const long long* SK, const long long* v, long long sXt, long long sXh,
                                 const long long* b, long long sbt, long long sbh,
                                 const long long* ek, long long set_, long long seh,
                                 const long long* f,
                                 long long* U, long long* INk, long long* Pp,
                                 int n, int L2E, int P_FRAC, long long P_B, long long U_B, int* err) {
    const int h = blockIdx.x, j = threadIdx.x;
    long long u[KDA_N];
    const long long fh = f[h];
    for (int t = 0; t < n; t++) {
        long long ink = 0;
        const long long* Ar = A + t * sAt + h * sAh;
        for (int s = 0; s < t; s++)
            ink += Ar[s * sAs] * u[s];
        const long long o = t * sXt + h * sXh + j;
        const long long P = gsr64(SK[o], (int)(L2E - 7 - P_FRAC - fh)) +
                            gsr64(ink, (int)(L2E - P_FRAC - ek[t * set_ + h * seh]));
        if (P >= P_B || P < -P_B)
            atomicOr(err, 1);
        long long x = b[t * sbt + h * sbh] * ((v[o] << P_FRAC) - P);
        x = gsr64(x, 8 + P_FRAC);
        x = x > U_B ? U_B : (x < -U_B ? -U_B : x);
        u[t] = x;
        U[o] = x;
        if (INk) INk[o] = ink;
        if (Pp) Pp[o] = P;
    }
}
