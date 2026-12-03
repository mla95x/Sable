// Dependency depths for the GPU layer-1 build (scripts/l1_depth.py, measurement only).
#include <stdint.h>
// level[i] for the op DAG (alg._dag_arrays): sources and constants (kinds < 2 or > 11) are level 0; an op
// reads a (unless spick or a < 0) and b (add, sub, mul, bmul, sacc, spick; b >= 0).  Operands precede
// their users (a[i], b[i] < i).  Returns the maximum level.
int64_t l1_dag_levels(int64_t n, const int8_t* kind, const int64_t* a, const int64_t* b, int32_t* level) {
  int64_t mx = 0;
  for (int64_t i = 0; i < n; i++) {
    int k = kind[i];
    int32_t l = 0;
    if (k >= 2 && k <= 11) {
      if (a[i] >= 0 && k != 11 && level[a[i]] + 1 > l) l = level[a[i]] + 1;
      if ((k == 3 || k == 4 || k == 7 || k == 9 || k == 10 || k == 11) && b[i] >= 0 && level[b[i]] + 1 > l) l = level[b[i]] + 1;
      if (l == 0) l = 1;
    }
    level[i] = l;
    if (l > mx) mx = l;
  }
  return mx;
}
// level[t] for the permutation list (p2chip.evaluate): input j of perm t reads out[r] (r >= 0, perm r / 16)
// through src or alt (either may be taken, so both count).  Returns the maximum level.
int64_t l1_perm_levels(int64_t N, const int64_t* src, const int64_t* alt, int32_t* level) {
  const int64_t NONE = INT64_MIN;
  int64_t mx = 0;
  for (int64_t t = 0; t < N; t++) {
    int32_t l = 1;
    for (int j = 0; j < 16; j++) {
      int64_t r = src[16 * t + j];
      if (r >= 0 && level[r / 16] + 1 > l) l = level[r / 16] + 1;
      r = alt[16 * t + j];
      if (r != NONE && r >= 0 && level[r / 16] + 1 > l) l = level[r / 16] + 1;
    }
    level[t] = l;
    if (l > mx) mx = l;
  }
  return mx;
}
// Counting sort of nodes by level: off[l] .. off[l + 1] are the nodes of level l in order (ascending ids);
// off has maxlevel + 2 entries.
void l1_level_order(int64_t n, const int32_t* level, int64_t maxlevel, int64_t* off, int32_t* order) {
  for (int64_t l = 0; l <= maxlevel + 1; l++) off[l] = 0;
  for (int64_t i = 0; i < n; i++) off[level[i] + 1]++;
  for (int64_t l = 0; l <= maxlevel; l++) off[l + 1] += off[l];
  for (int64_t i = 0, l; i < n; i++) { l = level[i]; order[off[l]++] = (int32_t)i; }
  for (int64_t l = maxlevel; l >= 0; l--) off[l + 1] = off[l];
  off[0] = 0;
}
