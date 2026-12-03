"""Every Poseidon2 implementation in the tree is the full-round permutation of Plonky3's
default_koalabear_poseidon2_16 (S-box x^3, width 16, 4 + 4 external and 20 internal rounds): the numpy reference,
the compiled host permutation (transcript, sponge chain), the GPU kernel (leaves, trees) and the recursive
circuit's chip all equal a permutation written from the specification with explicit round counts, which gives
Plonky3's known answer and differs from it with any round removed.  Run with ZK_HASH=poseidon2."""
import numpy as np, cupy as cp
from zk.field import P
from zk import poseidon2 as P2, p2gpu, p2hash as H
from zk.b3s import p2_permute
from zk.recur_glm import p2dom as PD
import tests.test_poseidon2 as T

# 1. an independent permutation written from the specification, with explicit round counts
ME = np.kron(np.array([[2,1,1,1],[1,2,1,1],[1,1,2,1],[1,1,1,2]]), P2.M4).astype(object)
MI = np.ones((16,16), dtype=object) + np.diag([int(v) for v in P2.V16])
def spec(x, rf=8, rp=20):
    s = [int(v) for v in x]; mv = lambda M, s: [int(sum(int(M[i][j])*s[j] for j in range(16)) % P) for i in range(16)]
    ext = list(P2.RC16_EXT_INITIAL) + list(P2.RC16_EXT_FINAL)
    s = mv(ME, s)
    for r in range(rf // 2):
        s = mv(ME, [pow((s[j] + int(ext[r][j])) % P, 3, P) for j in range(16)])
    for r in range(rp):
        s[0] = pow((s[0] + int(P2.RC16_INTERNAL[r])) % P, 3, P); s = mv(MI, s)
    for r in range(rf // 2):
        s = mv(ME, [pow((s[j] + int(ext[4 + r][j])) % P, 3, P) for j in range(16)])
    return s
assert P2.RC16_EXT_INITIAL.shape == (4,16) and P2.RC16_EXT_FINAL.shape == (4,16) and P2.RC16_INTERNAL.shape == (20,)
assert spec(T.IN) == T.OUT, "spec != Plonky3 known answer"
for rf, rp in ((8,19),(6,20),(8,0),(4,20)):          # any reduced variant gives a different permutation
    assert spec(T.IN, rf, rp) != T.OUT
rng = np.random.default_rng(7)
x = rng.integers(0, P, (20000, 16)); x[0] = T.IN; x[1] = 0; x[2] = P - 1
ref = P2.permute(x)
assert all(spec(x[i]) == ref[i].tolist() for i in range(40)), "numpy reference != spec"
# 2. the compiled host permutation (transcript, sponge chain of the builds) and the GPU kernel (leaves, trees)
assert np.array_equal(p2_permute(x), ref), "host p2s_perm"
assert np.array_equal(cp.asnumpy(p2gpu.permute(cp.asarray(x.astype(np.uint32)))).astype(np.int64), ref), "GPU perm_m"
# 3. the recursive circuit's chip: its witness program and its constraint forms
Ws, out = PD.witness(x[:4096])
assert np.array_equal(out, ref[:4096]), "chip witness outputs"
kinds = {}
for k in range(len(PD.SEGS)):
    for c in PD.cols(k):
        t = c.split("_")[0].rstrip("0123456789"); kinds[t] = kinds.get(t, 0) + 1
assert kinds["f"] == 8 * 16 and kinds["p"] == 20 and kinds["sg"] == 20, kinds
assert sum(1 for o in PD.OPS if o[0] == "f") == 8 and sum(1 for o in PD.OPS if o[0] == "p") == 20 and [o for s in PD.SEGS for o in s] == PD.OPS
st = x[:64].copy()                                  # the constraint forms chain to the permutation
for k in range(len(PD.SEGS)):
    V = {c: np.asarray(v, dtype=np.int64) for c, v in Ws[k].items()}
    st = np.stack([np.asarray(o)[:64] % P for o in PD.outputs(V, k)], 1)
assert np.array_equal(st, ref[:64]), "chip output forms"
# 4. sponge and compression are the full permutation
l, r = x[:100, :8], x[:100, 8:]
assert np.array_equal(H.compress(l, r), ref[:100, :8])
print("poseidon2: reference, host, GPU and circuit chip all equal the 8 full + 20 partial round permutation (Plonky3 known answer)")
