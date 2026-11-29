"""Poseidon2 over KoalaBear (p = 2^31 - 2^24 + 1), width 16: the permutation of Plonky3's
default_koalabear_poseidon2_16 (S-box x^3, 4 + 4 external rounds, 20 internal rounds, the round
constants Plonky3 generated with the Grain LFSR for these parameters).  Reference implementation,
vectorized over states with numpy; tests/test_poseidon2.py checks Plonky3's known answer."""
import numpy as np
from .field import P

WIDTH, HALF_FULL, PARTIAL = 16, 4, 20

RC16_EXT_INITIAL = np.array([
    0x7ee56a48, 0x11367045, 0x12e41941, 0x7ebbc12b, 0x1970b7d5, 0x662b60e8, 0x3e4990c6, 0x679f91f5,
    0x350813bb, 0x00874ad4, 0x28a0081a, 0x18fa5872, 0x5f25b071, 0x5e5d5998, 0x5e6fd3e7, 0x5b2e2660,
    0x6f1837bf, 0x3fe6182b, 0x1edd7ac5, 0x57470d00, 0x43d486d5, 0x1982c70f, 0x0ea53af9, 0x61d6165b,
    0x51639c00, 0x2dec352c, 0x2950e531, 0x2d2cb947, 0x08256cef, 0x1a0109f6, 0x1f51faf3, 0x5cef1c62,
    0x3d65e50e, 0x33d91626, 0x133d5a1e, 0x0ff49b0d, 0x38900cd1, 0x2c22cc3f, 0x28852bb2, 0x06c65a02,
    0x7b2cf7bc, 0x68016e1a, 0x15e16bc0, 0x5248149a, 0x6dd212a0, 0x18d6830a, 0x5001be82, 0x64dac34e,
    0x5902b287, 0x426583a0, 0x0c921632, 0x3fe028a5, 0x245f8e49, 0x43bb297e, 0x7873dbd9, 0x3cc987df,
    0x286bb4ce, 0x640a8dcd, 0x512a8e36, 0x03a4cf55, 0x481837a2, 0x03d6da84, 0x73726ac7, 0x760e7fdf,
], dtype=np.int64).reshape(4, 16)
RC16_EXT_FINAL = np.array([
    0x43e7dc24, 0x259a5d61, 0x27e85a3b, 0x1b9133fa, 0x343e5628, 0x485cd4c2, 0x16e269f5, 0x165b60c6,
    0x25f683d9, 0x124f81f9, 0x174331f9, 0x77344dc5, 0x5a821dba, 0x5fc4177f, 0x54153bf5, 0x5e3f1194,
    0x3bdbf191, 0x088c84a3, 0x68256c9b, 0x3c90bbc6, 0x6846166a, 0x03f4238d, 0x463335fb, 0x5e3d3551,
    0x6e59ae6f, 0x32d06cc0, 0x596293f3, 0x6c87edb2, 0x08fc60b5, 0x34bcca80, 0x24f007f3, 0x62731c6f,
    0x1e1db6c6, 0x0ca409bb, 0x585c1e78, 0x56e94edc, 0x16d22734, 0x18e11467, 0x7b2c3730, 0x770075e4,
    0x35d1b18c, 0x22be3db5, 0x4fb1fbb7, 0x477cb3ed, 0x7d5311c6, 0x5b62ae7d, 0x559c5fa8, 0x77f15048,
    0x3211570b, 0x490fef6a, 0x77ec311f, 0x2247171b, 0x4e0ac711, 0x2edf69c9, 0x3b5a8850, 0x65809421,
    0x5619b4aa, 0x362019a7, 0x6bf9d4ed, 0x5b413dff, 0x617e181e, 0x5e7ab57b, 0x33ad7833, 0x3466c7ca,
], dtype=np.int64).reshape(4, 16)
RC16_INTERNAL = np.array([
    0x54dfeb5d, 0x7d40afd6, 0x722cb316, 0x106a4573, 0x45a7ccdb, 0x44061375, 0x154077a5, 0x45744faa,
    0x4eb5e5ee, 0x3794e83f, 0x47c7093c, 0x5694903c, 0x69cb6299, 0x373df84c, 0x46a0df58, 0x46b8758a,
    0x3241ebcb, 0x0b09d233, 0x1af42357, 0x1e66cec2,
], dtype=np.int64)
# internal layer: s -> (J + diag(V)) s, with J the all-ones matrix
_INV2 = pow(2, P - 2, P)
_pw = lambda k: pow(_INV2, k, P)
V16 = np.array([P - 2, 1, 2, _INV2, 3, 4, P - _INV2, P - 3, P - 4, _pw(8), _pw(3), _pw(24),
                P - _pw(8), P - _pw(3), P - _pw(4), P - _pw(24)], dtype=np.int64)
M4 = np.array([[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]], dtype=np.int64)


def _mul(a, b):
    return (a * b) % P


def _sbox(x):
    return _mul(_mul(x, x), x)


def external_linear(s):
    """s (N, 16): each block of 4 times M4, then each entry plus the sum of its column over blocks."""
    b = s.reshape(-1, 4, 4)
    b = np.einsum("ij,nkj->nki", M4, b) % P
    return ((b + b.sum(axis=1, keepdims=True)) % P).reshape(-1, WIDTH)


def internal_linear(s):
    return (s.sum(axis=1, keepdims=True) + _mul(s, V16)) % P


def permute(state):
    """state (N, 16) or (16,) int values below p; returns the permuted states."""
    s = np.array(state, dtype=np.int64).reshape(-1, WIDTH) % P
    s = external_linear(s)
    for rc in RC16_EXT_INITIAL:
        s = external_linear(_sbox((s + rc) % P))
    for rc in RC16_INTERNAL:
        s[:, 0] = _sbox((s[:, 0] + rc) % P)
        s = internal_linear(s)
    for rc in RC16_EXT_FINAL:
        s = external_linear(_sbox((s + rc) % P))
    return s.reshape(np.shape(state))
