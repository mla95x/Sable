"""Streaming BLAKE3 with an exportable flat state (zk/cuda/b3s.h), so the transcript
can move between the host and the GPU; with ZK_HASH=poseidon2 (zk/mhash.py) the library is the
Poseidon2 duplex sponge of zk/cuda/p2s.cuh instead (P2Sponge)."""
import ctypes
import hashlib
import os
import subprocess

import numpy as np

_DIR = os.path.join(os.path.dirname(__file__), "cuda")
_LIBS = {}


def _lib(p2=None):
    """The host library of one transcript hash (p2: Poseidon2; None: the process's, zk/mhash.py TR_P2).  A
    process can hold both: the zero-knowledge final layer's transcript is BLAKE3 (zk/recur/zkl.py) next to
    the Poseidon2 transcripts of the layers it follows."""
    if p2 is None:
        from .mhash import TR_P2
        p2 = TR_P2
    p2 = bool(p2)
    if p2 not in _LIBS:
        srcs = [os.path.join(_DIR, f) for f in ("b3s.h", "p2s.cuh", "p2c.cuh", "b3s_host.cpp")]
        dig = hashlib.sha1(b"".join(open(f, "rb").read() for f in srcs) + (b"P2" if p2 else b"")).hexdigest()[:16]
        cache = os.path.join(os.path.expanduser("~"), ".cache", "zk_b3s")
        os.makedirs(cache, exist_ok=True)
        so = os.path.join(cache, f"b3s_{dig}.so")
        if not os.path.exists(so):
            tmp = so + f".{os.getpid()}.tmp"
            subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-I", _DIR,
                                   srcs[-1], "-o", tmp] + (["-DTR_P2"] if p2 else []))
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        lib.b3s_size.restype = ctypes.c_uint64
        lib.b3s_init_c.argtypes = [ctypes.c_void_p]
        lib.p2w_seg_c.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3 + \
            [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        if p2:
            lib.p2s_absorb_c.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
            lib.p2s_challenge_c.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            lib.p2s_bits_c.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.p2s_grind_ok_c.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
            lib.p2s_perm_c.argtypes = [ctypes.c_void_p, ctypes.c_int64]
            lib.p2s_eval_c.argtypes = [ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p] * 6
            lib.p2s_eval_par_c.argtypes = [ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p] * 6 + \
                [ctypes.c_int, ctypes.c_int64, ctypes.c_void_p]
        else:
            lib.b3s_update_c.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
            lib.b3s_digest_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        _LIBS[p2] = lib
    return _LIBS[p2]


def state_size(p2=None):
    return int(_lib(p2).b3s_size())


class Hasher:
    """blake3.blake3-compatible subset: update, copy, digest(length)."""

    def __init__(self, data=b"", state=None):
        lib = self.lib = _lib(False)
        if state is None:
            self.st = np.zeros(state_size(False), dtype=np.uint8)
            lib.b3s_init_c(self.st.ctypes.data)
        else:
            self.st = state
        if data:
            self.update(data)

    def update(self, data):
        data = bytes(data)
        self.lib.b3s_update_c(self.st.ctypes.data, data, len(data))
        return self

    def copy(self):
        return Hasher(state=self.st.copy())

    def digest(self, length=32):
        out = np.empty(length, dtype=np.uint8)
        self.lib.b3s_digest_c(self.st.ctypes.data, out.ctypes.data, length)
        return out.tobytes()


class P2Sponge:
    """The Poseidon2 transcript state (zk/cuda/p2s.cuh): absorb(message bytes), challenge(k) base
    elements, bits(nbits, k) query positions, grind_ok(nonce, bits); st is the flat state, as Hasher's."""

    def __init__(self, data=None, state=None):
        lib = self.lib = _lib(True)
        if state is None:
            self.st = np.zeros(state_size(True), dtype=np.uint8)
            lib.b3s_init_c(self.st.ctypes.data)
        else:
            self.st = state
        if data is not None:
            self.absorb(data)

    def absorb(self, data):
        data = bytes(data)
        self.lib.p2s_absorb_c(self.st.ctypes.data, data, len(data))
        return self

    def copy(self):
        return P2Sponge(state=self.st.copy())

    def challenge(self, k):
        out = np.empty(k, dtype=np.uint32)
        self.lib.p2s_challenge_c(self.st.ctypes.data, k, out.ctypes.data)
        return out.astype(np.int64)

    def bits(self, nbits, k):
        out = np.empty(k, dtype=np.uint64)
        self.lib.p2s_bits_c(self.st.ctypes.data, nbits, k, out.ctypes.data)
        return out.astype(np.int64)

    def digest(self, length=None):
        """The flat state's bytes (state comparisons)."""
        return self.st.tobytes()

    def grind_ok(self, nonce, bits):
        return bool(self.lib.p2s_grind_ok_c(self.st.ctypes.data, int(nonce), int(bits)))


def p2_permute(x):
    """(N, 16) canonical states -> their Poseidon2 permutations, with the transcript library."""
    a = np.ascontiguousarray(np.asarray(x) % (2**31 - 2**24 + 1), dtype=np.uint32)
    _lib().p2s_perm_c(a.ctypes.data, a.shape[0])
    return a.astype(np.int64)


def p2_eval(t0, t1, src, alt, bit, ov, out, xin):
    """Permutations [t0, t1) of a list in order (p2s_eval_c): src, alt (N, 16) int64 references,
    bit (N,) uint8, ov uint32 values; out, xin (N, 16) uint32, filled in place."""
    for a, dt in ((src, np.int64), (alt, np.int64), (bit, np.uint8), (ov, np.uint32), (out, np.uint32),
                  (xin, np.uint32)):
        assert a.dtype == dt and a.flags.c_contiguous
    _lib().p2s_eval_c(t0, t1, src.ctypes.data, alt.ctypes.data, bit.ctypes.data, ov.ctypes.data,
                      out.ctypes.data, xin.ctypes.data)


def p2_eval_par(t0, t1, src, alt, bit, ov, out, xin, nth=None, blk=16):
    """p2_eval on nth threads (p2s_eval_par_c; bit-identical): permutations wait only for the outputs they read."""
    for a, dt in ((src, np.int64), (alt, np.int64), (bit, np.uint8), (ov, np.uint32), (out, np.uint32),
                  (xin, np.uint32)):
        assert a.dtype == dt and a.flags.c_contiguous
    nth = nth or int(os.environ.get("ZK_P2THREADS", min(48, os.cpu_count() or 1)))   # 45L GLM: 12 -> 46 s, 24+ ~35 s
    done = np.zeros(len(bit), dtype=np.uint8)
    _lib().p2s_eval_par_c(t0, t1, src.ctypes.data, alt.ctypes.data, bit.ctypes.data, ov.ctypes.data,
                          out.ctypes.data, xin.ctypes.data, nth, blk, done.ctypes.data)


def p2_levels(src, alt):
    """Dependency levels (N,) int32 of the permutation list (p2s_levels_c): 1 + the largest level read."""
    import ctypes
    assert src.dtype == np.int64 and alt.dtype == np.int64 and src.flags.c_contiguous and alt.flags.c_contiguous
    N = src.shape[0]
    lev = np.zeros(N, dtype=np.int32)
    f = _lib().p2s_levels_c
    f.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    f(0, N, src.ctypes.data, alt.ctypes.data, lev.ctypes.data)
    return lev


def p2_eval_ord(t0, ord_, src, alt, bit, ov, out, xin, nth=None, blk=4):
    """p2_eval_par over the permutations ord_ (a topological order of [t0, t1), e.g. by level: p2s_eval_ord_c;
    bit-identical)."""
    import ctypes
    for a, dt in ((ord_, np.int64), (src, np.int64), (alt, np.int64), (bit, np.uint8), (ov, np.uint32),
                  (out, np.uint32), (xin, np.uint32)):
        assert a.dtype == dt and a.flags.c_contiguous
    nth = nth or int(os.environ.get("ZK_P2THREADS", min(48, os.cpu_count() or 1)))
    done = np.zeros(len(bit), dtype=np.uint8)
    f = _lib().p2s_eval_ord_c
    f.argtypes = [ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_int64,
                                                                             ctypes.c_void_p]
    f(t0, len(ord_), ord_.ctypes.data, src.ctypes.data, alt.ctypes.data, bit.ctypes.data, ov.ctypes.data,
      out.ctypes.data, xin.ctypes.data, nth, blk, done.ctypes.data)


def p2w_seg(sin, st, tc, of, ncols):
    """One segment of zk/recur/p2dom.py's rows (p2w_seg_c): sin (n, 16) uint32 -> (cols (ncols, n) int32,
    sout (n, 16) uint32)."""
    n = sin.shape[0]
    assert sin.dtype == np.uint32 and sin.flags.c_contiguous and ncols <= 256
    cols = np.empty((ncols, n), dtype=np.int32)
    sout = np.empty((n, 16), dtype=np.uint32)
    _lib().p2w_seg_c(n, sin.ctypes.data, len(st), st.ctypes.data, tc.ctypes.data, of.ctypes.data, ncols,
                     cols.ctypes.data, sout.ctypes.data)
    return cols, sout
