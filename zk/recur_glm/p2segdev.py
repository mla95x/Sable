"""The Poseidon2 permutation-row columns of layer 1 generated on the GPU (ZK_L1GPU): p2dom.witness's segment
columns as lazy columns over the device permutation inputs.  A request for a column of segment k over rows
[lo, hi) generates every column of segment k for those rows at once (zk/cuda/p2segdev.cu, chaining through
segments 0..k-1 per row) and keeps that block; the layer prover reads a unit's columns together, so each
block is generated once per pass.  Bit-identical to p2w_seg_c."""
import numpy as np
import cupy as cp
import torch
from .. import kern
from . import p2dom as PD
from .lazycol import LazyCol

_FN = []
BLOCK = 128


def _fn():
    if not _FN:
        _FN.append(kern.file_module("p2segdev.cu", 8).get_function("p2seg"))
    return _FN[0]


class SegGen:
    """Segment blocks of the permutation rows; xin (size, 16) uint32 on the device (padding rows are zero
    states, as perm_witness)."""

    def __init__(self, xin):
        self.xin = xin
        self.size = xin.shape[0]
        sts, tcs, ofs, sst, nst = [], [], [], [], []
        t_base, s_base = 0, 0
        for st, tc, of in PD.PROGS:
            st = st.copy()
            of = of.copy()
            st[:, 2] += t_base
            of[:, 0] += t_base
            sts.append(st)
            tcs.append(tc)
            ofs.append(of)
            sst.append(s_base)
            nst.append(len(st))
            t_base += len(tc)
            s_base += len(st)
        self.st = cp.asarray(np.concatenate(sts))
        self.tc = cp.asarray(np.concatenate(tcs))
        self.of = cp.asarray(np.concatenate(ofs))
        self.sst = cp.asarray(np.array(sst, dtype=np.int32))
        self.nst = cp.asarray(np.array(nst, dtype=np.int32))
        self.ncols = [len(PD.cols(k)) for k in range(len(PD.SEGS))]
        self.key, self.blk = None, None

    def block(self, k, lo, hi):
        """(ncols_k, hi - lo) int32 cupy array of segment k's columns for rows [lo, hi)."""
        if self.key != (k, lo, hi):
            self.blk = None
            n = hi - lo
            out = cp.empty((self.ncols[k], n), dtype=cp.int32)
            _fn()(((n + BLOCK - 1) // BLOCK,), (BLOCK,),
                  (self.xin, np.int64(lo), np.int64(hi), np.int32(k), self.st, self.sst, self.nst, self.tc,
                   self.of, np.int32(self.ncols[k]), out))
            self.key, self.blk = (k, lo, hi), out
        return self.blk


class SegCol(LazyCol):
    """Column j of segment k, rows [lo, hi)."""

    def __init__(self, gen, k, j, lo=0, hi=None, two_d=False):
        self.gen_, self.k, self.j = gen, k, j
        self.size = gen.size
        self.lo, self.hi = lo, gen.size if hi is None else hi
        self.two_d = two_d

    def _new(self, lo, hi, two_d):
        return SegCol(self.gen_, self.k, self.j, lo, hi, two_d)

    def __getitem__(self, s):
        assert isinstance(s, slice) and s.step in (None, 1) and not self.two_d
        lo, hi, _ = s.indices(len(self))
        return self._new(self.lo + lo, self.lo + hi, False)

    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        if tuple(shape) in ((1, -1), (1, len(self))):
            return self._new(self.lo, self.hi, True)
        assert tuple(shape) in ((-1,), (len(self),)), shape
        return self._new(self.lo, self.hi, False)

    def gen(self):
        t = torch.from_dlpack(self.gen_.block(self.k, self.lo, self.hi)[self.j])
        return t.reshape(1, -1) if self.two_d else t


def perm_witness_gpu(plan, xin, bit):
    """p2chip.perm_witness with the segment columns as SegCols (bit stays a host array)."""
    from .p2chip import _perm_n
    size = 1 << _perm_n(plan)
    x = cp.zeros((size, 16), dtype=cp.uint32)
    xin = np.asarray(xin)
    if xin.dtype == np.uint32:                  # p2chip.evaluate's canonical values: uploaded as they are
        dx = cp.asarray(np.ascontiguousarray(xin))
        assert xin.size == 0 or int(dx.max()) < 2130706433, "non-canonical permutation input"
        x[:plan.N] = dx
        del dx
    else:
        x[:plan.N] = cp.asarray(np.ascontiguousarray(xin % 2130706433, dtype=np.uint32))
    g = SegGen(x)
    Ws = [{c: SegCol(g, k, j) for j, c in enumerate(PD.cols(k))} for k in range(len(PD.SEGS))]
    b = np.zeros(size, dtype=np.int64)
    b[:plan.N] = bit
    Ws[0]["bit"] = b
    return Ws
