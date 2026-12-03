"""Column data generated on the GPU when the layer prover asks for it (ZK_L1GPU): a column of the layer-1
witness that is a gather from a device-resident array (the node values), never written to host memory
or the column store.  The layer prover reads every column several times (commit, domain proof, open, the
BaseFold passes); each read regenerates it, which costs less than streaming it from the host.

A LazyCol supports what big.split, layer._tensors / _stack / _gpu and domain proofs use: slicing a range
of rows, reshape(1, -1), numel(), is_cuda and cuda()."""
import cupy as cp
import torch


class LazyCol:
    """Rows [lo, hi) of: src[base[r] + off] for r < len(base), else 0 (int32 values below p)."""
    is_cuda = False
    dtype = torch.int32

    def __init__(self, src, base, off, size, lo=0, hi=None, two_d=False):
        self.src, self.base, self.off, self.size = src, base, off, size
        self.lo, self.hi = lo, size if hi is None else hi
        self.two_d = two_d

    def __len__(self):
        return self.hi - self.lo

    def numel(self):
        return self.hi - self.lo

    @property
    def shape(self):
        return (1, len(self)) if self.two_d else (len(self),)

    def __getitem__(self, s):
        assert isinstance(s, slice) and s.step in (None, 1) and not self.two_d
        lo, hi, _ = s.indices(len(self))
        return LazyCol(self.src, self.base, self.off, self.size, self.lo + lo, self.lo + hi)

    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        if tuple(shape) in ((1, -1), (1, len(self))):
            return LazyCol(self.src, self.base, self.off, self.size, self.lo, self.hi, two_d=True)
        assert tuple(shape) in ((-1,), (len(self),)), shape
        return LazyCol(self.src, self.base, self.off, self.size, self.lo, self.hi)

    def gen(self):
        out = cp.zeros(len(self), dtype=cp.int32)
        n = len(self.base)
        a, b = self.lo, min(self.hi, n)
        if b > a:
            out[:b - a] = self.src[self.base[a:b] + self.off]
        t = torch.from_dlpack(out)
        return t.reshape(1, -1) if self.two_d else t

    def cuda(self, non_blocking=False):
        return self.gen()

    def cpu(self):
        return self.gen().cpu()

    def __array__(self, dtype=None, copy=None):
        """A host copy (a consumer without a device path): costs a transfer, never a wrong value."""
        a = self.gen().cpu().numpy()
        return a if dtype is None else a.astype(dtype)


def is_lazy(x):
    return isinstance(x, LazyCol)
