"""A read-only map {(a, b): count} over non-negative int pairs (a < 2^31, b < 2^32), kept as two int64 arrays: the
sorted packed keys a << 32 | b and the counts.

It replaces the dicts of the algebra chip's reads (algchip.APlan: mval, chalv, qbit), which held one tuple, two ints
and a dict entry per key: ~17 GiB of Python objects for Qwen3-32B at 4x4K, built through a list of lists of the same
size, and unpickled again by every build that loads the layer-1 record.  As arrays they are 16 bytes per key and
memory-mapped from the record (cachefile).  Iteration, items(), values() and get() give the same keys, counts and
order as the dict np.unique built (ascending (a, b)), so every consumer computes the same columns."""
import numpy as np

_SH = 32
_LO = (1 << _SH) - 1


def pack(a, b):
    """Packed keys a << 32 | b of int arrays (checked: 0 <= a < 2^31, 0 <= b < 2^32)."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    if a.size:
        assert int(a.min()) >= 0 and int(a.max()) < 1 << 31 and int(b.min()) >= 0 and int(b.max()) <= _LO, \
            "count map keys out of range"
    return (a << _SH) | b


class CountMap:
    def __init__(self, packed=None, cnt=None):
        """packed: sorted unique packed keys (int64), cnt: their counts."""
        self.packed = np.zeros(0, np.int64) if packed is None else np.ascontiguousarray(packed, dtype=np.int64)
        self.cnt = np.zeros(0, np.int64) if cnt is None else np.ascontiguousarray(cnt, dtype=np.int64)
        assert self.packed.shape == self.cnt.shape

    @classmethod
    def count(cls, packed):
        """The map of the multiset of packed keys (an int64 array): each distinct key with its multiplicity."""
        if len(packed) == 0:
            return cls()
        k, c = np.unique(packed, return_counts=True)
        return cls(k, c.astype(np.int64))

    def __len__(self):
        return len(self.packed)

    def __bool__(self):
        return len(self.packed) > 0

    def _pairs(self, lo, hi):
        p = self.packed[lo:hi]
        return zip((p >> _SH).tolist(), (p & _LO).tolist())

    def __iter__(self):
        for lo in range(0, len(self), 1 << 20):
            yield from self._pairs(lo, lo + (1 << 20))

    keys = __iter__

    def values(self):
        for lo in range(0, len(self), 1 << 20):
            yield from self.cnt[lo:lo + (1 << 20)].tolist()

    def items(self):
        for lo in range(0, len(self), 1 << 20):
            yield from zip(self._pairs(lo, lo + (1 << 20)), self.cnt[lo:lo + (1 << 20)].tolist())

    def _find(self, key):
        a, b = key
        if not (0 <= a < 1 << 31 and 0 <= b <= _LO):
            return -1
        p = (int(a) << _SH) | int(b)
        j = int(np.searchsorted(self.packed, p))
        return j if j < len(self.packed) and int(self.packed[j]) == p else -1

    def get(self, key, default=None):
        j = self._find(key)
        return int(self.cnt[j]) if j >= 0 else default

    def __getitem__(self, key):
        j = self._find(key)
        if j < 0:
            raise KeyError(key)
        return int(self.cnt[j])

    def __contains__(self, key):
        return self._find(key) >= 0

    def get_many(self, a, b):
        """Counts of the keys (a[i], b[i]) (0 where absent), as an int64 array."""
        p = pack(a, b)
        if not len(self.packed) or not p.size:
            return np.zeros(p.shape, np.int64)
        j = np.minimum(np.searchsorted(self.packed, p), len(self.packed) - 1)
        return np.where(self.packed[j] == p, self.cnt[j], 0)

    def __eq__(self, other):
        if isinstance(other, CountMap):
            return np.array_equal(self.packed, other.packed) and np.array_equal(self.cnt, other.cnt)
        if isinstance(other, dict):
            return len(other) == len(self) and list(other.items()) == list(self.items())
        return NotImplemented

    __hash__ = None
