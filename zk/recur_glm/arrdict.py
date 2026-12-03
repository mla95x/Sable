"""{(i, k): count} with i, k < 2^32 as two sorted arrays (packed keys i << 32 | k, counts): the algebra chip's
reads of message elements are ~10^8 entries at full GLM scale, gigabytes and many minutes to pickle as a
dict.  A read-only Mapping; get_many looks up arrays of keys at once."""
from collections.abc import Mapping
import numpy as np


class ArrDict(Mapping):
    def __init__(self, keys, counts):
        keys = np.asarray(keys, dtype=np.int64)
        counts = np.asarray(counts, dtype=np.int64)
        o = np.argsort(keys, kind="stable")
        self.karr, self.counts = keys[o], counts[o]

    @classmethod
    def of(cls, d):
        if isinstance(d, ArrDict):
            return d
        import itertools
        n = len(d)
        ik = np.fromiter(itertools.chain.from_iterable(d.keys()), dtype=np.int64, count=2 * n).reshape(-1, 2)
        return cls((ik[:, 0] << 32) | ik[:, 1], np.fromiter(d.values(), dtype=np.int64, count=n))

    def pairs(self):
        """The keys as an (n, 2) array of (i, k)."""
        return np.stack([self.karr >> 32, self.karr & 0xFFFFFFFF], axis=1)

    def get_many(self, i, k, default=0):
        q = (np.asarray(i, dtype=np.int64) << 32) | np.asarray(k, dtype=np.int64)
        if not len(self.karr):
            return np.full(q.shape, default, dtype=np.int64)
        j = np.minimum(np.searchsorted(self.karr, q), len(self.karr) - 1)
        return np.where(self.karr[j] == q, self.counts[j], default)

    def __getitem__(self, key):
        i, k = key
        q = (int(i) << 32) | int(k)
        j = int(np.searchsorted(self.karr, q))
        if j < len(self.karr) and self.karr[j] == q:
            return int(self.counts[j])
        raise KeyError(key)

    def __iter__(self):
        return iter(map(tuple, self.pairs().tolist()))

    def __len__(self):
        return len(self.karr)

    def values(self):
        return self.counts.tolist()
