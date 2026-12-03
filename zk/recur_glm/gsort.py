"""np.unique for the large int64 arrays of the plans (p2chip.Plan, algchip.APlan), on the GPU when one is
available (ZK_PLANS_GPU=0: numpy).  Same results as np.unique (sorted keys; first indices, inverse, counts);
rows (axis=0) are ranked column by column (lexicographic order, as numpy's)."""
import os
import numpy as np

MIN = 1 << 20          # smaller arrays: numpy


def _on(n):
    if n < MIN or os.environ.get("ZK_PLANS_GPU", "1") != "1":
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def unique(x, axis=None, return_index=False, return_inverse=False, return_counts=False):
    x = np.asarray(x)
    if not _on(len(x)) or x.dtype.kind not in "iu" or (x.ndim == 2 and axis != 0) or x.ndim > 2:
        return np.unique(x, axis=axis, return_index=return_index, return_inverse=return_inverse,
                         return_counts=return_counts)
    import torch
    dev = torch.device("cuda")
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64)).to(dev)
    if t.ndim == 1:
        keys, inv, cnt = torch.unique(t, sorted=True, return_inverse=True, return_counts=True)
    else:
        inv = None
        for j in range(t.shape[1]):                 # dense lexicographic rank of the rows' prefixes
            _, c = torch.unique(t[:, j], sorted=True, return_inverse=True)
            if inv is None:
                inv = c
            else:
                _, inv = torch.unique(inv * (int(c.max()) + 1) + c, sorted=True, return_inverse=True)
        cnt = torch.bincount(inv)
        keys = None
    n = len(cnt)
    first = None
    if return_index or keys is None:
        first = torch.full((n,), len(t), dtype=torch.int64, device=dev)
        first.scatter_reduce_(0, inv, torch.arange(len(t), device=dev), reduce="amin")
    if keys is None:
        keys = t[first]
    out = [keys.cpu().numpy()]
    if return_index:
        out.append(first.cpu().numpy())
    if return_inverse:
        out.append(inv.cpu().numpy())
    if return_counts:
        out.append(cnt.cpu().numpy())
    del t
    torch.cuda.empty_cache()
    return out[0] if len(out) == 1 else tuple(out)
