"""Device-to-host copies through a reused pinned staging buffer: a plain .cpu() goes through pageable memory
(1.2 GiB/s on the GLM VM), the staged copy ~19 GiB/s.  to_numpy(t) -> a host numpy array of t's dtype and
shape (contiguous copy)."""
import numpy as np
import torch

_PIECE = 1 << 28                                  # bytes per staged piece
_STAGE = {}                                       # per device: one staging buffer (one thread per card)
_NP = {torch.uint8: np.uint8, torch.int8: np.int8, torch.int16: np.int16, torch.int32: np.int32,
       torch.int64: np.int64, torch.float32: np.float32, torch.float64: np.float64, torch.bool: np.bool_}
for _t, _n in (("uint16", np.uint16), ("uint32", np.uint32), ("uint64", np.uint64)):
    if hasattr(torch, _t):
        _NP[getattr(torch, _t)] = _n


def _stage(dev):
    if dev not in _STAGE:
        _STAGE[dev] = torch.empty(_PIECE, dtype=torch.uint8, pin_memory=True)
    return _STAGE[dev]


_LOCK = {}                                        # per device: the staging buffer is shared by the threads using that card
import threading as _th
_LL = _th.Lock()


def _lock(dev):
    with _LL:
        return _LOCK.setdefault(dev, _th.Lock())


def to_numpy(t):
    if not t.is_cuda or t.numel() * t.element_size() < (1 << 24):
        return t.cpu().numpy()
    with _lock(t.device.index):
        return _to_numpy(t)


def _to_numpy(t):
    t = t.contiguous()
    out = np.empty(tuple(t.shape), dtype=_NP[t.dtype])
    src = t.reshape(-1).view(torch.uint8)
    dst = torch.from_numpy(out.reshape(-1).view(np.uint8))
    st = _stage(t.device.index)
    for i in range(0, src.numel(), _PIECE):
        n = min(_PIECE, src.numel() - i)
        st[:n].copy_(src[i:i + n])
        dst[i:i + n].copy_(st[:n])
    return out
