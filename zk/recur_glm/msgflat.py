"""All of a proof's transcript messages as one flat word array, for vectorized gathers (layer-1 build).

words(msgs) -> (W int64, off int64 (len(msgs) + 1,)): message i's words are W[off[i]:off[i + 1]]: a byte
message as its little-endian 32-bit words (zero-padded), any other message as its field elements reduced mod p
(p2chip.other_values and dagdev._source_values read messages this way).  The last result is kept, keyed by
the identity and length of msgs, since both chips gather from the same messages."""
import os
import numpy as np
from ..field import P

_LAST = [None]


def _words_runs(runs):
    """words() of a p2rec.flatten list whose runs come from proofio's lists (their array values contiguous in one
    buffer, in message order): slice copies between the byte messages, no per-message loop.  None if a run's list
    has no such layout."""
    if not runs or any(getattr(m, "_flat", None) is None for m, _, _ in runs):
        return None
    lens_all, parts = [], []
    for m, i0, n in runs:
        big, aidx, aoff, alen = m._flat
        ln = getattr(m, "_lens", None)
        if ln is None:                                   # per list: each message's word count (bytes: padded)
            ln = np.zeros(len(m), dtype=np.int64)
            ln[aidx] = alen
            isb = np.ones(len(m), dtype=bool)
            isb[aidx] = False
            for j in np.flatnonzero(isb).tolist():
                ln[j] = (len(m[j]) + 3) // 4
            astart = np.zeros(len(m), dtype=np.int64)    # buffer offset of each array message
            astart[aidx] = aoff
            m._lens, m._isb, m._astart = ln, isb, astart
            ln = m._lens
        lens_all.append(ln[i0:i0 + n])
        parts.append((m, i0, n))
    lens = np.concatenate(lens_all)
    off = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    W = np.empty(int(off[-1]), dtype=np.int64)
    pos = 0                                              # message position in the flat list
    for m, i0, n in parts:
        isb = m._isb[i0:i0 + n]
        cut = np.flatnonzero(isb).tolist()               # byte messages split the run into array pieces
        a = 0
        for c in cut + [n]:
            if c > a:                                    # array messages a .. c - 1: one buffer slice
                s0 = int(m._astart[i0 + a])
                L = int(off[pos + c] - off[pos + a])
                W[off[pos + a]:off[pos + a] + L] = m._flat[0][s0:s0 + L]
            if c < n:
                b = m[i0 + c]
                W[off[pos + c]:off[pos + c + 1]] = np.frombuffer(bytes(b) + bytes(-len(b) % 4), dtype="<u4")
            a = c + 1
        pos += n
    return W, off


def words(msgs):
    key = (id(msgs), len(msgs))
    if _LAST[0] is not None and _LAST[0][0] == key:
        return _LAST[0][1]
    fast = _words_runs(getattr(msgs, "_runs", None)) if os.environ.get("ZK_WORDS_FAST", "1") != "0" else None
    if fast is not None:
        _LAST[0] = (key, fast)
        return fast
    n = len(msgs)
    isb = np.zeros(n, dtype=bool)
    ws = []
    for i, m in enumerate(msgs):
        if isinstance(m, (bytes, bytearray)):
            ws.append(np.frombuffer(bytes(m) + bytes(-len(m) % 4), dtype="<u4"))
            isb[i] = True
        else:
            ws.append(np.asarray(m).reshape(-1))
    lens = np.fromiter((w.size for w in ws), dtype=np.int64, count=n)
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    W = np.concatenate(ws, dtype=np.int64, casting="unsafe") if n else np.zeros(0, np.int64)
    if (~isb).any():
        f = np.repeat(~isb, lens)
        W[f] %= P
    _LAST[0] = (key, (W, off))
    return W, off
