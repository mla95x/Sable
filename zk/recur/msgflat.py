"""All of a proof's transcript messages as one flat word array, for vectorized gathers (layer-1 build).

words(msgs) -> (W int64, off int64 (len(msgs) + 1,)): message i's words are W[off[i]:off[i + 1]]: a byte
message as its little-endian 32-bit words (zero-padded), any other message as its field elements reduced mod p
(p2chip.other_values and dagdev._source_values read messages this way).  The last result is kept, keyed by
the identity and length of msgs, since both chips gather from the same messages."""
import numpy as np
from ..field import P

_LAST = [None]


def words(msgs):
    key = (id(msgs), len(msgs))
    if _LAST[0] is not None and _LAST[0][0] == key:
        return _LAST[0][1]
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
