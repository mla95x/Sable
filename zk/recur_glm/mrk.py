"""The main proof's Merkle checks as a hash DAG for the recursive verifier (layer 1).

During trx.record, hooks() replaces the query checks of the commitment (gpcs.leaf_digest_host,
gpcs._check_path, gpcs._check_mixed) with recording versions.  Every one-shot BLAKE3 hash they compute
(a leaf chunk of up to 64 columns, a chain or injection step, a path node; each input at most 1024
bytes, so one chunk) becomes an op whose 32-bit input words have origins:
  ("e", i, k)   element k of recorded field message i (its canonical 4 bytes)
  ("w", i, j)   word j of byte message i (path siblings)
  ("h", n, w)   output word w of op n
A path node hashes (current, sibling), swapped when bit b of query qi is set: swap = (qi, b).
A root check compares op n with entry q_qi >> shift of the cap sent as byte message i.
The ops and their origins depend only on the circuit; values come from the proof."""
import contextlib
import numpy as np
from ..field import P
from .b3ref import compress, IV

CHUNK_START, CHUNK_END, ROOT = 1, 2, 8


class Node(bytes):
    """A digest computed by an op: n its op index, qi the query it belongs to."""


class Log:
    def __init__(self, rt):
        self.rt = rt
        self.ops = []                  # (words, swap or None)
        self.roots = []                # (op, cap message, qi, shift)
        self.dig = []                  # op -> digest (bytes)

    # -------------------------------------------------------------- origins
    def _find(self, a):
        """(message index, message object) of a recorded message a is a view of."""
        o = a
        while o is not None:
            if id(o) in self.rt.recs:
                return self.rt.recs[id(o)]
            o = getattr(o, "base", None)
        chain, o = [], a
        while o is not None:
            chain.append((type(o).__name__, getattr(o, "dtype", None), getattr(o, "shape", None)))
            o = getattr(o, "base", None)
        raise KeyError(f"not a view of a recorded message: {chain}")

    def _elems(self, vals):
        i, arr = self._find(vals)
        assert arr.dtype == np.int64 and vals.flags.c_contiguous, (arr.dtype, vals.dtype, vals.shape, vals.strides)
        off = (vals.ctypes.data - arr.ctypes.data) // 8
        return i, off

    def _bytes_off(self, a):
        i, b = self._find(a)
        assert a.flags.c_contiguous
        return i, a.ctypes.data - np.frombuffer(b, dtype=np.uint8).ctypes.data

    def _value(self, src):
        if src[0] == "e":
            return int(self.rt.msgs[src[1]].reshape(-1)[src[2]]) % P
        if src[0] == "w":
            return int.from_bytes(self.rt.msgs[src[1]][4 * src[2]:4 * src[2] + 4], "little")
        return int.from_bytes(self.dig[src[1]][4 * src[2]:4 * src[2] + 4], "little")

    # -------------------------------------------------------------- ops
    def hash(self, words, qi, swap=None):
        import blake3
        vals = [self._value(w) for w in words]
        if swap is not None and (int(self.rt.bits[-1][3][swap[0]]) >> swap[1]) & 1:
            vals = vals[8:] + vals[:8]
        d = Node(blake3.blake3(np.array(vals, dtype="<u4").tobytes()).digest())
        d.n, d.qi = len(self.ops), qi
        self.ops.append((words, swap))
        self.dig.append(bytes(d))
        return d

    @staticmethod
    def _hw(h):
        return [("h", h.n, w) for w in range(8)]

    def leaf(self, vals, h=None):
        from ..gpcs import CHUNK
        i, off = self._elems(vals)
        ncols = vals.shape[0]
        qi = off // vals.size
        for c in range(0, ncols, CHUNK):
            n = min(CHUNK, ncols - c)
            d = self.hash([("e", i, off + 4 * c + k) for k in range(4 * n)], qi)
            h = d if h is None else self.hash(self._hw(h) + self._hw(d), qi)
        return h

    def _shift(self, cap, depth, i):
        nbits = self.rt.bits[-1][1]
        nl = (cap.shape[0] << depth).bit_length() - 1
        return nbits - nl

    def path(self, h, path, i, cap, mixed=None):
        """mixed: (dig, cm, classes) of a mixed-height tree."""
        depth = len(path)
        s = self._shift(cap, depth, i)
        qi = h.qi
        q = int(self.rt.bits[-1][3][qi])
        assert q >> s == i
        if depth:
            m, boff = self._bytes_off(path)
            assert boff % 4 == 0
        for L in range(depth):
            sib = [("w", m, boff // 4 + 8 * L + w) for w in range(8)]
            h = self.hash(self._hw(h) + sib, qi, swap=(qi, s + L))
            if mixed is not None:
                dig, cm, classes = mixed
                if cm - L - 1 in classes:
                    h = self.hash(self._hw(h) + self._hw(dig[cm - L - 1]), qi)
        cm_msg = self.rt.sent[cap.astype("<u4").tobytes()]
        self.roots.append((h.n, cm_msg, qi, s + depth))
        return bytes(h) == cap[i >> depth].astype("<u4").tobytes()


@contextlib.contextmanager
def hooks(seen):
    """Record the commitment's Merkle checks into seen[0].mlog (the RecTranscript)."""
    from .. import gpcs, mhash
    if mhash.poseidon():
        raise NotImplementedError("layer 1 records BLAKE3 Merkle trees only (ZK_HASH=blake3)")

    def log():
        rt = seen[0]
        if not hasattr(rt, "mlog"):
            rt.mlog = Log(rt)
        return rt.mlog

    def leaf_digest_host(vals, h=None):
        return log().leaf(vals, h)

    def check_path(h, path, i, cap):
        return log().path(h, path, i, cap)

    def check_mixed(dig, cm, mixed, path, i, cap):
        return log().path(dig[cm], path, i, cap, mixed=(dig, cm, mixed))
    saved = gpcs.leaf_digest_host, gpcs._check_path, gpcs._check_mixed
    gpcs.leaf_digest_host, gpcs._check_path, gpcs._check_mixed = leaf_digest_host, check_path, check_mixed
    try:
        yield
    finally:
        gpcs.leaf_digest_host, gpcs._check_path, gpcs._check_mixed = saved


# ------------------------------------------------------------------ reference
def chunk_blocks(nwords):
    """Compressions of a one-chunk hash of nwords words: [(word range, block length, flags)]."""
    nb = max(1, (4 * nwords + 63) // 64)
    out = []
    for t in range(nb):
        a, b = 16 * t, min(16 * t + 16, nwords)
        fl = (CHUNK_START if t == 0 else 0) | (CHUNK_END | ROOT if t == nb - 1 else 0)
        out.append(((a, b), 4 * (b - a), fl))
    return out


def replay(log, msgs, qs):
    """Recompute every op with the reference compression from the messages and query positions;
    returns (digests as (n, 8) words, root checks pass)."""
    dig = np.zeros((len(log.ops), 8), dtype=np.int64)

    def val(src):
        if src[0] == "e":
            return int(msgs[src[1]].reshape(-1)[src[2]]) % P
        if src[0] == "w":
            return int.from_bytes(msgs[src[1]][4 * src[2]:4 * src[2] + 4], "little")
        return int(dig[src[1], src[2]])
    for n, (words, swap) in enumerate(log.ops):
        v = [val(w) for w in words]
        if swap is not None and (int(qs[swap[0]]) >> swap[1]) & 1:
            v = v[8:] + v[:8]
        cv = IV.reshape(1, 8).copy()
        for (a, b), bl, fl in chunk_blocks(len(v)):
            blk = np.zeros((1, 16), dtype=np.int64)
            blk[0, :b - a] = v[a:b]
            cv = compress(cv, blk, 0, bl, fl)[:, :8]
        dig[n] = cv[0]
    ok = True
    for n, m, qi, sh in log.roots:
        e = int(qs[qi]) >> sh
        cap = np.frombuffer(msgs[m], dtype="<u4").reshape(-1, 8)
        ok &= bool(np.array_equal(dig[n], cap[e].astype(np.int64)))
    return dig, ok
