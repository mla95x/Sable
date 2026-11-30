"""A plain byte format for proofs (the transcript's message list), so that a verifier never unpickles
data from a prover.

  proof   = MAGIC | u32 count | message*
  message = u8 0 | u64 length | bytes                                  (a byte message)
          | u8 1 | u8 ndim | u64 dim * ndim | u32 value * prod(dims)  (a field array, values < p)

All integers little-endian.  loads() checks every length against the remaining input and every value
against p, and raises ValueError on any malformed proof.

A proof with transcript forks (Transcript.proof(): {"msgs": [...], "forks": {label: proof}}, as the GLM
proofs) uses dump_proof / load_proof:

  proof = MAGIC2 | tree
  tree  = u32 count | message* | u32 nforks | (u32 label length | label | tree)*

with fork labels distinct and at most MAX_DEPTH levels of forks."""
import struct
import numpy as np
from .field import P

MAGIC = b"SABLEPF1"
MAGIC2 = b"SABLEPF2"
MAX_NDIM = 8
MAX_DEPTH = 4


def dumps(msgs):
    return b"".join([MAGIC] + _dump_msgs(msgs))


def _dump_msgs(msgs):
    out = [struct.pack("<I", len(msgs))]
    for m in msgs:
        if isinstance(m, (bytes, bytearray)):
            out += [b"\x00", struct.pack("<Q", len(m)), bytes(m)]
        else:
            a = np.asarray(m)
            if a.ndim > MAX_NDIM:
                raise ValueError("proof: array rank")
            a = (a.astype(np.int64) % P).astype("<u4")
            out += [b"\x01", struct.pack("<B", a.ndim), struct.pack(f"<{a.ndim}Q", *a.shape), a.tobytes()]
    return out


def dump_proof(proof):
    """A proof with forks ({"msgs", "forks"}) as bytes (MAGIC2)."""
    def tree(pf, out):
        out += _dump_msgs(pf["msgs"])
        out.append(struct.pack("<I", len(pf["forks"])))
        for lb, sub in pf["forks"].items():
            out += [struct.pack("<I", len(lb)), bytes(lb)]
            tree(sub, out)
    out = [MAGIC2]
    tree(proof, out)
    return b"".join(out)


class _Reader:
    def __init__(self, b):
        self.b, self.pos = memoryview(bytes(b)), 0

    def take(self, n):
        if n < 0 or self.pos + n > len(self.b):
            raise ValueError("proof: truncated")
        v = self.b[self.pos:self.pos + n]
        self.pos += n
        return v

    def done(self):
        if self.pos != len(self.b):
            raise ValueError("proof: trailing bytes")


def loads(b):
    r = _Reader(b)
    if bytes(r.take(len(MAGIC))) != MAGIC:
        raise ValueError("proof: not a Sable proof")
    msgs = _load_msgs(r)
    r.done()
    return msgs


def load_proof(b):
    """dump_proof's inverse: {"msgs": [...], "forks": {label: ...}}; ValueError on any malformed input."""
    r = _Reader(b)
    if bytes(r.take(len(MAGIC2))) != MAGIC2:
        raise ValueError("proof: not a Sable proof with forks")

    def tree(depth):
        msgs = _load_msgs(r)
        (nf,) = struct.unpack("<I", r.take(4))
        if nf and depth >= MAX_DEPTH:
            raise ValueError("proof: forks nested too deep")
        forks = {}
        for _ in range(nf):
            (n,) = struct.unpack("<I", r.take(4))
            lb = bytes(r.take(n))
            if lb in forks:
                raise ValueError("proof: repeated fork label")
            forks[lb] = tree(depth + 1)
        return {"msgs": msgs, "forks": forks}
    out = tree(0)
    r.done()
    return out


_SHAPE_FMT = {d: f"<{d}Q" for d in range(64)}


class Msgs(list):
    """_load_msgs' message list (a plain list to every reader) with the layout of its array messages kept for
    vectorized readers (zk/recur/msgflat.py words): _flat = (buffer of all array values in message order (int64,
    each below p), indices of the array messages, their offsets in the buffer, their sizes)."""
    _flat = None


def _load_msgs(r):
    """The message list at r: one scan of the headers (struct.unpack_from on offsets), then every array's
    values gathered into one int64 buffer with one range check, each array message a view of it (a GLM proof
    has ~9 million small arrays: per-message numpy calls took 90 s, this ~15 s).  Same checks as
    _load_msgs_ref, which it replaces."""
    raw = r.b.obj if isinstance(r.b.obj, bytes) else bytes(r.b)
    L, pos = len(raw), r.pos
    unpack = struct.unpack_from

    def short():
        raise ValueError("proof: truncated")
    if pos + 4 > L:
        short()
    (count,) = unpack("<I", raw, pos)
    pos += 4
    out = [None] * count
    starts, ns, shapes, idx = [], [], [], []
    for i in range(count):
        if pos >= L:
            short()
        tag = raw[pos]
        pos += 1
        if tag == 0:
            if pos + 8 > L:
                short()
            (n,) = unpack("<Q", raw, pos)
            pos += 8
            if pos + n > L:
                short()
            out[i] = raw[pos:pos + n]
            pos += n
        elif tag == 1:
            if pos >= L:
                short()
            ndim = raw[pos]
            pos += 1
            if ndim > MAX_NDIM:
                raise ValueError("proof: array rank")
            if pos + 8 * ndim > L:
                short()
            shape = unpack(_SHAPE_FMT[ndim], raw, pos)
            pos += 8 * ndim
            n = 1
            for s in shape:
                n *= s
            if n > (L - pos) // 4:
                short()
            starts.append(pos)
            ns.append(n)
            shapes.append(shape)
            idx.append(i)
            pos += 4 * n
        else:
            raise ValueError("proof: unknown message type")
    r.pos = pos
    out = Msgs(out)
    out._flat = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                 np.zeros(0, dtype=np.int64))
    if idx:
        st, nn = np.asarray(starts, dtype=np.int64), np.asarray(ns, dtype=np.int64)
        off = np.zeros(len(nn) + 1, dtype=np.int64)
        np.cumsum(nn, out=off[1:])
        big = np.empty(int(off[-1]), dtype=np.int64)
        for res in range(4):                      # arrays start at any byte: one u4 view of the input per residue
            sel = np.flatnonzero(st % 4 == res)
            if not len(sel):
                continue
            words = np.frombuffer(raw, dtype="<u4", count=(L - res) // 4, offset=res)
            k, w0, d0 = nn[sel], (st[sel] - res) // 4, off[sel]
            nz = k > 0
            k, w0, d0 = k[nz], w0[nz], d0[nz]
            if not len(k):
                continue
            tot = int(k.sum())
            within = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k)
            big[np.repeat(d0, k) + within] = words[np.repeat(w0, k) + within]
        if big.size and int(big.max()) >= P:
            raise ValueError("proof: field value not below p")
        out._flat = (big, np.asarray(idx, dtype=np.int64), off[:-1], nn)
        o = off.tolist()
        for j, i in enumerate(idx):
            v = big[o[j]:o[j + 1]]
            sh = shapes[j]
            out[i] = v if len(sh) == 1 else v.reshape(sh)
    return out


def _load_msgs_ref(r):
    take = r.take
    b = r.b
    (count,) = struct.unpack("<I", take(4))
    msgs = []
    for _ in range(count):
        tag = take(1)[0]
        if tag == 0:
            (n,) = struct.unpack("<Q", take(8))
            msgs.append(bytes(take(n)))
        elif tag == 1:
            ndim = take(1)[0]
            if ndim > MAX_NDIM:
                raise ValueError("proof: array rank")
            shape = struct.unpack(f"<{ndim}Q", take(8 * ndim))
            n = int(np.prod(shape, dtype=np.uint64)) if ndim else 1
            if n > (len(b) - r.pos) // 4:
                raise ValueError("proof: truncated")
            a = np.frombuffer(take(4 * n), dtype="<u4")
            if a.size and int(a.max()) >= P:
                raise ValueError("proof: field value not below p")
            msgs.append(a.astype(np.int64).reshape(shape))
        else:
            raise ValueError("proof: unknown message type")
    return msgs
