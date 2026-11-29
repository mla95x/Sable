"""Recording a main proof built with ZK_HASH=poseidon2 for the recursive verifier (layer 1): the
transcript (zk/cuda/p2s.cuh) and the commitment's Merkle checks (zk/mhash.py) as one list of Poseidon2
permutations whose 16 inputs each name the value they read.

Value ids (int64, kind << 56 | payload):
  C   constant v                          (payload v)
  PUB element e of the transcript's first message (the protocol prefix and the statement: public)
  M   element e of field message i        (payload i << 32 | e; sent or recorded)
  W   32-bit word j of byte message i     (payload i << 32 | j; caps, path siblings, nonces)
  H   16-bit limb l of byte message i     (payload i << 32 | l: limb l of word l // 2; byte messages whose
      words are not all field elements, absorbed in two limbs per word)
  O   output j of permutation t           (payload 16 t + j)
A permutation input is ins[j], or alt[j] when its selector bit is set: a path node takes (current,
sibling) or (sibling, current) by bit b of query qi (sel = (qi, b)).

Recorded besides the permutations: draws (output ids, k, values) of the base challenges, the query
draw (nbits, ids (k, chunks), positions), proof-of-work checks (ids, bits) and root checks (digest ids
(Q, 8), cap message, shift: the digest equals cap entry q >> shift).  The structure depends only on
the circuit; values come from the proof (p2chip.evaluate)."""
import contextlib
import numpy as np
from ..field import P
from .. import transcript as trm
from .vdict import VDict

C, PUB, M, W, O, H = 1, 2, 3, 4, 5, 6
SH = 56
CH = 24                 # bits per squeezed element read by query positions and proofs of work
PREFIX = b"LLM-SUMCHECK-v7-O|"


def vid(kind, payload):
    return (np.int64(kind) << SH) | np.asarray(payload, dtype=np.int64)


def kind_of(ids):
    return np.asarray(ids, dtype=np.int64) >> SH


def payload(ids):
    return np.asarray(ids, dtype=np.int64) & ((1 << SH) - 1)


def encode(data):
    """The elements absorbed for a message of bytes (p2s_absorb_words): header, then the payload."""
    data = bytes(data)
    n = len(data)
    w = np.frombuffer(data + bytes(-n % 4), dtype="<u4").astype(np.int64)
    if n % 4 == 0 and bool(np.all(w < P)):
        return [2 * n] + w.tolist()
    h = np.empty(2 * len(w), dtype=np.int64)          # 16-bit halves, interleaved (no np.stack: the recorder's
    h[0::2], h[1::2] = w & 0xFFFF, w >> 16              # array hook made dead constants of them)
    return [2 * n + 1] + h.tolist()


class Perms:
    """The permutation list: ins, alt (-1: none) (n, 16) ids, sel (n, 2) (-1: none)."""

    def __init__(self):
        self.ins, self.alt, self.sel = [], [], []     # alt / sel None: none in the batch
        self.spg = []                                  # per add call: True for a sponge permutation (PC.coverage)
        self.n = 0

    def add(self, ins, alt=None, sel=None, sponge=False):
        """ins (B, 16) ids: B permutations; returns their output ids (B, 16).  sponge: the transcript's sponge
        (or a copy of it), whose reads of a message are its absorption, not a check of it."""
        ins = np.asarray(ins, dtype=np.int64).reshape(-1, 16)
        B = ins.shape[0]
        self.ins.append(ins)
        self.spg.append(bool(sponge))
        self.alt.append(None if alt is None else np.asarray(alt, dtype=np.int64))
        self.sel.append(None if sel is None else np.asarray(sel, dtype=np.int64))
        t = self.n + np.arange(B)
        self.n += B
        return vid(O, 16 * t[:, None] + np.arange(16)[None, :])

    def arrays(self):
        ins = np.concatenate(self.ins) if self.ins else np.zeros((0, 16), dtype=np.int64)
        alt = np.full((self.n, 16), -1, dtype=np.int64)
        sel = np.full((self.n, 2), -1, dtype=np.int64)
        t = 0
        for a, b, s in zip(self.ins, self.alt, self.sel):
            B = a.shape[0]
            if b is not None:
                alt[t:t + B] = b
            if s is not None:
                sel[t:t + B] = s
            t += B
        return ins, alt, sel

    def sponge_mask(self):
        """(n,) bool: the sponge permutations."""
        return np.repeat(np.array(self.spg, dtype=bool), [a.shape[0] for a in self.ins]) if self.ins \
            else np.zeros(0, dtype=bool)


ZERO = int(vid(C, 0))


class Sponge:
    """The duplex sponge of p2s.cuh on ids."""

    def __init__(self, perms):
        self.perms = perms
        self.s = np.full(16, ZERO, dtype=np.int64)
        self.nin = self.nout = 0

    def copy(self):
        c = Sponge(self.perms)
        c.s, c.nin, c.nout = self.s.copy(), self.nin, self.nout
        return c

    def _perm(self):
        self.s = self.perms.add(self.s[None], sponge=True)[0]
        self.nin = 0

    def elem(self, x):
        self.nout = 0
        self.s[self.nin] = x
        self.nin += 1
        if self.nin == 8:
            self._perm()

    def elems(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if not len(ids):
            return
        self.nout = 0
        a = 0
        while a < len(ids):
            k = min(8 - self.nin, len(ids) - a)
            self.s[self.nin:self.nin + k] = ids[a:a + k]
            self.nin += k
            a += k
            if self.nin == 8:
                self._perm()

    def squeeze(self):
        if self.nin or not self.nout:
            self._perm()
            self.nout = 8
        r = int(self.s[8 - self.nout])
        self.nout -= 1
        return r


class P2RecTranscript(trm.Transcript):
    """Verifier-mode Poseidon2 Transcript that records the ids of everything it absorbs and squeezes
    (the fields the algebra recorder reads are those of trx.RecTranscript)."""

    def __init__(self, label, D, msgs=None):
        super().__init__(label, D, msgs=msgs)
        self.label = bytes(label)
        self.perms = Perms()
        self.sp = Sponge(self.perms)
        for e in range(len(encode(PREFIX + self.label))):
            self.sp.elem(int(vid(PUB, e)))
        self.draws, self.bits, self.grinds, self.roots = [], [], [], []
        self._src = None               # (message index, "f" field / "b" bytes) of the message being absorbed
        self.recs, self.sent, self.vsrc = {}, {}, VDict()
        self.dup = {}                  # bytes -> message indices, for byte messages sent more than once
        self.capidx = {}               # id(cap array) -> (array, message index): gpcs commit (cap_sent)
        self.pinned = {}               # message index -> its words: caps fixed by a verification key (layer._pin_vk)
        self.pinned_h = {}             # message index -> its 16-bit halves: byte messages fixed by the recorded
                                       # structure (the LogUp chunk assignment, llm._pin_assign)
        self.absorbed = set()          # indices of the messages the sponge absorbed (PC.coverage)
        self.grind_msgs = set()        # indices of the proof-of-work nonce messages (PC.coverage)
        self.statement = None

    def absorb(self, data):
        data = bytes(data)
        enc = encode(data)
        n = len(data)
        sp = self.sp
        sp.elem(int(vid(C, enc[0])))
        if self._src is None:
            sp.elems(vid(C, np.array(enc[1:], dtype=np.int64)))
        else:
            i, kd = self._src
            self.absorbed.add(i)
            if enc[0] == 2 * n:
                ids = vid(M if kd == "f" else W, (i << 32) | np.arange(n // 4, dtype=np.int64))
            else:
                assert kd == "b"
                ids = vid(H, (i << 32) | np.arange(len(enc) - 1, dtype=np.int64))
            sp.elems(ids)
        super().absorb(data)

    def send(self, arr):
        i = self.pos if self.verifier else len(self.msgs)
        self._src = (i, "f")
        try:
            out = np.array(super().send(arr), dtype=np.int64, copy=True, order="C")
        finally:
            self._src = None
        self.vsrc[id(out)] = (out, "m", i, None)
        return out

    def send_bytes(self, b=None):
        i = self.pos if self.verifier else len(self.msgs)
        self._src = (i, "b")
        try:
            b = super().send_bytes(b)
        finally:
            self._src = None
        if bytes(b) in self.sent:
            self.dup.setdefault(bytes(b), [self.sent[bytes(b)]]).append(i)
        self.sent[bytes(b)] = i
        return b

    def cap_sent(self, cap, i):
        self.capidx[id(cap)] = (cap, i)

    def cap_msg(self, cap):
        """The message of a commitment cap: by the array gpcs stored when its message was read, else by value."""
        e = self.capidx.get(id(cap))
        if e is not None and e[0] is cap:
            return e[1]
        return self.msg_of(np.asarray(cap).astype("<u4").tobytes())

    def msg_of(self, b):
        """The message index of the byte message b (a cap): refused if those bytes were sent more than once,
        where the lookup by value could pick the wrong message (2026-11-22 audit)."""
        b = bytes(b)
        if b in self.dup:
            raise RuntimeError(f"a cap's bytes ({len(b)} bytes) were sent in messages {self.dup[b]}: its message is "
                               "ambiguous")
        return self.sent[b]

    def challenge_base(self, k=1):
        ids = [self.sp.squeeze() for _ in range(k)]
        out = np.array(super().challenge_base(k), dtype=np.int64)
        self.draws.append((ids, k, out.tolist()))
        self.vsrc[id(out)] = (out, "x", len(self.draws) - 1, None)
        return out

    def challenge(self, k=None, D=None):
        D = self.D if D is None else D
        if k is None:
            return self.challenge_base(D)
        out = self.challenge_base(D * k).reshape(k, D).T.copy()
        self.vsrc[id(out)] = (out, "x", len(self.draws) - 1, np.arange(D * k).reshape(k, D).T.reshape(-1))
        return out

    def challenge_bits(self, nbits, k):
        c = (nbits + CH - 1) // CH
        ids = np.array([[self.sp.squeeze() for _ in range(c)] for _ in range(k)], dtype=np.int64).reshape(k, c)
        qs = super().challenge_bits(nbits, k)
        self.bits.append((nbits, ids, qs))
        return qs

    def record(self, arr=None):
        i = self.pos
        arr = np.array(super().record(arr), dtype=np.int64, copy=True, order="C")
        self.recs[id(arr)] = (i, arr)
        self.vsrc[id(arr)] = (arr, "m", i, None)
        return arr

    def record_bytes(self, b=None):
        i = self.pos
        b = super().record_bytes(b)
        self.recs[id(b)] = (i, b)
        return b

    def verify_grind_bytes(self, bits):
        fork = self.sp.copy()
        i = self.pos
        self.grind_msgs.add(i)
        ok = super().verify_grind_bytes(bits)
        enc = encode(self.msgs[i])
        if enc[0] != 16:
            raise NotImplementedError("nonce words must be field elements")
        fork.elem(int(vid(C, 16)))
        for j in range(2):
            fork.elem(int(vid(W, (i << 32) | j)))
        self.grinds.append(([fork.squeeze() for _ in range((bits + CH - 1) // CH)], bits))
        return ok


# ------------------------------------------------------------------ Merkle hooks
class Dig(np.ndarray):
    """Digests (Q, 8) with their ids (Q, 8)."""


def _dig(vals, ids):
    d = np.asarray(vals).view(Dig)
    d.ids = ids
    return d


def _find(rt, a):
    o = a
    while o is not None:
        if id(o) in rt.recs:
            return rt.recs[id(o)]
        o = getattr(o, "base", None)
    raise KeyError("not a view of a recorded message")


def _compress(perms, l, r):
    return perms.add(np.concatenate([l, r], axis=1))[:, :8]


@contextlib.contextmanager
def hooks(seen):
    """Record mhash.leaves / mhash.paths (the commitment's query checks) into seen[0]."""
    from .. import mhash
    orig_leaves, orig_paths = mhash.leaves, mhash.paths

    def leaves(vals, prev=None):
        rt = seen[0]
        i, arr = _find(rt, vals)
        assert vals.flags.c_contiguous and arr.dtype == np.int64
        off = (vals.ctypes.data - arr.ctypes.data) // 8
        Q, ncols = vals.shape[0], vals.shape[1]
        base = off + np.arange(Q, dtype=np.int64)[:, None] * (ncols * 4)
        h = None if prev is None else prev.ids
        for c0 in range(0, ncols, mhash.CHUNK):
            E = 4 * min(mhash.CHUNK, ncols - c0)
            s = np.full((Q, 16), ZERO, dtype=np.int64)
            for b0 in range(0, E, 8):
                k = np.arange(b0, min(E, b0 + 8))
                s[:, :len(k)] = vid(M, (i << 32) | (base + 4 * c0 + k[None, :]))
                s = rt.perms.add(s)
            d = s[:, :8]
            h = d if h is None else _compress(rt.perms, h, d)
        return _dig(orig_leaves(vals, prev), h)

    def paths(h, path, idx, cap, cm=None, inject=None):
        rt = seen[0]
        ok = orig_paths(h, path, idx, cap, cm, inject)
        Q, depth = path.shape[0], path.shape[1]
        nbits, _, qs = rt.bits[-1]
        nl = (cap.shape[0] << depth).bit_length() - 1
        s = nbits - nl
        assert np.array_equal(np.asarray(qs) >> s, np.asarray(idx))
        hid = h.ids
        qi = np.arange(Q, dtype=np.int64)
        if depth:
            m, b = _find(rt, path)
            boff = path.ctypes.data - np.frombuffer(b, dtype=np.uint8).ctypes.data
            assert path.flags.c_contiguous and boff % 4 == 0
            wbase = boff // 4 + qi[:, None] * (depth * 8)
        for L in range(depth):
            sib = vid(W, (m << 32) | (wbase + 8 * L + np.arange(8)[None, :]))
            ins = np.concatenate([hid, sib], axis=1)
            alt = np.concatenate([sib, hid], axis=1)
            hid = rt.perms.add(ins, alt, np.stack([qi, np.full(Q, s + L)], 1))[:, :8]
            if inject is not None and inject.get(cm - L - 1) is not None:
                hid = _compress(rt.perms, hid, inject[cm - L - 1].ids)
        rt.roots.append((hid, rt.cap_msg(cap), s + depth))
        return ok

    mhash.leaves, mhash.paths = leaves, paths
    try:
        yield
    finally:
        mhash.leaves, mhash.paths = orig_leaves, orig_paths


def side_digest(arr, idx, k, tag):
    """Recorded (alg tracing on): p2hash.side([tag] + arr.flat[idx], k) for a message arr of the recorded
    transcript, its permutations proved by the Poseidon2 chip like the transcript's (a fresh sponge on the
    same permutation list); returns the k values, registered as a draw."""
    from .. import p2hash
    from .alg import tracing
    rt = tracing().rt
    _, kind, i, _ = rt.vsrc[id(arr)]
    assert kind == "m", "side_digest of an array that is not a message"
    idx = np.asarray(idx, dtype=np.int64)
    sp = Sponge(rt.perms)
    sp.elem(int(vid(C, tag)))
    sp.elems(vid(M, (int(i) << 32) | idx))
    ids = [sp.squeeze() for _ in range(k)]
    out = p2hash.side(np.concatenate([[tag], np.asarray(arr, dtype=np.int64).reshape(-1)[idx]]), k)
    rt.draws.append((ids, k, out.tolist()))
    rt.vsrc[id(out)] = (out, "x", len(rt.draws) - 1, None)
    return out
