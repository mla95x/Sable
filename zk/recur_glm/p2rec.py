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
import os
import numpy as np
from ..field import P
from .. import transcript as trm
from .vdict import VDict

C, PUB, M, W, O, H = 1, 2, 3, 4, 5, 6
IMP = 7                 # an element of a state digest made in another recording segment (segrec.merge resolves it)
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
        self.tags = []                                # per batch: the transcript (fork path) it belongs to
        self.spg = []                                 # per batch: True for a sponge's permutations (PC.coverage),
                                                      # or a (B,) bool array (a merged segmented recording)
        self.n = 0

    def add(self, ins, alt=None, sel=None, tag=(), sponge=False):
        """ins (B, 16) ids: B permutations; returns their output ids (B, 16).  tag: the fork path of the
        transcript whose sponge (or checks) they belong to (segrec: which segment keeps them).  sponge: a
        sponge's permutation (a transcript's, a copy of it, a side sponge), whose reads of a message element
        absorb it and check nothing (p2chip.coverage)."""
        ins = np.asarray(ins, dtype=np.int64).reshape(-1, 16)
        B = ins.shape[0]
        self.tags.append((tag, B))
        self.spg.append(bool(sponge))
        self.ins.append(ins)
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
        """(n,) bool: the sponge permutations (add(sponge=True))."""
        if len(self.spg) != len(self.ins):
            raise ValueError("p2rec: a permutation list without sponge tags (recorded before 2026-11-28)")
        out = np.zeros(self.n, dtype=bool)
        t = 0
        for a, f in zip(self.ins, self.spg):
            B = a.shape[0]
            out[t:t + B] = f
            t += B
        return out


ZERO = int(vid(C, 0))
ROOT = [None]           # the recording's root transcript
SEG = [None]            # segrec: the segment policy of a segmented recording (None: record everything)


class Sponge:
    """The duplex sponge of p2s.cuh on ids."""

    def __init__(self, perms, tag=()):
        self.perms, self.tag = perms, tag
        self.s = np.full(16, ZERO, dtype=np.int64)
        self.nin = self.nout = 0

    def copy(self):
        c = Sponge(self.perms, self.tag)
        c.s, c.nin, c.nout = self.s.copy(), self.nin, self.nout
        return c

    def _perm(self):
        self.s = self.perms.add(self.s[None], tag=self.tag, sponge=True)[0]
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


class Shared:
    """The recording shared by a transcript and its forks (Transcript.fork: a distributed proof's work
    units): one permutation list; draws, query bits, grinds and roots; and message records under global
    message indices, given in order of first use, order[g] = (fork path, local index) (flatten)."""

    def __init__(self):
        self.perms = Perms()
        self.draws, self.bits, self.grinds, self.roots = [], [], [], []
        self.recs, self.sent, self.vsrc = {}, {}, VDict()
        self.order, self.gidx = [], {}
        self.digests = {}             # Transcript.state_digest bytes -> their element ids (squeezed)
        self.pinned = {}              # global message index -> its words: caps fixed by the model (pin_caps)
        self.dup = {}                 # bytes -> global indices of byte messages sent more than once
        self.capidx = {}              # id(cap array) -> (array, global message index): gpcs commit (cap_sent)
        self.draw_tags = []           # per draw: (fork path, its index among that transcript's draws)
        self.imports = []             # (digest bytes, import index): IMP ids of digests made in other segments
        self.regions = []             # segrec: (region, perms.n, ops, lists, asserts) at each region switch
        # p2chip.coverage: per global message index read, (id kind M / W / H, number of element ids); the
        # messages the sponge absorbed; the proof-of-work nonce messages
        self.mform, self.absorbed, self.grind_msgs = {}, set(), set()

    def g(self, path, i):
        k = (path, i)
        if k not in self.gidx:
            self.gidx[k] = len(self.order)
            self.order.append(k)
        return self.gidx[k]


SITES = os.environ.get("ZK_COV_SITES") == "1"       # p2chip.coverage reports name the verifier's line of each message


def _form(sh, g, kind, n):
    """Message g read by the recorded verifier: its element ids are (kind, g, k) for k < n (p2chip.coverage)."""
    sh.mform[g] = (kind, n)
    if SITES:
        import sys
        f = sys._getframe(2)
        while f is not None and f.f_code.co_filename.endswith(("transcript.py", "p2rec.py")):
            f = f.f_back
        if f is not None:
            sh.__dict__.setdefault("msite", {})[g] = f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} " \
                                                      f"{f.f_code.co_name}"


def pin_caps(caps, idx=None):
    """While recording: the sent cap messages caps (bytes) are the model's (the weight commitment C_W, a
    fixed table): layer 1 reads their words as values of its verification key, so a proof of other
    weights or tables has no layer-1 proof (the verifier's digest check itself is outside the trace).
    idx: their global message indices (gpcs.cap_msgs); else found by value, refused when ambiguous."""
    sh = ROOT[0].sh
    for j, b in enumerate(caps):
        i = idx[j] if idx is not None else msg_of(sh, b)
        sh.pinned[i] = np.frombuffer(bytes(b), dtype="<u4").astype(np.int64)


def pin_bytes(tr, b):
    """While recording: the byte message b that tr's last send_bytes read (the verifier parses it in Python, so
    its content is circuit structure: the LogUp chunk assignment, the GLM layout) is pinned like a cap: every
    word (word mode, p2words) or 16-bit limb (limb mode, p2limb) the transcript absorbed for it becomes a value of
    layer 1's verification key; the header (length and mode) is a constant already (absorb).  By the index
    send_bytes assigned, never by value.  A no-op for a plain transcript (prover, plain verifier, a segment
    worker's unowned fork), so main proofs are unchanged (docs/zk/assignment-pin.md)."""
    if not isinstance(tr, P2RecTranscript):
        return
    last = tr.__dict__.get("_last_bytes")
    if not tr.verifier or last is None or last[1] is not b and bytes(last[1]) != bytes(b):
        raise RuntimeError("pin_bytes: b is not the byte message this transcript last read")
    data = bytes(b)
    if not data:                    # nothing absorbed but the header 0, a constant already
        return
    tr.sh.pinned[last[0]] = np.frombuffer(data + bytes(-len(data) % 4), dtype="<u4").astype(np.int64)


def msg_of(sh, b):
    """The global message index of the byte message b (a cap): refused if those bytes were sent in more than
    one message, where a lookup by value could pick the wrong message (a tiny outer recording can have one)."""
    b = bytes(b)
    if b in sh.dup:
        raise RuntimeError(f"a cap's bytes ({len(b)} bytes) were sent in messages {sh.dup[b]}: its message is ambiguous")
    return sh.sent[b]


class FlatMsgs(list):
    """flatten's list, with its runs [(the fork's message list, first index, count)] in order (msgflat.words)."""
    _runs = None


_RUNS = {}


def _order_runs(order):
    """order (path, i) as runs (path, first i, count) of consecutive messages of one transcript (per recording:
    kept by the identity and length of order)."""
    key = (id(order), len(order))
    if key not in _RUNS:
        runs = []
        for path, i in order:
            if runs and runs[-1][0] == path and runs[-1][1] + runs[-1][2] == i:
                runs[-1][2] += 1
            else:
                runs.append([path, i, 1])
        _RUNS.clear()
        _RUNS[key] = [tuple(r) for r in runs]
    return _RUNS[key]


def flatten(proof, order):
    """A proof's messages (nested {"msgs", "forks"} or a list) in the global order of a recording (by runs of
    consecutive messages: the same list as message by message)."""
    out = FlatMsgs()
    runs = []
    for path, i, n in _order_runs(order):
        d = proof
        for lb in path:
            d = d["forks"][lb]
        m = d["msgs"] if isinstance(d, dict) else d
        if i + n > len(m):
            raise IndexError("proof has fewer messages than the recording reads")
        out.extend(m[i:i + n])
        runs.append((m, i, n))
    out._runs = runs
    return out


class P2RecTranscript(trm.Transcript):
    """Verifier-mode Poseidon2 Transcript that records the ids of everything it absorbs and squeezes
    (the fields the algebra recorder reads are those of trx.RecTranscript).  Its forks record into the
    same Shared: a fork's label is public (constants), its seed and the digests other transcripts absorb
    (joins, producer bindings) are elements squeezed from a copy of a state (state_digest)."""

    def __init__(self, label, D, msgs=None, parent=None, flabel=None):
        super().__init__(label, D, msgs=msgs)
        self.label = bytes(label)
        self.sh = Shared() if parent is None else parent.sh
        self.path = () if parent is None else parent.path + (bytes(flabel),)
        sh = self.sh
        self.perms, self.draws, self.bits, self.grinds, self.roots = sh.perms, sh.draws, sh.bits, sh.grinds, sh.roots
        self.recs, self.sent, self.vsrc = sh.recs, sh.sent, sh.vsrc
        self.pinned = sh.pinned        # the pinned caps (as the Qwen recorder exposes them: layer1_cached._fingerprint)
        self.sp = Sponge(self.perms, self.path)
        self._ndraw, self._dig = 0, False
        if parent is None:
            ROOT[0] = self
        enc = encode(PREFIX + self.label)
        if parent is None:            # the root's first message: the protocol prefix and the statement
            for e in range(len(enc)):
                self.sp.elem(int(vid(PUB, e)))
        else:                         # a fork's: the prefix and its label, fixed by the circuit
            self.sp.elems(vid(C, np.array(enc, dtype=np.int64)))
        self._src = None               # (local message index, "f" field / "b" bytes) of the message being absorbed
        self.statement = None

    def _g(self, i):
        return self.sh.g(self.path, i)

    def absorb(self, data):
        self._last_bytes = None         # (send_bytes sets it after its absorb)
        data = bytes(data)
        enc = encode(data)
        n = len(data)
        sp = self.sp
        sp.elem(int(vid(C, enc[0])))
        if self._src is None:
            dig = self.sh.digests.get(data)
            if dig is not None and enc[0] == 2 * n:       # another transcript's state digest
                sp.elems(dig)
            elif self._dig:                               # a digest made in another segment (segrec)
                assert enc[0] == 2 * n
                k0 = 8 * len(self.sh.imports)
                self.sh.imports.append((data, k0))
                sp.elems(vid(IMP, k0 + np.arange(n // 4, dtype=np.int64)))
            else:
                sp.elems(vid(C, np.array(enc[1:], dtype=np.int64)))
        else:
            i, kd = self._src
            g = self._g(i)
            if enc[0] == 2 * n:
                ids = vid(M if kd == "f" else W, (g << 32) | np.arange(n // 4, dtype=np.int64))
            else:
                assert kd == "b"
                ids = vid(H, (g << 32) | np.arange(len(enc) - 1, dtype=np.int64))
            self.sh.absorbed.add(g)
            _form(self.sh, g, int(kind_of(ids[:1])[0]) if len(ids) else (M if kd == "f" else W), len(ids))
            sp.elems(ids)
        super().absorb(data)

    def state_digest(self):
        c = self.sp.copy()
        ids = np.array([c.squeeze() for _ in range(8)], dtype=np.int64)
        d = super().state_digest()
        self.sh.digests[d] = ids
        return d

    def absorb_state(self, prefix, digest):
        """Transcript.absorb_state; the digest message is marked (an import when another segment made it)."""
        self.absorb(prefix)
        self._dig = True
        try:
            self.absorb(digest)
        finally:
            self._dig = False

    def fork(self, label):
        if SEG[0] is not None and self.path == ():
            return SEG[0].fork(self, label)
        seed = self.seed()
        child = type(self)(b"fork|" + label + b"|", self.D, msgs=self.fork_proofs[label] if self.verifier else None,
                           parent=self, flabel=label)
        child.absorb(seed)
        self.forks[label] = child
        return child

    def join(self, labels):
        if SEG[0] is not None and self.path == ():
            SEG[0].before_join(self)
        return super().join(labels)

    def send(self, arr):
        self._last_bytes = None
        i = self.pos if self.verifier else len(self.msgs)
        self._src = (i, "f")
        try:
            out = np.array(super().send(arr), dtype=np.int64, copy=True, order="C")
        finally:
            self._src = None
        self.vsrc[id(out)] = (out, "m", self._g(i), None)
        return out

    def send_bytes(self, b=None):
        i = self.pos if self.verifier else len(self.msgs)
        self._src = (i, "b")
        try:
            b = super().send_bytes(b)
        finally:
            self._src = None
        g = self._g(i)
        bb = bytes(b)
        if bb in self.sent and self.sent[bb] != g:
            self.sh.dup.setdefault(bb, [self.sent[bb]]).append(g)
        self.sent[bb] = g
        self._last_bytes = (g, b)
        return b

    def cap_sent(self, cap, i):
        """gpcs (verifier): cap (its array) was read from this transcript's message i; returns its global index."""
        g = self._g(i)
        self.sh.capidx[id(cap)] = (cap, g)
        return g

    def cap_msg(self, cap):
        """The global message of a commitment cap: by the array gpcs stored when it read it, else by value."""
        e = self.sh.capidx.get(id(cap))
        if e is not None and e[0] is cap:
            return e[1]
        return msg_of(self.sh, np.asarray(cap).astype("<u4").tobytes())

    def challenge_base(self, k=1):
        ids = [self.sp.squeeze() for _ in range(k)]
        out = np.array(super().challenge_base(k), dtype=np.int64)
        self.draws.append((ids, k, out.tolist()))
        self.sh.draw_tags.append((self.path, self._ndraw))
        self._ndraw += 1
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
        self._last_bytes = None
        g = self._g(self.pos)
        arr = np.array(super().record(arr), dtype=np.int64, copy=True, order="C")
        _form(self.sh, g, M, int(arr.size))
        self.recs[id(arr)] = (g, arr)
        self.vsrc[id(arr)] = (arr, "m", g, None)
        return arr

    def record_bytes(self, b=None):
        self._last_bytes = None
        g = self._g(self.pos)
        b = super().record_bytes(b)
        _form(self.sh, g, W, -(-len(b) // 4))           # read as 32-bit words W(g, j) (Merkle path siblings)
        self.recs[id(b)] = (g, b)
        return b

    def verify_grind_bytes(self, bits):
        fork = self.sp.copy()
        i = self.pos
        ok = super().verify_grind_bytes(bits)
        enc = encode(self.msgs[i])
        if enc[0] != 16:
            raise NotImplementedError("nonce words must be field elements")
        g = self._g(i)
        self.sh.grind_msgs.add(g)
        fork.elem(int(vid(C, 16)))
        for j in range(2):
            fork.elem(int(vid(W, (g << 32) | j)))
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
    if tracing() is None:                   # not recording (a cached layer's public input): the plain value
        idx = np.asarray(idx, dtype=np.int64)
        return p2hash.side(np.concatenate([[tag], np.asarray(arr, dtype=np.int64).reshape(-1)[idx]]), k)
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
    if hasattr(rt, "sh"):                       # a draw of the root transcript (segrec renumbers draws by tag)
        rt.sh.draw_tags.append((rt.path, rt._ndraw))
        rt._ndraw += 1
    rt.vsrc[id(out)] = (out, "x", len(rt.draws) - 1, None)
    return out
