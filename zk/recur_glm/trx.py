"""The main proof's Fiat-Shamir transcript as a layout for the recursive verifier (layer 1).

record() replays a verifier run with a Transcript that logs every absorbed byte with its origin and
every output block; layout() turns the log into the transcript's byte stream, the BLAKE3 compressions
of the sequential mode (absorbing and output) and the challenge draws.  The layout depends only on
the main circuit (model, shapes) and on the proof's message sizes, which the circuit fixes; byte
values come from the proof.

Byte origins: ("c", value) a constant (labels, lengths, separators); ("m", i, j) byte j of message i
(field messages: 4 little-endian bytes per element; byte messages as they are); ("o", d, j) byte j of
output digest d."""
import numpy as np
from ..field import P
from .. import transcript as trm
from .b3ref import compress, IV, CHUNK_END, ROOT
from .vdict import VDict

_LEN = 8


class RecTranscript(trm.Transcript):
    """Verifier-mode Transcript that logs its absorbed bytes and output digests (ev)."""

    def __init__(self, label, D, msgs=None):
        super().__init__(label, D, msgs=msgs)
        # the label is the statement (llm.statement): public input bytes ("p", j), not circuit constants
        self.label = bytes(label)
        self.ev = [("raw", [("c", b) for b in b"LLM-SUMCHECK-v7-O|"] + [("p", j) for j in range(len(label))])]
        self.nd = 0                    # output digests so far
        self.outs = []                 # digest d -> bytes
        self.draws = []                # (digest ids, k, values) per base-challenge draw
        self._src = None
        self.bits = []                 # (digest, nbits, k, values) per query-position draw
        self.recs = {}                 # id(object) -> (message index, object) of recorded messages
        self.sent = {}                 # bytes -> message index of sent byte messages
        self.vsrc = VDict()            # id(array) -> (array, "m" / "x", message / draw, flat map)
        self.statement = None          # {name: list of ints}: statement arrays (public inputs)

    def _log_abs(self, data):
        n = len(data)
        self.ev.append(("raw", [("c", b) for b in n.to_bytes(_LEN, "little")]))
        src = self._src
        if src is None:
            self.ev.append(("raw", [("c", b) for b in data]))
        else:
            self.ev.append(("raw", [("m", src, j) for j in range(n)]))

    def absorb(self, data):
        self._log_abs(bytes(data))
        super().absorb(data)

    def send(self, arr):
        i = self._src = self.pos
        try:
            out = np.array(super().send(arr), dtype=np.int64, copy=True, order="C")    # owns its data (see record)
        finally:
            self._src = None
        self.vsrc[id(out)] = (out, "m", i, None)
        return out

    def send_bytes(self, b=None):
        self._src = self.pos
        try:
            b = super().send_bytes(b)
        finally:
            self._src = None
        self.sent[bytes(b)] = self.pos - 1
        return b

    def _out(self, nbytes):
        out = self.h.copy().digest(length=nbytes)
        d = self.nd
        self.nd += 1
        self.outs.append(out)
        self.ev.append(("out", d, nbytes))
        return out, d

    def _squeeze(self, nbytes):
        out, d = self._out(nbytes)
        self.h.update(b"squeeze")
        self.h.update(out[:32])
        self.ev.append(("raw", [("c", b) for b in b"squeeze"] + [("o", d, j) for j in range(min(32, nbytes))]))
        self._last = d
        return out

    def challenge_base(self, k=1):
        buf = self._squeeze(4 * trm.chal_words(k))
        w = np.frombuffer(buf, dtype="<u4").astype(np.int64) & 0x7FFFFFFF
        vals = [int(v) for v in w if v < P]
        if len(vals) < k:
            raise ValueError("transcript: challenge shortfall (prove again with another salt)")
        self.draws.append(([self._last], k, vals[:k]))
        out = np.array(vals[:k], dtype=np.int64)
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
        buf = self._squeeze(8 * k)
        w = np.frombuffer(buf, dtype="<u8")
        qs = (w & np.uint64((1 << nbits) - 1)).astype(np.int64)
        self.bits.append((self._last, nbits, k, qs))
        return qs

    def record(self, arr=None):
        """Recorded (not absorbed) field messages come back as int64 arrays that own their data, so the
        recorders can locate a view of one by its .base (a message that is itself a view of a larger
        buffer, e.g. after unpickling, would hide its views' link to it)."""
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
        base, d = self._out(32)
        self.ev.append(("grind", d, self.pos, bits))
        nonce = int.from_bytes(self.send_bytes(None), "little")
        return self.check_grind(base, nonce, bits)


def record(verify_fn, statement=None):
    """Run verify_fn() with the main transcript replaced by RecTranscript (and the compiled verifier
    core off, so every transcript step goes through it), recording the Merkle checks (mrk) and the
    algebra (alg); with ZK_HASH=poseidon2 the RecTranscript is p2rec.P2RecTranscript (Merkle checks
    recorded by p2rec.hooks).  statement: {name: list of ints} of the public statement arrays (tokens, targets)
    that statement-dependent closed forms read as public inputs.  Returns the RecTranscript."""
    from .. import vcore
    from ..mhash import TR_P2
    import zk.transcript as T
    from . import p2rec
    seen = []

    class _T(p2rec.P2RecTranscript if TR_P2 else RecTranscript):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.statement = statement
            seen.append(self)
    from . import mrk, alg
    orig, en = T.Transcript, vcore.ENABLED
    T.Transcript, vcore.ENABLED = _T, False
    try:
        with (p2rec.hooks(seen) if TR_P2 else mrk.hooks(seen)), alg.hooks(seen), alg.shadows(seen):
            verify_fn()
    finally:
        T.Transcript, vcore.ENABLED = orig, en
    # one transcript, or (Poseidon2) a transcript and its forks, recorded into the first one's Shared
    assert len(seen) == 1 or all(getattr(t, "sh", None) is seen[0].sh for t in seen), "expected one transcript"
    return seen[0]


class Layout:
    """stream: byte origins in absorb order.  blocks: absorbing compressions, block t = stream[64t,
    64t+64) (compressed when byte 64t+65 arrives).  outs: per digest d, (T, pending, nb): T blocks
    compressed before it, the pending block stream[64T, end) and nb output bytes."""

    def __init__(self, stream, outs, draws, grinds):
        self.stream, self.outs, self.draws, self.grinds = stream, outs, draws, grinds

    @property
    def nblocks(self):
        return max(0, (len(self.stream) - 1) // 64)

    def prefix(self, nd):
        """The layout up to output digest nd - 1 (its pending block included), with the draws that
        read only those digests: a smaller instance of the same transcript."""
        T, (_, end), _ = self.outs[nd - 1]
        draws = [dr for dr in self.draws if max(dr[0]) < nd]
        return Layout(self.stream[:end], self.outs[:nd], draws, [g for g in self.grinds if g[0] < nd])

    def compressions(self):
        out_c = sum((nb + 63) // 64 for _, _, nb in self.outs)
        return self.nblocks, out_c


def layout(rt):
    stream, outs, grinds = [], [], []
    for e in rt.ev:
        if e[0] == "raw":
            stream.extend(e[1])
        elif e[0] == "out":
            _, d, nb = e
            n = len(stream)
            T = max(0, (n - 1) // 64)
            outs.append((T, (64 * T, n), nb))
        elif e[0] == "grind":
            grinds.append(e[1:])
    lay = Layout(stream, outs, rt.draws, grinds)
    lay.bits, lay.mlog, lay.label = rt.bits, getattr(rt, "mlog", None), rt.label
    return lay


def byte_values(lay, msgs, outs, label=None):
    """Values of the stream bytes for a proof: msgs the proof messages, outs the output digests, label
    the statement (the transcript label; default: the recorded proof's)."""
    vals = np.zeros(len(lay.stream), dtype=np.uint8)
    label = lay.label if label is None else label
    cache = {}
    for i, o in enumerate(lay.stream):
        if o[0] == "c":
            vals[i] = o[1]
        elif o[0] == "p":
            vals[i] = label[o[1]]
        elif o[0] == "m":
            m = o[1]
            if m not in cache:
                v = msgs[m]
                cache[m] = bytes(v) if isinstance(v, (bytes, bytearray)) else \
                    (np.asarray(v, dtype=np.int64) % P).astype("<u4").tobytes()
            vals[i] = cache[m][o[2]]
        else:
            vals[i] = outs[o[1]][o[2]]
    return vals


def _words(b):
    return np.frombuffer(bytes(b) + bytes((-len(b)) % 4), dtype="<u4").astype(np.int64)


def replay(lay, vals, fill=False):
    """Recompute every output digest from the stream bytes with the reference compression: the
    sequential mode of zk/cuda/b3s.h.  Returns the digests (bytes) and the compression count.
    fill: write the re-absorbed output bytes of vals (origins ("o", d, j)) from the recomputed
    digests, in place, before they are compressed."""
    cv = IV.reshape(1, 8).copy()
    t = 0
    n_comp = 0
    digests = []
    relay = [(i, o[1], o[2]) for i, o in enumerate(lay.stream) if o[0] == "o"] if fill else []
    nxt = 0
    for T, (a, b), nb in lay.outs:
        while nxt < len(relay) and relay[nxt][0] < b:
            i, d, j = relay[nxt]
            vals[i] = digests[d][j]
            nxt += 1
        while t < T:
            blk = _words(vals[64 * t:64 * t + 64]).reshape(1, 16)
            cv = compress(cv, blk, t, 64, 0)[:, :8]
            t += 1
            n_comp += 1
        pend = bytes(vals[a:b])
        w = _words(pend + bytes(64 - len(pend))).reshape(1, 16)
        out = b""
        for j in range((nb + 63) // 64):
            out += compress(cv, w, j, len(pend), CHUNK_END | ROOT)[0].astype("<u4").tobytes()
            n_comp += 1
        digests.append(out[:nb])
    return digests, n_comp


def replay_fast(lay, vals):
    """replay(lay, vals, fill=True) in the compiled core: vals (uint8, relays filled in place).
    Returns (digests, input chaining values of the absorbing blocks, chaining values of the outputs)."""
    from .. import vcore
    if not hasattr(lay, "_relays"):
        lay._relays = [(i, o[1], o[2]) for i, o in enumerate(lay.stream) if o[0] == "o"]
    cin, ocv, dig = vcore.trx_replay(vals, lay.outs, lay._relays)
    return dig, cin, ocv


def draw_values(lay, digests):
    """The base challenges of every draw, by rejection sampling of 31-bit words of its digests."""
    out = []
    for ds, k, _ in lay.draws:
        vals = []
        for d in ds:
            w = np.frombuffer(digests[d], dtype="<u4").astype(np.int64) & 0x7FFFFFFF
            vals.extend(int(v) for v in w if v < P)
        out.append(vals[:k])
    return out
