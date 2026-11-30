"""Fiat-Shamir transcript (BLAKE3 compression function in sequential mode, zk/cuda/b3s.h), field
elements by rejection sampling; with ZK_HASH=poseidon2 (zk/mhash.py) a Poseidon2 duplex sponge
(zk/cuda/p2s.cuh) whose challenges are squeezed field elements.  A transcript can name its hash
(hash="blake3" / "poseidon2") instead of taking the process's: such a transcript runs on the host only
(the device kernels are built for the process's hash)."""
import re
import numpy as np
import blake3
import torch
from .field import P
from .b3s import Hasher, P2Sponge
from .mhash import TR_P2


class Transcript:
    """Prover mode records every sent message; verifier mode replays them."""

    def __init__(self, label: bytes, D: int, msgs=None, forks=None, hash=None):
        """msgs: the verifier's messages (a list, or a proof() dict with its forks); forks: the forks'
        proof() dicts by label (verifier); hash: "blake3" / "poseidon2" (default the process's, TR_P2)."""
        assert hash in (None, "blake3", "poseidon2"), hash
        if isinstance(msgs, dict):
            msgs, forks = msgs["msgs"], msgs["forks"]
        self.D = D
        self.label = bytes(label)
        self.p2 = TR_P2 if hash is None else hash == "poseidon2"
        self._h = (P2Sponge if self.p2 else Hasher)(b"LLM-SUMCHECK-v7-O|" + label)
        self._pending = []           # prover: byte messages whose data is still being copied
        self.dev = None              # prover: device session (begin_device), see DevTr
        self.n_absorbed = 0
        self.verifier = msgs is not None
        self.msgs = list(msgs) if msgs is not None else []
        self.pos = 0
        self.sent_bytes = 0
        self.forks = {}              # label -> child Transcript (work units, see fork)
        self.fork_proofs = dict(forks or {})

    @property
    def h(self):
        """The hash state; deferred sends are absorbed first, a device session is ended."""
        if self._pending:
            self.flush()
        if self.dev is not None:
            self.end_device()
        return self._h

    # ---------------------------------------------------------------- work-unit forks
    def fork(self, label: bytes):
        """A child transcript for one work unit, seeded by this transcript's current state and label.
        Forks taken at one state are independent (a prover may run them on different cards); the
        prover keeps their messages apart, the verifier replays them from the proof's forks."""
        child = fork_from(self.seed(), label, self.D, self.fork_proofs[label] if self.verifier else None,
                          hash="poseidon2" if self.p2 else "blake3")
        self.forks[label] = child
        return child

    def seed(self):
        """The digest forks are seeded by (the current state, state_digest)."""
        return self.state_digest()

    def state_digest(self):
        """This transcript's current state as another transcript absorbs it (fork seeds, joins, producer
        bindings): the state bytes, or with Poseidon2 8 elements squeezed from a copy of the state (values
        the recursive verifier names as permutation outputs)."""
        return state_digest(self.h, self.p2)

    def absorb_state(self, prefix, digest):
        """Absorb another transcript's state_digest after a public prefix: one message (BLAKE3), or the
        prefix and the digest's elements as two (Poseidon2: an element-aligned message)."""
        if self.p2:
            self.absorb(prefix)
            self.absorb(digest)
        else:
            self.absorb(prefix + digest)

    def add_fork(self, label, child):
        """Attach a fork run elsewhere (a worker's child transcript or a ForkResult)."""
        self.forks[label] = child

    def join(self, labels):
        """Absorb the final states of the given forks, in order."""
        for lb in labels:
            c = self.forks[lb]
            if self.verifier and c.pos != len(c.msgs):
                raise ValueError(f"fork {lb!r}: {len(c.msgs) - c.pos} unread messages")
            self.absorb_state(b"join|" + lb + b"|", c.state_digest())

    def proof(self):
        """Prover: the messages of this transcript and of its forks (nested)."""
        self.flush()
        # C order: the serialized proof does not depend on how a message was laid out in memory
        msgs = [np.ascontiguousarray(m) if isinstance(m, np.ndarray) else m for m in self.msgs]
        return {"msgs": msgs, "forks": {k: c.proof() for k, c in self.forks.items()}}

    def total_bytes(self):
        return self.sent_bytes + sum(c.total_bytes() for c in self.forks.values())

    # ---------------------------------------------------------------- device session (prover)
    def begin_device(self):
        """Keep the state on the device: absorbs, sends and challenges are queued as kernels and
        challenges come back as lazy device arrays (lazy.Lz) until an operation needs the host
        state (grinding, query sampling) or end_device()."""
        from .devtr import DevTr
        if self.p2 != TR_P2:             # the device kernels run the process's hash: stay on the host
            return
        if self.dev is None and not self.verifier:
            self.flush()
            self.dev = DevTr(self, session=True)

    def end_device(self):
        d, self.dev = self.dev, None
        if d is not None:
            d.end()

    def send_bytes_deferred(self, fn):
        """Prover: a byte message produced later by fn() (e.g. after an asynchronous device copy);
        it is sent, in order, before the transcript state is next observed or another message sent."""
        self._pending.append(fn)

    def flush(self):
        pend, self._pending = self._pending, []
        for fn in pend:
            self.send_bytes(fn())

    def _pop(self, field):
        """Verifier: the next message, a field array (integer dtype, canonical entries in [0, P)) or bytes;
        a missing or ill-typed message rejects the proof (a value read as x + P would make it malleable)."""
        if self.pos >= len(self.msgs):
            raise ValueError("proof: a message is missing")
        m = self.msgs[self.pos]
        self.pos += 1
        if field:
            if not (isinstance(m, np.ndarray) and m.dtype.kind in "iu"):
                raise ValueError("proof: a field-array message expected")
            if m.size and (int(m.min()) < 0 or int(m.max()) >= P):
                raise ValueError("proof: a field element outside [0, P)")
        elif not isinstance(m, (bytes, bytearray)):
            raise ValueError("proof: a byte message expected")
        return m

    def end_verify(self):
        """Verifier, after the last read: no unread message and no fork the verifier did not replay
        (in every fork as well), so a proof has exactly one accepted encoding."""
        if self.pos != len(self.msgs):
            raise ValueError(f"proof: {len(self.msgs) - self.pos} unread messages")
        extra = set(self.fork_proofs) - set(self.forks)
        if extra:
            raise ValueError(f"proof: unknown forks {sorted(extra)}")
        for c in self.forks.values():
            c.end_verify()

    def send(self, arr):
        """Prover: record + absorb a field array.  Verifier: pop + absorb."""
        if self._pending:
            self.flush()
        if self.dev is not None:
            from .lazy import to_dev, Lz
            d = to_dev(arr)
            self.dev.send(d.contiguous())
            if torch.is_tensor(arr):
                return Lz(d)
            return arr if isinstance(arr, Lz) else np.asarray(arr, dtype=np.int64) % P
        if self.verifier:
            arr = self._pop(True)
        else:
            arr = np.asarray(arr, dtype=np.int64) % P
            self.msgs.append(arr)
        self.sent_bytes += 4 * arr.size
        self.absorb_ext(arr)
        return arr

    def record(self, arr=None):
        """A field-array message that is part of the proof but not absorbed: for the final query
        openings, after the last challenge (absorbing them would bind nothing, and a recursive
        verifier would hash the whole opening data a second time)."""
        assert self._pending == [] and self.dev is None
        if self.verifier:
            return self._pop(True)
        arr = np.asarray(arr, dtype=np.int64) % P
        self.msgs.append(arr)
        self.sent_bytes += 4 * arr.size
        return arr

    def record_bytes(self, b=None):
        """A byte message recorded without absorbing (see record)."""
        assert self._pending == [] and self.dev is None
        if self.verifier:
            return self._pop(False)
        self.msgs.append(b)
        self.sent_bytes += len(b)
        return b

    def send_bytes(self, b=None):
        if self._pending:
            self.flush()
        if self.dev is not None:
            self.dev.send_bytes(b)
            return b
        if self.verifier:
            b = self._pop(False)
        else:
            self.msgs.append(b)
        self.sent_bytes += len(b)
        self.absorb(b)
        return b

    # GPU-resident transcript segments (prover): the state moves to the device,
    # device kernels absorb/squeeze, and the sent messages are recorded afterwards.
    def to_device(self):
        from .kern import h2d
        assert self.p2 == TR_P2, "the device kernels run the process's transcript hash"
        return h2d(self.h.st)

    def from_device(self, st, msgs):
        """st: device state (after .cpu() sync); msgs: list of int64 arrays sent on the device."""
        self.h.st[:] = st.cpu().numpy()
        for m in msgs:
            self.msgs.append(m)
            self.sent_bytes += len(m) if isinstance(m, (bytes, bytearray)) else 4 * m.size

    def absorb(self, data: bytes):
        if self.dev is not None:
            if self._pending:
                self.flush()
            self.dev.absorb(data)
            self.n_absorbed += len(data)
            return
        if self.p2:
            self.h.absorb(data)
        else:
            self.h.update(len(data).to_bytes(8, "little"))
            self.h.update(data)
        self.n_absorbed += len(data)

    def absorb_ext(self, a):
        """a: numpy/torch array of field values (any shape)."""
        if torch.is_tensor(a):
            a = a.detach().cpu().numpy()
        a = np.asarray(a, dtype=np.int64) % P
        self.absorb(a.astype("<u4").tobytes())

    def _squeeze(self, nbytes):
        out = self.h.copy().digest(length=nbytes)
        self.h.update(b"squeeze")
        self.h.update(out[:32])
        return out

    def challenge_base(self, k=1):
        if self.dev is not None:
            from .lazy import Lz
            if self._pending:
                self.flush()
            return Lz(self.dev.challenge(None, D=k))
        if self.p2:
            return self.h.challenge(k)
        buf = self._squeeze(4 * chal_words(k))
        w = np.frombuffer(buf, dtype="<u4").astype(np.int64) & 0x7FFFFFFF
        vals = [int(v) for v in w if v < P]
        if len(vals) < k:
            raise ValueError("transcript: challenge shortfall (prove again with another salt)")
        return np.array(vals[:k], dtype=np.int64)

    def challenge(self, k=None, D=None):
        """One ext element (D,) or k of them (D, k); D defaults to the transcript's."""
        D = self.D if D is None else D
        if self.dev is not None:
            from .lazy import Lz
            if self._pending:
                self.flush()
            from .lazy import KEYS, rows_lz
            if k is None:
                x = self.dev.challenge(None, D=D)
                return Lz(x, keys=KEYS.get(x))
            return rows_lz(self.dev.challenge(k, D=D))
        if k is None:
            return self.challenge_base(D)
        return self.challenge_base(D * k).reshape(k, D).T.copy()

    def challenge_bits(self, nbits, k):
        if self.p2:
            return self.h.bits(nbits, k)
        buf = self._squeeze(8 * k)
        w = np.frombuffer(buf, dtype="<u8")
        return (w & np.uint64((1 << nbits) - 1)).astype(np.int64)

    def grind_bytes(self, bits):
        """Proof of work on the GPU: the smallest nonce with H(state || nonce) < 2^(64-bits), sent
        (and absorbed) as 8 bytes."""
        if self.p2:
            from . import devtr
            nonce = devtr.p2_grind(self.h.st, bits) if bits else 0
            assert self.h.copy().grind_ok(nonce, bits)
            self.send_bytes(int(nonce).to_bytes(8, "little"))
            return nonce
        from .gpu import module
        base = self.h.copy().digest()
        bt = torch.from_numpy(np.frombuffer(base, dtype="<i4").copy()).cuda()
        nonce = int(module(self.D).grind(bt, bits)) if bits else 0
        assert self.check_grind(base, nonce, bits)
        self.send_bytes(int(nonce).to_bytes(8, "little"))
        return nonce

    def verify_grind_bytes(self, bits):
        # the nonce is exactly 8 bytes, as grind_bytes sends it: a longer message (zero or arbitrary high bytes)
        # would pass the work check but absorb differently, a free re-draw of the challenges after it (the
        # recursion's layers fix the nonce's encoding length, p2rec)
        if self.p2:
            st = self.h.copy()
            b = self.send_bytes(None)
            return isinstance(b, (bytes, bytearray)) and len(b) == 8 and st.grind_ok(int.from_bytes(b, "little"), bits)
        base = self.h.copy().digest()
        b = self.send_bytes(None)
        return isinstance(b, (bytes, bytearray)) and len(b) == 8 and self.check_grind(base, int.from_bytes(b, "little"), bits)

    @staticmethod
    def check_grind(base_digest, nonce, bits):
        d = blake3.blake3(base_digest + int(nonce).to_bytes(8, "little")).digest(length=8)
        return int.from_bytes(d, "little") < (1 << (64 - bits))


def state_digest(h, p2=None):
    """Transcript.state_digest of a hash state h (p2: a Poseidon2 state; default the process's hash)."""
    if (TR_P2 if p2 is None else p2):
        return h.copy().challenge(8).astype("<u4").tobytes()
    return h.copy().digest()


def fork_from(seed, label, D, msgs=None, hash=None):
    """The work-unit transcript fork 'label' of a transcript whose state digest is seed (with Poseidon2
    the seed is the fork's second message, after its public label)."""
    if (TR_P2 if hash is None else hash == "poseidon2"):
        t = Transcript(b"fork|" + label + b"|", D, msgs=msgs, hash=hash)
        t.absorb(seed)
        return t
    return Transcript(b"fork|" + label + b"|" + seed, D, msgs=msgs, hash=hash)


class ForkResult:
    """A prover fork run in another process: its messages (nested proof dict) and final digest,
    enough for Transcript.join and Transcript.proof."""

    def __init__(self, proof, digest, nbytes):
        self._proof, self._digest, self.nbytes = proof, digest, nbytes

    @staticmethod
    def of(tr):
        tr.flush()
        return ForkResult(tr.proof(), tr.state_digest(), tr.total_bytes())

    def state_digest(self):
        return self._digest

    def proof(self):
        return self._proof

    def total_bytes(self):
        return self.nbytes



_LAYER_PREFIX = re.compile(rb"(^|\|)\d+\.")


def chal_words(k):
    """31-bit words squeezed for k base challenges (one squeeze, values >= p rejected): the slack makes
    a shortfall (fewer than k values below p) at most about 2^-44 likely for every k, so the draw has a
    fixed shape (the recursive verifier needs one); on a shortfall the verifier rejects and the prover
    starts again with another salt."""
    return k + 8 + (k + 15) // 16


def label_name(name):
    """A domain / group name as absorbed in the transcript: without its layer prefixes ("12.mo" ->
    "mo", "3.oproj|3.rqo" -> "oproj|rqo"); the layer index is absorbed once per layer instead
    (llm.Proto.prove_layer), so a layer's transcript labels do not depend on the layer."""
    b = name.encode() if isinstance(name, str) else bytes(name)
    return _LAYER_PREFIX.sub(rb"\1", b)

