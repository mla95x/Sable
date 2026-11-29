"""Layer 1's statement-dependent columns as functions of the statement, for checking them inside layer 2
with the statement private (a Poseidon2 main proof's layer 1: zk/recur/p2chip.py, algchip.py).

The statement of a main proof is its transcript label (the encoded main statement: policy, C_W, h_circ,
the token hashes, nonce, salt) and its arrays (the prompt tokens x, the targets y).  Layer 1 reads it in
three places:
  p2pub.v        the label's elements (zk/recur/p2rec.py encode) at fixed rows (cid, mult: fixed)
  algsrc*.sv_j   bit b of array[key][r] at fixed (row, limb) positions
  algsel         the block sums (alg.block_sums): a chain over the rows of an array sorted by block
                 (array >> cb) and one pick per block, whose wiring follows the sort: per call, the
                 sacc rows' coefficient (keep_i) and operand (the perm_i-th list node), and the
                 spick rows of non-empty blocks (operand: the chain at the block's last row)

Layer 1's public input is the statement itself (public(): the label's elements and the arrays), and its
transcript draws two challenges right after it: the digest, which a client recomputes from its statement
(digest()).  The prover then sends, per block-sum call, the sorted order as hints (absorbed), two more
challenges are drawn (zk/recur/layer.py prove / verify), and aux() are further hints that follow
unabsorbed.  check() is layer 2's recorded side: from layer 1's public input (private in layer 2) and the
hints it proves the sort of every call (a permutation argument on (index, block, operand) tuples whose
challenges are the second pair, drawn after the order; ordered blocks and stable ties by range checks) and
evaluates every deferred claim on these columns; layer 2 then publishes only the digest."""
import numpy as np
from ..field import P
from . import p2rec as R

def label_elems(label):
    return np.array(R.encode(R.PREFIX + bytes(label)), dtype=np.int64)


def public(label, st, keys):
    """Layer 1's public input (m, 4): the label's elements and the statement arrays in keys order, zero
    padded (a client builds it from its statement)."""
    parts = [label_elems(label)] + [np.asarray(st[k], dtype=np.int64) for k in keys]
    flat = np.concatenate(parts) % P
    return np.concatenate([flat, np.zeros(-len(flat) % 4, np.int64)]).reshape(-1, 4)


def digest(X, label=b"layer1"):
    """The digest of layer 1's public input X (public()): what layer 2 publishes, (2, 4)."""
    import zk.transcript as T
    tr = T.Transcript(label, 4)
    tr.send(np.asarray(X, dtype=np.int64).reshape(-1, 4))
    return np.ascontiguousarray(tr.challenge(2).T)


def _bits(v, w):
    v = np.asarray(v, dtype=np.int64)
    return (v[:, None] >> np.arange(w)[None, :]) & 1


class StatementMap:
    def __init__(self, ap, plan, label_len, sel_n=None, src_rl=None, nseq=1):
        """ap, plan: layer 1's algebra and Poseidon2 plans; label_len: the label's length in bytes (fixed per
        shape); src_rl: algsrc's chunk size log (zk/recur/big.py split), None if not split; nseq: the
        sequences of the batch (llm.statement's Poseidon2 layout: head | commitments | n_c | salt | 1 byte)."""
        from .alg import _SRC
        g = ap.g
        self.keys = list(g.ops.strkeys)
        self.n_enc = len(R.encode(R.PREFIX + bytes(label_len)))
        ids = plan.of_kind(R.PUB)
        self.pub_idx = R.payload(ids).astype(np.int64)
        self.pub_cid = np.asarray(plan.cid(ids), dtype=np.int64)
        self.pub_mult = np.asarray(plan.mult(ids), dtype=np.int64)
        # statement bits: (row, limb, key, r, bit)
        L = ap.src_lim
        m = L[:, :, 0] == _SRC["s"]
        rows, limbs = np.nonzero(m)
        self.src = np.stack([rows, limbs, L[rows, limbs, 1], L[rows, limbs, 2] // 32, L[rows, limbs, 2] % 32], 1)
        self.src_rl = src_rl
        # block-sum calls
        rep = ap.rep
        calls, row = {}, 0
        fixed = {c: [] for c in ("n", "h", "na", "ra", "alpha", "nb", "rb", "mult")}
        for n, kind, prev, lid, i, skey in ap.sel:
            H = ap.D[n] // 4
            rs = list(range(row, row + H))
            row += H
            if kind == "sacc":
                c = calls.setdefault(lid, dict(lid=lid, skey=skey, sacc={}, spick={}))
                c["sacc"][i] = (rs, n)
            else:
                c = calls[lid - 1]
                assert c["skey"] == skey
                c["spick"][i] = rs
            for h, r in enumerate(rs):
                fixed["n"].append((r, n))
                fixed["h"].append((r, h))
                fixed["na"].append((r, max(prev, 0)))
                fixed["ra"].append((r, int(prev >= 0)))
                fixed["mult"].append((r, int(ap.reads[n, h])))
                if kind == "sacc":
                    fixed["rb"].append((r, 1))
        self.sel_rows = row
        self.sel_fixed = {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in fixed.items()}
        self.calls = []
        for lid, c in sorted(calls.items()):
            key, cb, Kv = c["skey"]
            Rn = len(g.lists[lid])
            assert sorted(c["sacc"]) == list(range(Rn)) and sorted(c["spick"]) == list(range(Kv))
            sp = [c["spick"][k] for k in range(Kv)]
            H = len(sp[0])
            base = sp[0][0]
            assert all(r == base + H * k + h for k in range(Kv) for h, r in enumerate(sp[k])), "spick rows"
            accs = g.lists[lid + 1]
            self.calls.append(dict(key=key, cb=cb, Kv=Kv, R=Rn, H=H, base=base,
                                   rep_list=np.array([rep[x] for x in g.lists[lid]], dtype=np.int64),
                                   rep_acc=np.array([rep[x] for x in accs], dtype=np.int64),
                                   sacc_rows=[c["sacc"][i][0] for i in range(Rn)],
                                   sacc_node=np.array([c["sacc"][i][1] for i in range(Rn)], dtype=np.int64)))
        self.sel_n = sel_n
        self.st_len = {k: len(g.rt.statement[k]) for k in self.keys}
        self.nseq = nseq
        self.head_words = (len(R.PREFIX) + label_len - 32 * nseq - 65) // 4      # words of PREFIX + head
        # bits per key: every bit layer 1 reads, and the block index of every call
        self.width = {}
        for k in self.keys:
            ki = self.keys.index(k)
            w = int(self.src[self.src[:, 2] == ki, 4].max()) + 1 if (self.src[:, 2] == ki).any() else 1
            for c in self.calls:
                if c["key"] == k:
                    w = max(w, c["cb"] + max(1, (c["Kv"] - 1).bit_length()))
            self.width[k] = w
        # every statement array is tokens (prompt x, targets y): each entry below the vocabulary, checked in-circuit
        # (V - 1 - t has width bits) where the bit decomposition alone does not imply it (2^width > V).  Layer 1
        # reads only the bits it uses and the block index; a sequence of another client, chosen by the server,
        # could otherwise carry a block >= Kv (its pick rows then land in another call's) or a target in the
        # last block's padding (2026-11-22 audit)
        self.vocab = getattr(ap, "vocab", None)
        if self.vocab is None:                  # a record without the vocabulary (old code): the bound would be dropped
            raise ValueError("stmtmap: layer 1's record carries no vocabulary size: re-record")
        assert max(self.width.values()) < 30 and (1 << max(self.width.values())) + self.vocab < P, "no-wrap"
        assert sel_n is None or sel_n <= 30, sel_n
        self.rng_keys = [k for k in self.keys if self.vocab is not None and (1 << self.width[k]) > self.vocab]

    # ------------------------------------------------------------------ native
    @staticmethod
    def order(blk, Kv):
        perm = np.argsort(blk, kind="stable")
        sb = blk[perm]
        keep = np.concatenate([[0], (sb[1:] == sb[:-1]).astype(np.int64)])
        end = np.concatenate([1 - keep[1:], [1]]) if len(sb) else np.zeros(0, np.int64)
        return perm, sb, keep, end

    def columns(self, label, st, sizes):
        """The statement columns natively: {(domain, column): data} like layer.statement_cols; sizes:
        {domain base name: 2^n of the unsplit domain}."""
        enc = label_elems(label)
        out = {}
        N = sizes["p2pub"]
        v = np.zeros(N, np.int64)
        v[:len(self.pub_idx)] = enc[self.pub_idx]
        c = np.zeros(N, np.int64)
        c[:len(self.pub_cid)] = self.pub_cid
        mu = np.zeros(N, np.int64)
        mu[:len(self.pub_mult)] = self.pub_mult
        out[("p2pub", "v")], out[("p2pub", "cid")], out[("p2pub", "mult")] = v, c % P, mu % P
        sv = np.zeros((sizes["algsrc"], 4), np.int64)
        arr = [np.asarray(st[k], dtype=np.int64) for k in self.keys]
        for row, limb, ki, r, b in self.src:
            sv[row, limb] = (arr[ki][r] >> b) & 1
        for j in range(4):
            out[("algsrc", f"sv{j}")] = sv[:, j]
        N = sizes["algsel"]
        cols = {k: np.zeros(N, np.int64) for k in self.sel_fixed}
        for k, a in self.sel_fixed.items():
            np.add.at(cols[k], a[:, 0], a[:, 1])
        for c in self.calls:
            blk = np.asarray(st[c["key"]], dtype=np.int64) >> c["cb"]
            perm, sb, keep, end = self.order(blk, c["Kv"])
            for i in range(c["R"]):
                for r in c["sacc_rows"][i]:
                    cols["alpha"][r] += keep[i]
                    cols["nb"][r] += c["rep_list"][perm[i]]
                    cols["mult"][r] += end[i]
                if end[i]:
                    for h in range(c["H"]):
                        r = c["base"] + c["H"] * sb[i] + h
                        cols["nb"][r] += c["rep_acc"][i]
                        cols["rb"][r] += 1
        for k, a in cols.items():
            out[("algsel", k)] = a % P
        return out

    def support(self):
        """The declaration of layer 1's statement columns for its setup-time writer and fan-out check
        (zk/recur/writers.py, layer.setup(stmt=...)): per (domain, column) of columns(), the rows the statement fills
        and their value set (None: any; (0, 1): Boolean), every other row holding the same value for every statement
        (docs/spec-2026-11-29-k8-qwen.md section 4; port of origin/glm53-zk's, without F3's high parts).
        tests/test_k8_qwen.py compares it with columns() over random statements."""
        from .writers import Support
        out = {("p2pub", "v"): Support(np.arange(len(self.pub_idx))), ("p2pub", "cid"): Support(),
               ("p2pub", "mult"): Support()}
        for j in range(4):
            out[("algsrc", f"sv{j}")] = Support(self.src[self.src[:, 1] == j, 0], (0, 1))
        sacc = [r for c in self.calls for rs in c["sacc_rows"] for r in rs]
        pick = [c["base"] + c["H"] * k + h for c in self.calls for k in range(c["Kv"]) for h in range(c["H"])]
        for k in self.sel_fixed:
            out[("algsel", k)] = Support()
        out[("algsel", "alpha")] = Support(sacc, (0, 1))       # keep_i: one list element per sacc row
        out[("algsel", "mult")] = Support(sacc)                # reads + the block end
        out[("algsel", "nb")] = Support(sacc + pick)           # the sorted list's node; a pick row's block end node
        out[("algsel", "rb")] = Support(pick, (0, 1))           # sacc rows: 1 (fixed); a pick row: its block is non-empty
        return out

    def public(self, label, st):
        """Layer 1's public input (m, 4): public(label, st, self.keys)."""
        return public(label, st, self.keys)

    def offsets(self):
        o, out = self.n_enc, {}
        for k in self.keys:
            out[k] = o
            o += self.st_len[k]
        return out

    def aux(self, label, st):
        """(H, A) for layer.prove: H (absorbed after the digest) per call (perm, sorted blocks, operand
        nodes) of its sort; A (unabsorbed, after the permutation challenges) the bits of every array, per
        call the inverses of the block steps, the bits of the steps, of the stable ties and of the pick
        rows."""
        arr = {k: np.asarray(st[k], dtype=np.int64) for k in self.keys}
        H = []
        for c in self.calls:
            perm, sb, _, _ = self.order(arr[c["key"]] >> c["cb"], c["Kv"])
            H.append(np.concatenate([perm, sb, c["rep_list"][perm]]))
        H = np.concatenate(H) % P if H else np.zeros(0, np.int64)
        H = np.concatenate([H, np.zeros(-len(H) % 4 or (4 if not len(H) else 0), np.int64)]).reshape(-1, 4)
        out = [_bits(arr[k], self.width[k]).reshape(-1) for k in self.keys]
        for c in self.calls:
            perm, sb, keep, _ = self.order(arr[c["key"]] >> c["cb"], c["Kv"])
            d = np.diff(sb)
            inv = np.array([pow(int(x), P - 2, P) if x else 0 for x in d % P], dtype=np.int64)
            kb, rb = max(1, (c["Kv"] - 1).bit_length()), max(1, (c["R"] - 1).bit_length())
            tie = keep[1:] * (np.diff(perm) - 1)
            rows = c["base"] + c["H"] * sb[:, None] + np.arange(c["H"])[None, :]
            out += [inv, _bits(d, kb).reshape(-1), _bits(tie, rb).reshape(-1), _bits(rows.reshape(-1), self.sel_n).reshape(-1)]
        for k in self.rng_keys:                 # V - 1 - t (a token >= V has no such bits: its proof fails)
            out.append(_bits(self.vocab - 1 - arr[k], self.width[k]).reshape(-1))
        return H, np.concatenate(out)

    # ------------------------------------------------------------------ in-circuit (recorded) check
    def check(self, F, X, aux, deferred, dg):
        """Recorded in layer 2 (alg tracing on): X layer 1's public input (public()), aux (H, challenges,
        A) as layer.verify returns it (aux()), deferred [((domain, column), pt, value)], dg the digest.
        Raises ValueError."""
        from .alg import msg_base
        from .layer import _rows_mle
        Hs, ch, A = aux
        one = F.one
        nst = {k: self.st_len[k] for k in self.keys}
        off = self.offsets()
        gam, dl = F.c(ch[:, 0]), F.c(ch[:, 1])
        ep = F.mul(dl, dl)

        def b(a, k):
            return msg_base(a, k)

        def zero(x, what):
            if x != F.zero:
                raise ValueError(f"statement: {what}")

        def bitsum(o, w, what):
            """sum_j 2^j bit_j of the w bits of A at offset o (each asserted boolean)."""
            acc = F.zero
            for j in range(w - 1, -1, -1):
                bt = b(A, o + j)
                zero(F.mul(bt, F.sub(bt, one)), what)
                acc = F.add(F.add(acc, acc), bt)
            return acc
        bitoff, o = {}, 0
        for k in self.keys:
            w = self.width[k]
            bitoff[k] = o
            for r in range(nst[k]):
                zero(F.sub(bitsum(o + r * w, w, "bits"), b(X, off[k] + r)), "bit decomposition")
            o += nst[k] * w
        # block-sum calls
        sel, so = {}, 0
        for ci, c in enumerate(self.calls):
            Rn, Kv, w, cb = c["R"], c["Kv"], self.width[c["key"]], c["cb"]
            bo = bitoff[c["key"]]
            blk = []
            for r in range(Rn):
                acc = F.zero
                for j in range(w - 1, cb - 1, -1):
                    acc = F.add(F.add(acc, acc), b(A, bo + r * w + j))
                blk.append(acc)
            perm = [b(Hs, so + i) for i in range(Rn)]
            sb = [b(Hs, so + Rn + i) for i in range(Rn)]
            u = [b(Hs, so + 2 * Rn + i) for i in range(Rn)]
            so += 3 * Rn
            lhs = rhs = one
            for i in range(Rn):
                lhs = F.mul(lhs, F.sub(gam, F.add(F.add(perm[i], F.mul(dl, sb[i])), F.mul(ep, u[i]))))
                t = F.add(F.add(F.base(i), F.mul(dl, blk[i])), F.smul(ep, int(c["rep_list"][i])))
                rhs = F.mul(rhs, F.sub(gam, t))
            zero(F.sub(lhs, rhs), "sort permutation")
            kb, rb = max(1, (Kv - 1).bit_length()), max(1, (Rn - 1).bit_length())
            nb_ = self.sel_n
            o_d, o_t, o_r = o + Rn - 1, o + (Rn - 1) * (1 + kb), o + (Rn - 1) * (1 + kb + rb)
            hi = o
            keep = [F.zero]
            for i in range(1, Rn):
                d = F.sub(sb[i], sb[i - 1])
                zero(F.sub(bitsum(o_d + (i - 1) * kb, kb, "order"), d), "blocks in order")
                kp = F.sub(one, F.mul(d, b(A, hi + i - 1)))
                zero(F.mul(d, kp), "keep")
                keep.append(kp)
                tie = F.mul(kp, F.sub(F.sub(perm[i], perm[i - 1]), one))
                zero(F.sub(bitsum(o_t + (i - 1) * rb, rb, "ties"), tie), "stable ties")
            # no range check of the blocks against Kv: they are the statement's (the permutation argument),
            # and the digest binds the statement, whose tokens are below the vocabulary
            end = [F.sub(one, keep[i + 1]) for i in range(Rn - 1)] + [one]
            prow = []
            for i in range(Rn):
                rws = []
                for h in range(c["H"]):
                    ro = o_r + (i * c["H"] + h) * nb_
                    bs = [b(A, ro + j) for j in range(nb_)]
                    acc = F.zero
                    for bt in reversed(bs):
                        zero(F.mul(bt, F.sub(bt, one)), "row bits")
                        acc = F.add(F.add(acc, acc), bt)
                    zero(F.sub(acc, F.add(F.base(c["base"] + h), F.smul(sb[i], c["H"]))), "pick row")
                    rws.append(bs)
                prow.append(rws)
            sel[id(c)] = (keep, end, u, prow)
            o = o_r + Rn * c["H"] * nb_
        # every token below the vocabulary (see __init__)
        for k in self.rng_keys:
            w = self.width[k]
            for r in range(nst[k]):
                zero(F.sub(bitsum(o + r * w, w, "range bits"), F.sub(F.base(self.vocab - 1), b(X, off[k] + r))),
                     "token beyond the vocabulary")
            o += nst[k] * w
        # the head's C_W and h_circ: constants of this circuit (the recorded statement's), so the head a client checks
        # names the model whose weights layer 1 pins (docs/spec-2026-11-23-head-binding.md; audit C10)
        self._head_pins(F, X, b, zero)
        self._pad_zero(F, X, b, zero, self.n_enc + sum(nst.values()))
        # the deferred claims
        enc_v = [b(X, int(i)) for i in self.pub_idx]
        for (dname, cname), pt, v in deferred:
            base = dname.split("#")[0]
            chunk = int(dname.split("#")[1]) if "#" in dname else 0
            n = pt.shape[1]
            if base == "p2pub":
                if cname == "v":
                    val = _rows_mle(F, pt, list(range(len(enc_v))), enc_v)
                else:
                    data = self.pub_cid if cname == "cid" else self.pub_mult
                    val = _rows_mle(F, pt, list(range(len(data))), [F.base(int(x)) for x in data], scalar=True)
            elif base == "algsrc":
                j = int(cname[2:])
                s = self.src[self.src[:, 1] == j]
                lo = chunk << n if "#" in dname else 0
                s = s[(s[:, 0] >= lo) & (s[:, 0] < lo + (1 << n))]
                vals = [b(A, bitoff[self.keys[ki]] + r * self.width[self.keys[ki]] + bb) for _, _, ki, r, bb in s.tolist()]
                val = _rows_mle(F, pt, (s[:, 0] - lo).tolist(), vals)
            elif base == "algsel":
                assert "#" not in dname, "algsel is one domain"
                fx = self.sel_fixed.get(cname)
                val = F.zero
                if fx is not None and len(fx):
                    agg = {}
                    for r, x in fx.tolist():
                        agg[r] = (agg.get(r, 0) + x) % P
                    rows = sorted(r for r, x in agg.items() if x)
                    val = _rows_mle(F, pt, rows, [F.base(agg[r]) for r in rows], scalar=True)
                val = F.add(val, self._sel_private(F, pt, cname, sel))
            else:
                raise ValueError(f"statement: unknown column {dname}.{cname}")
            if F.c(v) != val:
                raise ValueError(f"statement: claim on {dname}.{cname}")
        return self._commits(F, X, off)

    def _pad_zero(self, F, X, b, zero, n_st):
        """X's zero padding (public(): the statement's n_st elements fill X up to a multiple of 4) asserted zero: layer 2
        publishes commitments of the head and of the sequences only, so without this the padding elements were free
        values of layer 1's public input (found by the coverage check, PC.coverage, 2026-11-27)."""
        for e in range(n_st, int(np.asarray(X).size)):
            zero(b(X, e), "public input padding")

    def _head_pins(self, F, X, b, zero):
        """Assert the label halves holding C_W and h_circ (64 bytes after the policy) equal the recorded values."""
        Xf = np.asarray(X).reshape(-1)
        hb = b"".join(int(Xf[1 + 2 * w]).to_bytes(2, "little") + int(Xf[2 + 2 * w]).to_bytes(2, "little")
                      for w in range(self.head_words))
        lp = len(R.PREFIX)
        if hb[lp:lp + 2] != b"Q|":
            raise ValueError("statement: the label does not start with a Poseidon2 head")
        s = lp + 6 + int.from_bytes(hb[lp + 2:lp + 6], "little")
        if s + 64 > len(hb):
            raise ValueError("statement: the head is shorter than its policy says")
        for hp in range(s // 2, (s + 64 + 1) // 2):      # half hp holds bytes 2 hp, 2 hp + 1: element 1 + hp
            e = 1 + hp
            zero(F.sub(b(X, e), F.base(int(Xf[e]) % P)), "head C_W / h_circ")

    def _commits(self, F, X, off):
        """The statement's commitments from its elements in X (side sponges, p2rec.side_digest): the head's
        (llm.global_commit) and each sequence's (llm.seq_commit), the latter checked against the label's
        halves; returns the values to publish, 2 Fq per commitment (head first)."""
        from .alg import msg_base
        from .p2rec import side_digest
        from .. import llm
        hw = self.head_words
        gd = side_digest(X, np.arange(1, 1 + 2 * hw), 8, llm.GLOBAL_TAG)
        out = [F.c(gd[0:4]), F.c(gd[4:8])]
        nx, ny = self.st_len["x"] // self.nseq, self.st_len["y"] // self.nseq
        for q in range(self.nseq):
            idx = np.concatenate([off["x"] + q * nx + np.arange(nx), off["y"] + q * ny + np.arange(ny)])
            cb = side_digest(X, idx, 8, llm.SEQ_TAG)
            for h in range(2):                       # 4 elements as one Fq: the label's words on the basis
                lab = F.zero
                for e in range(4):
                    w = hw + 8 * q + 4 * h + e
                    v = F.add(msg_base(X, 1 + 2 * w), F.smul(msg_base(X, 2 + 2 * w), 1 << 16))
                    lab = F.add(lab, F.mul(F.c(np.eye(4, dtype=np.int64)[:, e]), v))
                if F.sub(F.c(cb[4 * h:4 * h + 4]), lab) != F.zero:
                    raise ValueError(f"statement: commitment of sequence {q}")
            out += [F.c(cb[0:4]), F.c(cb[4:8])]
        return out

    def _sel_private(self, F, pt, cname, sel):
        from .layer import _rows_mle
        if cname not in ("alpha", "nb", "rb", "mult"):
            return F.zero
        n = pt.shape[1]
        r = [F.c(np.ascontiguousarray(pt[:, j])) for j in range(n)]
        nr = [F.sub(F.one, x) for x in r]
        acc = F.zero
        for c in self.calls:
            keep, end, u, prow = sel[id(c)]
            rows, vals = [], []
            for i in range(c["R"]):
                for row in c["sacc_rows"][i]:
                    if cname == "alpha":
                        rows.append(row), vals.append(keep[i])
                    elif cname == "nb":
                        rows.append(row), vals.append(u[i])
                    elif cname == "mult":
                        rows.append(row), vals.append(end[i])
            if rows:
                acc = F.add(acc, _rows_mle(F, pt, rows, vals))
            if cname in ("nb", "rb"):
                for i in range(c["R"]):
                    for bs in prow[i]:
                        e = F.one
                        for j in range(n):
                            # bit j of the private row: bt r_j + (1 - bt)(1 - r_j)
                            e = F.mul(e, F.add(nr[j], F.mul(bs[j], F.sub(r[j], nr[j]))))
                        w = end[i] if cname == "rb" else F.smul(end[i], int(c["rep_acc"][i]))
                        acc = F.add(acc, F.mul(e, w))
        return acc
