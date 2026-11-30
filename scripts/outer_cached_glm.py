"""The outer layers at full model scale (ZK_HASH=poseidon2): layer 1 of a saved main proof from a cached
structure (scripts/layer1_cached_glm.py), then layers 2 .. K, each proving the previous layer's verifier, and
the final verifier (the last layer and the deferred statement claims).

  ZK_HASH=poseidon2 python -m scripts.outer_cached_glm PREFIX CACHE OUT [K] [zk]

OUT: a directory for the layer proofs and keys (layer<k>.proof, keys.pkl).  zk: layer K is the
zero-knowledge layer (zk/recur/zkl.py), proving layer K - 1's verifier.

ZK_OUTPREP=DIR: per-shape preparation of the outer layers.  The first proof of a shape records each outer
layer's verifier and saves its structure to DIR (outer.prepare); later proofs of the shape fill the saved
structure with their own messages and public input (outer.fill) instead of recording.
ZK_OUTGPU=1 (default: ZK_L1GPU): the outer layers' builds from their preparation on the GPU, as layer 1's (node
values on the device, lazy algebra columns, domains assembled from a per-shape skeleton DIR/<layer>.prep.skel,
captured by the first proof)."""
import gc
import os
import pickle
import sys
import threading
import time
import numpy as np
import torch
from zk import kern, proofio
from zk.field import P
import zk.transcript as T
from zk.transcript import Transcript
from zk.recur_glm import big, layer, outer, zkl, cachefile, zkkey, codeid
from zk.recur_glm import stmtmap as SM
from zk import llm
from zk.mhash import TR_P2
from scripts.layer1_cached_glm import load_proof, log, peak, _mem_watch, AlgData, Stmt  # noqa: F401 (unpickling)


RANKS1 = int(os.environ.get("ZK_L1RANKS", "1"))   # layer 1 proved by this many ranks (layer.prove ranks)


def _flat(msgs, order):
    """A layer's messages for the next layer's witness: a proof with forks flattened in the recorded order."""
    if isinstance(msgs, dict):
        from zk.recur_glm.p2rec import flatten
        return flatten(msgs, order)
    return msgs


VK_DIGEST = [None]          # the writer-check digest of the last key _setup returned (made or kept)


def _setup(doms, vkp=None, ranks=1, stmt=None):
    """layer.setup(doms), the verification key: per shape (the caps of the fixed columns), so kept in vkp (the
    layer's preparation) once computed.  ZK_VKCHECK=1: recompute it and check it against the kept one.  stmt: the
    statement columns' declaration for the writer check (layer 1: the statement map's; outer layers: their spec).
    A kept key records the digest of the writer check's summary (writers.digest) made with it; a kept key without
    one is refused, so no kept key skips the check (docs/zk/setup-checks.md)."""
    from zk.recur_glm import writers
    if vkp and os.path.exists(vkp):
        kept = pickle.load(open(vkp, "rb"))
        cid, vk = kept[0], kept[1]
        codeid.check(cid, f"the kept verification key {vkp}")
        if len(kept) < 3 or not kept[2]:
            raise RuntimeError(f"the kept verification key {vkp} records no writer check (setup checks): remove it and remake")
        if os.environ.get("ZK_VKCHECK", "0") != "0":
            if pickle.dumps(layer.setup(doms, ranks=ranks, stmt=stmt)) != pickle.dumps(vk):   # raised: python -O drops asserts
                raise RuntimeError(f"kept verification key {vkp} differs")
            if writers.LAST[1] != kept[2]:
                raise RuntimeError(f"kept verification key {vkp}: another writer-check summary")
            log(f"  [vk] {vkp}: recomputed, equal")
        VK_DIGEST[0] = kept[2]
        return vk, "kept"
    vk = layer.setup(doms, ranks=ranks, stmt=stmt)
    if not writers.LAST[1]:                         # set by this setup's check only
        raise RuntimeError("layer.setup made a key without the writer check")
    VK_DIGEST[0] = writers.LAST[1]
    if vkp and os.path.isdir(os.path.dirname(vkp)):
        with open(vkp + ".tmp", "wb") as fh:
            pickle.dump((codeid.code_id(), vk, writers.LAST[1]), fh, protocol=5)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(vkp + ".tmp", vkp)
    return vk, "computed"


def _prove(doms, X, lab, k, aux=None, vkp=None, ranks=1, stmt=None):
    """(verification key, the proof: its messages, or with ranks > 1 its proof() dict with the ranks' forks)."""
    with kern.fast_long():
        t0 = time.time()
        vk, how = _setup(doms, vkp, ranks, stmt)
        torch.cuda.synchronize()
        log(f"layer {k}: setup ({how}) {time.time() - t0:.1f}s")
        t0 = time.time()
        tr = Transcript(lab, 4)
        if ranks > 1 and os.environ.get("ZK_L1DIST", "0") != "0":   # the ranks in processes, one card each
            from zk.recur_glm import layerdist
            layerdist.prove(tr, doms, pub=X, aux=aux, ranks=ranks, log=log)
        else:
            layer.prove(tr, doms, pub=X, aux=aux, ranks=ranks)
        torch.cuda.synchronize()
        log(f"layer {k}: prove {time.time() - t0:.0f}s, proof {tr.total_bytes() / 2**20:.2f} MiB ({len(tr.msgs):,} messages"
            f"{f', {ranks} rank forks' if ranks > 1 else ''})")
    return vk, (tr.proof() if ranks > 1 else tr.msgs)


def _warm(doms, X, lab, k, aux=None, ranks=1):
    with kern.fast_long():
        t0 = time.time()
        layer.prove(Transcript(lab, 4), doms, pub=X, aux=aux, ranks=ranks)
        torch.cuda.synchronize()
        log(f"layer {k}: prove (warm) {time.time() - t0:.1f}s")


_WATCH = []


def main(prefix, cache, out, K=3, zk=False):
    assert TR_P2, "run with ZK_HASH=poseidon2"
    if not _WATCH:
        _WATCH.append(threading.Thread(target=_mem_watch, daemon=True))
        _WATCH[0].start()
    os.makedirs(out, exist_ok=True)
    d = load_proof(prefix)
    ck = f"{out}/layer1.pkl"                  # checkpoint: layer 1's proof and verifier data
    if os.path.exists(ck):
        C = pickle.load(open(ck, "rb"))
        codeid.check(C.get("codeid"), f"the layer-1 checkpoint {ck}")
        if not C.get("writers"):          # the key's writer check
            raise RuntimeError(f"the layer-1 checkpoint {ck} records no writer check (setup checks): remove it and rerun")
        vk, vdoms, spec, smap = C["vk"], C["vdoms"], C["spec"], C["smap"]
        b = open(f"{out}/layer1.proof", "rb").read()
        l1r = C.get("ranks", 1)
        msgs = proofio.load_proof(b) if l1r > 1 else proofio.loads(b)
        log(f"layer 1 from the checkpoint {ck}")
    else:
        t0 = time.time()
        R = cachefile.load(cache)
        assert R.get("p2"), "a Poseidon2 cache"
        codeid.check(R.get("codeid"), f"the layer-1 record {cache}")
        log(f"load structure {time.time() - t0:.0f}s")
        t0 = time.time()
        doms = big.build_p2(R["plan"], R["ap"], d["msgs"], d["st"], d["stmt"], log=log,
                            store=os.environ.get("ZK_L1STORE"))   # column store directory (memory-mapped)
        t1 = time.time()
        nsel = [x.n for x in doms if x.name == "algsel"][0]
        smap = _smap(R, len(d["stmt"]), nsel, d["shape"][0])
        log(f"  statement map {time.time() - t1:.1f}s")
        del R
        gc.collect()
        log(f"layer 1: build {time.time() - t0:.0f}s, peak RSS {peak():.0f} GiB")
        t1 = time.time()
        X, aux = smap.public(d["stmt"], d["st"]), smap.aux(d["stmt"], d["st"])
        log(f"layer 1: public input and aux {time.time() - t1:.1f}s")
        kd = big.PREP or os.environ.get("ZK_P2PREP")      # the verification key per shape (or beside the p2 arrays)
        l1r = RANKS1
        vkn = "vk.pkl" if RANKS1 == 1 else f"vk_r{RANKS1}.pkl"
        vk, msgs = _prove(doms, X, layer.label(b"layer1", ranks=RANKS1), 1, aux, vkp=os.path.join(kd, vkn) if kd else None,
                          ranks=RANKS1, stmt=smap.support())
        t1 = time.time()
        vdoms = big.skeleton(doms)
        t_sk = time.time() - t1
        t1 = time.time()
        # layer 1's statement columns (32 GiB at 45 layers 16K, 24-30 s): read only by its checkpoint, by a zk
        # layer 2, and by layer 2's recording; a layer 2 from its preparation or saved plans does not read them
        pp2, cd2 = _prep_path("layer2"), os.environ.get("ZK_OUTER_CACHE")
        l2_saved = (pp2 and os.path.exists(pp2)) or (cd2 and os.path.exists(os.path.join(cd2, "layer2.plans")))
        need = os.environ.get("ZK_L1CKPT", "1") == "1" or K == 2 or not l2_saved
        spec = layer.statement_cols(doms) if need else None
        t_st = time.time() - t1
        t1 = time.time()
        # the checkpoint before the warm proof (at full GLM scale a proof is a large part of a VM window)
        open(f"{out}/layer1.proof.tmp", "wb").write(proofio.dump_proof(msgs) if RANKS1 > 1 else proofio.dumps(msgs))
        os.replace(f"{out}/layer1.proof.tmp", f"{out}/layer1.proof")
        t_wr = time.time() - t1
        if os.environ.get("ZK_L1CKPT", "1") == "1":       # (a long-running prover skips it: 34 GB at 45 layers)
            pickle.dump(dict(vk=vk, vdoms=vdoms, spec=spec, smap=smap, ranks=RANKS1, codeid=codeid.code_id(),
                             writers=VK_DIGEST[0]),
                        open(ck + ".tmp", "wb"),
                        protocol=5)
            os.replace(ck + ".tmp", ck)
            log(f"layer 1: checkpoint saved")
        if os.environ.get("ZK_WARM", "1") == "1":
            _warm(doms, X, layer.label(b"layer1", ranks=RANKS1), 1, aux, ranks=RANKS1)
        t1 = time.time()
        del doms
        gc.collect()
        log(f"layer 1: skeleton {t_sk:.1f}s, statement columns {t_st:.1f}s "
            + (f"({len(spec)} columns, {sum(a.nbytes for a in spec.values()) / 2**30:.2f} GiB)" if spec is not None
               else "(not needed: layer 2 prepared)") + f", proof written {t_wr:.1f}s, "
            f"domains freed {time.time() - t1:.1f}s")
    lab = layer.label(b"layer1", ranks=l1r)            # as layer 1 was proved (_prove above; parameters bound)
    for k in range(2, K + 1):
        if zk and k == K:
            return [_zk(msgs, lab, vdoms, vk, spec, d, out, k, q) for q in range(d["shape"][0])]
        t0 = time.time()
        rin = l1r if k == 2 else 1                         # the verified layer's ranks
        expect = _commits(d) if k == 2 else X              # layer k's public input: the statement's commitments
        pp = _prep_path(f"layer{k}")
        # ZK_OUTER_CACHE=DIR (without ZK_OUTPREP): layer k's plans saved per shape (scripts/outer_seg.py writes
        # them for a segmented layer-2 recording), filled on the host
        cdir = os.environ.get("ZK_OUTER_CACHE")
        cfile = os.path.join(cdir, f"layer{k}.plans") if cdir else None
        if pp and os.path.exists(pp):
            doms, vdoms, spec, Xn = _from_prep(pp, msgs, expect, k)
        elif pp and cfile and os.path.exists(cfile):     # the preparation made from saved plans (no recording)
            C = cachefile.load(cfile)
            codeid.check(C.get("codeid"), f"the saved plans {cfile}")
            plan, ap, order = C["plan"], C["ap"], C.get("order")
            del C
            Xn = np.asarray(expect, dtype=np.int64) % P
            log(f"layer {k}: plans from {cfile} ({time.time() - t0:.0f}s): preparation made from them")
            dg = _save_prep(pp, plan, ap, Xn, _flat(msgs, order), order)
            del dg, plan, ap
            gc.collect()
            doms, vdoms, spec, Xn = _from_prep(pp, msgs, expect, k)
        elif cfile and os.path.exists(cfile):
            C = cachefile.load(cfile)
            codeid.check(C.get("codeid"), f"the saved plans {cfile}")
            plan, ap, order = C["plan"], C["ap"], C.get("order")
            del C
            Xn = np.asarray(expect, dtype=np.int64)
            log(f"layer {k}: plans from {cfile} ({time.time() - t0:.0f}s)")
            t0 = time.time()
            doms, vdoms, spec = outer.build_witness(plan, ap, _flat(msgs, order), Xn, host=True)
            gc.collect()
            log(f"layer {k}: build {time.time() - t0:.0f}s, {plan.N:,} permutations, {len(doms)} domains, "
                f"{sum(len(dd.cols) << dd.n for dd in doms) / 1e9:.2f}G cells")
        else:
            # layer 2 checks layer 1's statement columns in the circuit (statement private) and publishes the
            # commitments of the statement's head and of every sequence
            rt, Xn, _ = outer.record(lambda: layer.verify(T.Transcript(lab, 4, msgs=msgs), vdoms, vk, spec, pub=True,
                                                           defer=(k == 2), aux=(k == 2), ranks=rin),
                                     check=smap.check if k == 2 else None)
            order = list(rt.sh.order) if isinstance(msgs, dict) else None
            fm = _flat(msgs, order)
            log(f"layer {k}: record {time.time() - t0:.0f}s: {len(rt.alg.ops):,} algebra ops, public input "
                f"{Xn.shape[0]} values, peak RSS {peak():.0f} GiB")
            assert np.array_equal(Xn % P, np.asarray(expect, dtype=np.int64) % P), f"layer {k}: public input"
            t0 = time.time()
            if cfile and not pp:               # plans saved before the build: a restart skips the recording
                plan, ap = outer.plans(rt, Xn)
                os.makedirs(cdir, exist_ok=True)
                plan.precompute()
                ap.precompute()
                cachefile.save(dict(plan=plan, ap=ap, order=order, codeid=codeid.code_id()), cfile + ".tmp")
                for e in (".bufs", ""):
                    if os.path.exists(cfile + ".tmp" + e):
                        os.replace(cfile + ".tmp" + e, cfile + e)
                log(f"layer {k}: plans saved {time.time() - t0:.0f}s")
                doms, vdoms, spec = outer.build_witness(plan, ap, fm, Xn, host=True)
            else:
                doms, vdoms, spec, (plan, ap) = outer.build(rt, Xn, host=True, msgs=fm)
            del rt
            gc.collect()
            log(f"layer {k}: build {time.time() - t0:.0f}s, {plan.N:,} permutations, {len(doms)} domains, "
                f"{sum(len(dd.cols) << dd.n for dd in doms) / 1e9:.2f}G cells")
            dg = _save_prep(pp, plan, ap, Xn, fm, order)
            if dg is not None:                             # prove from the GPU-built domains (the same columns)
                del doms
                gc.collect()
                doms = dg
        X, lab = Xn, layer.label(b"outer")
        sk = _skel(pp)
        vk, msgs = _prove(doms, X, lab, k, vkp=os.path.join(sk, "vk.pkl") if sk else None, stmt=spec)
        if os.environ.get("ZK_WARM", "1") == "1":
            _warm(doms, X, lab, k)
        open(f"{out}/layer{k}.proof", "wb").write(proofio.dumps(msgs))
        del doms
        gc.collect()
    t0 = time.time()
    Xf, _ = layer.verify(Transcript(lab, 4, msgs=msgs), vdoms, vk, spec, pub=True)
    ok = _final(Xf, d)
    log(f"final verify (layer {K} + statement commitments) {time.time() - t0:.2f}s: {ok}")
    pickle.dump(dict(vk=vk, vdoms=vdoms, spec=spec), open(f"{out}/keys.pkl", "wb"))


def _smap(R, label_len, nsel, nseq):
    """Layer 1's statement map: per shape, kept in the layer-1 preparation (ZK_L1PREP) when there is one."""
    key = (label_len, nsel, big.RL, nseq, codeid.code_id())
    d = big.PREP or os.environ.get("ZK_P2PREP")        # (or beside the Poseidon2 chip's per-shape arrays)
    f = os.path.join(d, "smap.pkl") if d else None
    if f and os.path.exists(f):
        k, sm = pickle.load(open(f, "rb"))
        if k == key:
            return sm
    sm = SM.StatementMap(R["ap"], R["plan"], label_len, sel_n=nsel, src_rl=big.RL, nseq=nseq)
    if f:
        os.makedirs(d, exist_ok=True)
        with open(f + ".tmp", "wb") as fh:
            pickle.dump((key, sm), fh, protocol=5)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(f + ".tmp", f)
    return sm


def _prep_path(name):
    dr = os.environ.get("ZK_OUTPREP")
    return os.path.join(dr, name + ".prep") if dr else None


OUTGPU = os.environ.get("ZK_OUTGPU", os.environ.get("ZK_L1GPU", "0")) != "0"


def _skel(pp):
    if OUTGPU and pp:
        return pp + ".skel"
    return None


def _save_prep(pp, plan, ap, X, msgs=None, order=None):
    """Save the layer's preparation; with ZK_OUTGPU, also capture its skeleton from this proof (msgs: the
    verified layer's messages) and return the domains built from it (else None)."""
    if pp:
        t0 = time.time()
        os.makedirs(os.path.dirname(pp), exist_ok=True)
        cachefile.save(dict(outer.prepare(plan, ap, X, order), codeid=codeid.code_id()), pp)
        log(f"  [outprep] saved {os.path.basename(pp)} {time.time() - t0:.1f}s")
        sk = _skel(pp)
        if sk and msgs is not None:
            import shutil
            shutil.rmtree(sk, ignore_errors=True)
            t0 = time.time()
            doms, _ = outer.fill(plan, ap, msgs, np.asarray(X, dtype=np.int64) % P, host=True, gpu=True, skel=sk, log=log)
            log(f"  [outprep] captured the skeleton {os.path.basename(sk)} {time.time() - t0:.1f}s")
            return doms
    return None


def _from_prep(pp, msgs, X, k):
    """A layer's domains from its per-shape preparation and this proof's messages and public input X."""
    t0 = time.time()
    R = cachefile.load(pp)
    codeid.check(R.get("codeid"), f"the outer preparation {pp}")
    t1 = time.time()
    msgs = _flat(msgs, R.get("order"))               # a proof with forks: in the order its verifier was recorded
    X = np.asarray(X, dtype=np.int64) % P
    sk = _skel(pp)
    t2 = time.time()
    doms, spec = outer.fill(R["plan"], R["ap"], msgs, X, host=True, gpu=OUTGPU, skel=sk, log=log)
    t3 = time.time()
    # the verifier's domains: per shape, kept with the preparation's plan (a long-running prover keeps R)
    vdoms = outer._shape_kept(R["ap"], "vdomains", lambda: outer.vdomains(R["plan"], R["ap"]))
    if os.environ.get("ZK_LAYERLOG"):
        log(f"    [from_prep] load {t1 - t0:.1f}s, flatten {t2 - t1:.1f}s, fill {t3 - t2:.1f}s, "
            f"verifier domains {time.time() - t3:.1f}s")
    log(f"layer {k}: build from the per-shape preparation{' (GPU)' if OUTGPU else ''} {time.time() - t0:.1f}s, {R['plan'].N:,} permutations, "
        f"{len(doms)} domains, {sum(len(dd.cols) << dd.n for dd in doms) / 1e9:.2f}G cells")
    return doms, vdoms, spec, X


def _commits(d, q=None):
    """What a client checks: the head's commitment and sequence q's (all sequences' for q None), (rows, 4)."""
    B = d["shape"][0]
    head = d["stmt"][:len(d["stmt"]) - 32 * B - 65]
    x = np.asarray(d["st"]["x"]).reshape(B, -1)
    y = np.asarray(d["st"]["y"]).reshape(B, -1)
    cs = [llm.seq_commit(x[b], y[b]) for b in (range(B) if q is None else [q])]
    return np.concatenate([llm.global_commit(head)] + cs).reshape(-1, 4)


def _final(X, d, q=None):
    return bool(np.array_equal(np.asarray(X, dtype=np.int64) % P, _commits(d, q)))


def _zk(msgs, lab, vdoms, vk, spec, d, out, k, q):
    """Client q's zero-knowledge proof of layer k - 1's verifier: publishes the head's commitment and q's."""
    t0 = time.time()
    rows = [0, 1, 2 + 2 * q, 3 + 2 * q]
    pp = _prep_path(f"layer{k}.zk{q}")
    if pp and os.path.exists(pp):
        doms, vdz, spz, X = _from_prep(pp, msgs, _commits(d, q), f"{k} (zero knowledge, client {q})")
    else:
        rt, X, _ = outer.record(lambda: layer.verify(T.Transcript(lab, 4, msgs=msgs), vdoms, vk, spec, pub=True),
                                rows=rows)
        assert np.array_equal(X % P, _commits(d, q) % P), f"layer {k}, client {q}: public input"
        doms, vdz, spz, (plan, ap) = outer.build(rt, X, host=True)
        del rt
        gc.collect()
        log(f"layer {k} (zero knowledge, client {q}): record + build {time.time() - t0:.0f}s")
        dg = _save_prep(pp, plan, ap, X, msgs)
        if dg is not None:
            del doms
            gc.collect()
            doms = dg
    t0 = time.time()
    vkz = zkl.setup(doms, spec=spz, nx=np.asarray(X).reshape(-1, 4).shape[0])
    torch.cuda.synchronize()
    S = zkl.Shape(doms, vkz["ext"])
    log(f"layer {k} (zero knowledge, client {q}): setup {time.time() - t0:.0f}s; extended domains "
        f"{[z.name for z in S.zd if z.ext]}, NV {S.NV}, round degree {S.DG}, columns of 2^{S.L}: "
        f"{ {nm: v.ncols for nm, v in S.vecs.items()} }")
    times = []
    for rep in ("", " (warm)") if os.environ.get("ZK_WARM", "1") == "1" else ("",):
        t0 = time.time()
        tr = zkl.transcript()
        zkl.prove(tr, doms, vkz, X)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        log(f"layer {k} (zero knowledge, client {q}): prove{rep} {times[-1]:.1f}s, proof {tr.sent_bytes / 1024:.0f} KiB "
            f"({len(tr.msgs):,} messages)")
    open(f"{out}/layer{k}.zk{q}.proof", "wb").write(proofio.dumps(tr.msgs))
    del doms
    gc.collect()
    # the client's key file (zk/recur/zkkey.py: no pickle) and its digest, published with the release; the client's
    # verification below uses the key as loaded from that file
    kb = zkkey.dumps(vkz, vdz, spz)
    open(f"{out}/keys.zk{q}.json", "wb").write(kb)
    open(f"{out}/keys.zk{q}.digest", "w").write(zkkey.digest(vkz) + "\n")
    vkc, vdc, spc = zkkey.loads(kb)
    t0 = time.time()
    Xf = zkl.verify(zkl.transcript(tr.msgs), vdc, vkc, spc)
    ok = _final(Xf, d, q)
    tv = time.time() - t0
    log(f"final verify, client {q} (zero-knowledge layer {k} + its commitments) {tv:.2f}s: {ok}")
    others = [r for r in range(d["shape"][0]) if r != q]
    if others:
        log(f"  client {q}'s proof against sequence {others[0]}: {'accepted' if _final(Xf, d, others[0]) else 'rejected'}")
    log(f"  client {q}'s key: {len(kb) / 1024:.0f} KiB, digest {zkkey.digest(vkz)}")
    return dict(q=q, prove=times[-1], kib=tr.sent_bytes / 1024, verify=tv, ok=ok, key_kib=len(kb) / 1024)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 3,
         len(sys.argv) > 5 and sys.argv[5] == "zk")
