"""Layer 1 (the recursive verifier) of a distributed GLM proof made with ZK_HASH=poseidon2.

  python -m scripts.glm_layer1 record SPEC PROOF CACHE    once per (model, shape): record the GLM verifier on
        the saved proof PROOF (proofio.dump_proof) and save the layer-1 structure and the order of the
        proof's messages across its transcript forks to CACHE
  python -m scripts.glm_layer1 prove SPEC PROOF CACHE      per proof: flatten PROOF's messages in the recorded
        order, build the layer-1 witness from CACHE, prove, verify; times and sizes

SPEC: tiny (the 4-layer tiny model; its release and table digest are computed here) or a JSON spec with
a release path ({"kind": "real", ..., "release": PATH, "vmodel": PATH}).  The verifier's public inputs
(C_W from the release, the table digest C_T) are fixed before the recording, so it sees only the
proof's transcript and its forks."""
import gc
import json
import os
import pickle
import sys
import time
import torch
from zk import glmdist as GD, glmproof as GP, glmrelease, proofio, glm_model as G, gtables as gt, ext, kern
from zk import transcript as TR
from zk.proto import Ctx
from zk.recur_glm import trx, p2rec, big, cachefile
from zk.mhash import TR_P2
from scripts.layer1_cached_glm import AlgData, log, rss, peak, _prove_doms, statement_support

TINY = dict(kind="tiny", L="4", T=256, ngen=8)


def inputs(spec, load_release=None, load_vmodel=None):
    """(spec, release, C_T, tokens, targets) of a spec name or JSON file.  load_release, load_vmodel: the readers
    of a JSON spec's release and vmodel files (default glmrelease.load, torch.load; a long-running prover's
    cached readers, scripts/glm_outer.py)."""
    if spec.startswith("tiny"):        # tiny, tiny:SEED (the same model, another prompt), tinybB[:SEED]: B sequences
        name, *seed = spec.split(":")
        sp = dict(TINY)
        if name.startswith("tinyb"):
            sp["B"] = int(name[5:])
        if name == "tinyc":                # tinyc:V: the constant prompt V (tests/test_glm_rec_cross.py)
            sp["prompt_const"] = int(seed[0])
        elif seed:
            sp["prompt_seed"] = int(seed[0])
        M, toks, targets, cb = GD.build_model(sp)
        tg = gt.GTab(M)
        tg.use()
        pr = GP.GLMProof(Ctx("prove", TR.Transcript(b"C_W", 4), 4), M, tg, toks, targets, cb=cb)
        C_W, C_T = pr.weight_digest(), pr.tab_digest()
        vm = dict(C_W=C_W, cal=dict(M.cal.e), scalars={k: getattr(M, k) for k in GP.SCALARS if hasattr(M, k)},
                  light={i: G.light_layer(Ly) for i, Ly in enumerate(M.layers)})
        return sp, glmrelease.from_vmodel(vm, sp, M.cfg, cb), C_T, toks.cpu(), targets.cpu()
    s = json.load(open(spec))
    rel = (load_release or glmrelease.load)(s.pop("release"))
    vm = (load_vmodel or (lambda p: torch.load(p, weights_only=False)))(s.pop("vmodel"))
    C_T = bytes.fromhex(s.pop("C_T"))
    return s, rel, C_T, vm["toks"].cpu(), vm["targets"].cpu()


def verifier(spec, rel, C_T, toks, targets, proof, pin=False):
    """The GLM verifier of proof; pin: while recording, the caps it digests (the weight groups for C_W,
    the table for C_T) are pinned in layer 1 (p2rec.pin_caps)."""
    GP.GLMProof.tab_digest = lambda self: C_T
    if pin:
        dig = GP._digest

        def pinned(ctx, gnames):          # by message index (gpcs.cap_msgs), as the bytes are digested
            if not isinstance(getattr(ctx.pcs, "tr", None), p2rec.P2RecTranscript):
                return dig(ctx, gnames)       # a prover-side digest (weight_digest's own PCS): nothing to pin
            p2rec.pin_caps([b for g in gnames for b in ctx.pcs.cap_bytes(g)],
                           [i for g in gnames for i in ctx.pcs.cap_msgs(g)])
            return dig(ctx, gnames)
        GP._digest = pinned
    return lambda: GD.verify(spec, proof, release=rel, vmodel=dict(toks=toks, targets=targets))


def model_view(rel):
    """The verifier's view of a release's model (configuration, calibration, scalars, light layers), as GD.verify
    builds it: what the statement's label binds."""
    M = G.GModel(glmrelease.config(rel))
    M.cal.e.update({k: (v.cuda() if hasattr(v, "is_cuda") else v) for k, v in rel["cal"].items()})
    for k, v in rel["scalars"].items():
        setattr(M, k, v)
    M.layers = [G.layer_to(rel["light"][p], "cuda") for p in rel["layers"]]
    return M


def label_of(rel, toks, targets, M=None):
    """A statement's transcript label (glmproof.statement) with the model of a release, as GD.verify builds it
    (M: model_view(rel), when the caller keeps it)."""
    from zk.glmproof import statement as gstatement
    M = model_view(rel) if M is None else M
    return gstatement(M, toks.cuda(), targets.cuda(), rel["cb"])


def nseq_of_label(label):
    """The number of sequences B of a Poseidon2 GLM statement (zk/glmproof.statement): head | 32 bytes per
    sequence | n_c | salt | 1 byte of padding, the head "GLM|" + h_circ aligned after the label prefix."""
    from zk.llm import _LABEL_PREFIX
    H = 4 + 32
    H += -(_LABEL_PREFIX + H) % 4
    B, r = divmod(len(label) - H - 65, 32)
    if not label.startswith(b"GLM|") or r or B < 1:
        raise ValueError("not a Poseidon2 GLM statement")
    return B


def statement(toks, targets):
    return dict(x=[int(v) for v in toks.reshape(-1).tolist()], y=[int(v) for v in targets.reshape(-1).tolist()])


def record(spec_arg, proof_path, cache):
    from zk.recur_glm import algchip as AC, p2chip as PC
    assert TR_P2, "layer 1 of a GLM proof: ZK_HASH=poseidon2"
    proof = proofio.load_proof(open(proof_path, "rb").read())
    spec, rel, C_T, toks, targets = inputs(spec_arg)
    st = statement(toks, targets)
    ext.CPU[0] = True                        # the host verifier (the recorder traces it)
    t0 = time.time()
    rt = trx.record(verifier(spec, rel, C_T, toks, targets, proof, pin=True), statement=st)
    sh = rt.sh
    log(f"pinned caps: {len(sh.pinned)} messages, {sum(len(w) for w in sh.pinned.values()):,} words")
    log(f"trace {time.time() - t0:.0f}s, RSS {rss():.0f} GiB: {len(sh.order):,} messages, "
        f"{sh.perms.n:,} permutations, {len(sh.draws):,} draws, {len(rt.alg.ops):,} algebra ops")
    audit = sorted(rt.alg.audit.items(), key=lambda kv: -kv[1])
    log(f"audit: {sum(n for _, n in audit):,} untraced values at {len(audit)} call sites")
    for (kind, site), n in audit[:200]:
        log(f"  {kind:9s} {site:40s} {n:,}")
    sites = list(rt.alg.sites) if os.environ.get("ALG_SITES") == "1" else None   # call site per node
    for a in ("byval", "_mv", "nprov", "sites", "sitecount"):
        if hasattr(rt.alg, a):
            setattr(rt.alg, a, None)
    rt.vsrc = rt.recs = rt.sent = None
    sh.vsrc = sh.recs = sh.sent = None
    gc.collect()
    g = AlgData(rt.alg, st)
    t0 = time.time()
    rt.vocab = int(glmrelease.config(rel).V)          # layer 2 bounds the statement's tokens by it (stmtmap)
    ap = AC.APlan(g, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    plan.precompute()
    ap.precompute()
    log(f"plans {time.time() - t0:.0f}s: {plan.N:,} permutations, {len(g.ops):,} algebra ops, peak RSS {peak():.0f} GiB")
    order, label = list(sh.order), rt.label
    del rt
    gc.collect()
    from zk.recur_glm import codeid
    cachefile.save(dict(p2=True, plan=plan, g=g, ap=ap, statement=st, order=order, label=label,
                        audit=audit, sites=sites, codeid=codeid.code_id()), cache)
    log(f"saved {(os.path.getsize(cache) + os.path.getsize(cache + '.bufs')) / 2**30:.2f} GiB")


def prove(spec_arg, proof_path, cache):
    assert TR_P2
    proof = proofio.load_proof(open(proof_path, "rb").read())
    spec, rel, C_T, toks, targets = inputs(spec_arg)
    st = statement(toks, targets)
    t0 = time.time()
    R = cachefile.load(cache)
    msgs = p2rec.flatten(proof, R["order"])
    label = label_of(rel, toks, targets)          # this proof's transcript label (its statement)
    log(f"load structure {time.time() - t0:.0f}s ({len(msgs):,} messages; recorded statement is this proof's: "
        f"{R['statement'] == st}, label {'matches' if label == R['label'] else 'differs'})")
    t0 = time.time()
    doms = big.build_p2(R["plan"], R["ap"], msgs, st, label, log=log, store=None)
    log(f"build {time.time() - t0:.0f}s, peak RSS {peak():.0f} GiB")
    sup = statement_support(R, doms, len(label), nseq_of_label(label))
    del R
    gc.collect()
    _prove_doms(doms, sup)


if __name__ == "__main__":
    mode = sys.argv[1]
    {"record": record, "prove": prove}[mode](*sys.argv[2:5])
