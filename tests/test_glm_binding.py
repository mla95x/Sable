"""The distributed GLM proof binds its statement, its weights and the claims passed between transcript
forks: the tiny 2-rank proof verifies, and each forgery below is rejected.  Needs 2 GPUs.
python -m tests.test_glm_binding"""
import copy
import os
import sys
import numpy as np
from zk import glm as GL, glmdist as GD, glmproof as GP, glmrelease, gpcs, proofio, transcript as TR
from zk.fe import fe

SPEC = dict(kind="tiny", L="4", T=256, ngen=8)


def verify(proof, **kw):
    try:
        return GD.verify(SPEC, copy.deepcopy(proof), **kw)
    except ValueError:
        return False


def cancel(proof, target="2.f.mix"):
    """Two claimed values at one point of `target` changed so that their errors cancel under batching
    coefficients predicted from the prove pass's seed alone (what a prover knows before choosing the
    values when the opening fork does not bind its producers)."""
    seeds, info = {}, {}
    fork0, open0 = TR.Transcript.fork, gpcs.GPCS.open

    def fork(self, label):
        seeds[label] = self.seed()
        return fork0(self, label)

    def open_(self, name, claims, tensors=None):
        if self.prover or name != target:
            return open0(self, name, claims, tensors)
        lab = b"M" + name.split(".")[0].encode()
        t2 = TR.fork_from(seeds[lab], lab, 4)
        t2.absorb(b"pcs-open|" + TR.label_name(name))
        u = self.units[name]
        c0 = next(iter(u.cls))
        orig = u.col_claims

        def patched(cl):
            out = orig(cl)
            lst = out.get(c0, [])
            grp = [i for i, (z, _, _) in enumerate(lst) if z.tobytes() == lst[0][0].tobytes()]
            assert len(grp) >= 2, "no point group with two claims"
            beta = t2.challenge(len(grp))
            F, e = fe(4), np.array([12345, 1, 0, 0], dtype=np.int64)
            (za, ca, va), (zb, cb, vb) = lst[grp[0]], lst[grp[1]]
            lst[grp[0]] = (za, ca, np.array(F.add(F.c(va), F.mul(F.c(e), F.c(beta[:, 1]))), dtype=np.int64))
            lst[grp[1]] = (zb, cb, np.array(F.sub(F.c(vb), F.mul(F.c(e), F.c(beta[:, 0]))), dtype=np.int64))
            info["done"] = True
            return out
        u.col_claims = patched
        try:
            return open0(self, name, claims, tensors)
        finally:
            u.col_claims = orig
    TR.Transcript.fork, gpcs.GPCS.open = fork, open_
    try:
        r = verify(proof)
    finally:
        TR.Transcript.fork, gpcs.GPCS.open = fork0, open0
    assert info.get("done"), "the forgery was not applied"
    return r


def main():
    proof, _, _, vmodel = GD.prove(SPEC, 2, [0, 1])
    assert vmodel is None
    assert verify(proof), "honest proof rejected"
    assert verify(proofio.load_proof(proofio.dump_proof(proof))), "proof file round trip rejected"

    wd = GP.GLMProof.weight_digest
    GP.GLMProof.weight_digest = lambda self: bytes(32)
    try:
        assert not verify(proof), "accepted with another weight commitment"
    finally:
        GP.GLMProof.weight_digest = wd
    assert not verify(proof, tamper=True), "accepted with another target"

    bm = GD.build_model

    def build2(spec):
        M, toks, targets, cb = bm(spec)
        k = sorted(M.cal.e)[0]
        M.cal.e[k] = M.cal.e[k] + 1
        return M, toks, targets, cb
    GD.build_model = build2
    try:
        assert not verify(proof), "accepted with another public constant"
    finally:
        GD.build_model = bm

    bad = copy.deepcopy(proof)
    ms = bad["forks"][b"M1"]["msgs"]
    i = next(i for i, m in enumerate(ms) if isinstance(m, np.ndarray) and m.size)
    ms[i] = ms[i].copy()
    ms[i].flat[0] = (ms[i].flat[0] + 1) % gpcs.P
    assert not verify(bad), "accepted a changed opening message"

    assert not cancel(proof), "accepted cancelling false claims across forks"

    # a verifier with other layout settings names them (the proof's first message)
    db = GL.DOM_BUDGET
    GL.DOM_BUDGET = db / 2
    try:
        GD.verify(SPEC, copy.deepcopy(proof))
        raise AssertionError("accepted with other layout settings")
    except ValueError as e:
        assert "layout" in str(e), e
    finally:
        GL.DOM_BUDGET = db

    # one accepted encoding: no trailing message, no unknown fork, no value read as x + P
    bad = copy.deepcopy(proof)
    bad["msgs"].append(np.zeros((4, 1), dtype=np.int64))
    assert not verify(bad), "accepted a trailing message"
    bad = copy.deepcopy(proof)
    bad["forks"][b"junk"] = {"msgs": [np.zeros((4, 1), dtype=np.int64)], "forks": {}}
    assert not verify(bad), "accepted an unknown fork"
    bad = copy.deepcopy(proof)
    ms = bad["forks"][b"L0"]["msgs"]
    i = next(i for i, m in enumerate(ms) if isinstance(m, np.ndarray) and m.size)
    ms[i] = ms[i].copy()
    ms[i].flat[0] += gpcs.P
    assert not verify(bad), "accepted a non-canonical field element"
    release_checks(proof)
    print("binding: honest accepted; weights, target, constant, message, cross-fork and malleability "
          "forgeries rejected; model release checked")


def release_checks(proof):
    """The verifier from a model release (as for the real model): accepted with the release and its digest,
    refused with another digest or another C_W, and the real model's verifier requires a release."""
    import tempfile
    import torch
    from zk import glm_model as G, gtables as gt
    from zk.proto import Ctx
    M, toks, targets, cb = GD.build_model(SPEC)
    tg = gt.GTab(M)
    tg.use()
    C_W = GP.GLMProof(Ctx("prove", TR.Transcript(b"C_W", 4), 4), M, tg, toks, targets, cb=cb).weight_digest()
    vm = dict(C_W=C_W, cal=dict(M.cal.e), scalars={k: getattr(M, k) for k in GP.SCALARS if hasattr(M, k)},
              light={i: G.light_layer(Ly) for i, Ly in enumerate(M.layers)}, toks=toks.cpu(), targets=targets.cpu())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "release.npz")
        dg = glmrelease.save(glmrelease.from_vmodel(vm, SPEC, M.cfg, cb), path)
        inputs = dict(vmodel=dict(toks=toks.cpu(), targets=targets.cpu()))
        assert verify(proof, release=path, release_digest=dg, **inputs), "rejected with its model release"
        assert not verify(proof, release=path, release_digest="0" * 64, **inputs), "accepted another digest"
        bad = os.path.join(d, "bad.npz")
        glmrelease.save(glmrelease.from_vmodel(dict(vm, C_W=bytes(32)), SPEC, M.cfg, cb), bad)
        assert not verify(proof, release=bad, **inputs), "accepted a release with another C_W"
    try:
        GD.verify(dict(SPEC, kind="real"), proof)
        raise AssertionError("real-model verifier ran without a release")
    except ValueError as e:
        assert "release" in str(e), e
    del torch


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
