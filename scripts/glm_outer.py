"""The outer layers of a distributed GLM proof (ZK_HASH=poseidon2): layer 1 from the structure recorded by
scripts/glm_layer1.py, then layers 2 .. K and the final verifier, as scripts/outer_cached_glm.py for the dense
prover (zk: layer K is the zero-knowledge layer).

  ZK_HASH=poseidon2 python -m scripts.glm_outer PROOF CACHE OUT [K] [zk] [SPEC]

The proof's messages are flattened in the order recorded with CACHE (its transcript forks); its statement
is the recorded one (its sequences: B from the label), or SPEC's (scripts/glm_layer1.py: tiny, tiny:SEED, spec.json) for
another proof of the recorded shape.  ZK_OUTER_CACHE=DIR caches the outer layers' circuits per shape."""
import os
import sys
import time
from zk import proofio
from zk.recur_glm import cachefile, p2rec
import scripts.outer_cached_glm as OC

KEEP = [False]          # a long-running prover (scripts/zkserve.py): releases, model views, vmodels and labels kept
_KEPT = {}              # (kind, realpath, mtime_ns, size) -> value; per kind the last few files


def _filekey(path):
    rp = os.path.realpath(path)
    st = os.stat(rp)
    return rp, st.st_mtime_ns, st.st_size


def _kept(kind, path, make, n=2):
    """make(path), kept by (kind, file identity) in a long-running prover (the last n files of the kind): the same
    object while the file (path, mtime, size) is unchanged."""
    if not KEEP[0]:
        return make(path)
    key = (kind,) + _filekey(path)
    if key not in _KEPT:
        old = [k for k in _KEPT if k[0] == kind]
        for k in old[:max(0, len(old) - n + 1)]:
            del _KEPT[k]
        _KEPT[key] = make(path)
    return _KEPT[key]


def _spec_inputs(spec):
    """glm_layer1.inputs(spec), (spec, release, C_T, tokens, targets), and the verifier's model view of the release
    (or None): with KEEP, a JSON spec's release, model view and vmodel are kept per file."""
    import json
    import torch
    from zk import glmrelease
    from scripts.glm_layer1 import inputs, model_view
    if not KEEP[0] or spec.startswith("tiny"):
        return inputs(spec) + (None,)
    rpath = json.load(open(spec))["release"]
    s, rel, C_T, toks, targets = inputs(spec, load_release=lambda p: _kept("release", p, glmrelease.load),
                                        load_vmodel=lambda p: _kept("vmodel", p,
                                                                    lambda q: torch.load(q, weights_only=False)))
    return s, rel, C_T, toks, targets, _kept("model", rpath, lambda p: model_view(rel))


def main(proof_path, cache, out, K=3, zk=False, spec=None):
    # with layer 1's checkpoint or its built domains (ZK_L1DOMS), only the statement, label and message
    # order are needed: from a small file saved beside the domains (META) instead of the structure
    tl = os.environ.get("ZK_LAYERLOG")
    t, TS = time.time(), []

    def lap(k):
        nonlocal t
        TS.append(f"{k} {time.time() - t:.1f}s")
        t = time.time()
    DOMS = os.environ.get("ZK_L1DOMS")
    META = DOMS + ".meta" if DOMS else None
    if META and os.path.exists(META) and (os.path.exists(DOMS) or os.path.exists(os.path.join(out, "layer1.pkl"))):
        R = cachefile.load(META)
    else:
        R = cachefile.load(cache)
        if META and not os.path.exists(META):
            cachefile.save({k: R[k] for k in ("statement", "label", "order")}, META + ".tmp", compress=True)
            for e in (".bufs", ""):
                os.replace(META + ".tmp" + e, META + e)
    lap("structure (meta)" if "plan" not in R else "structure")
    load, held = cachefile.load, [R]

    def once(p, *a, **k):                   # outer_cached's load of the same structure: this one (loaded once)
        if held and os.path.realpath(p) == os.path.realpath(cache):
            return held.pop()
        return load(p, *a, **k)
    cachefile.load = once
    proof = proofio.load_proof(open(proof_path, "rb").read())
    lap("proof read")
    st, label = R["statement"], R["label"]
    if spec is not None:                     # another proof of the recorded shape: its own statement and label
        from scripts.glm_layer1 import statement, label_of
        _, rel, _, toks, targets, M = _spec_inputs(spec)
        lap("inputs")
        st = statement(toks, targets)
        label = label_of(rel, toks, targets, M=M)
        lap("statement and label")
    from scripts.glm_layer1 import nseq_of_label
    d = dict(msgs=p2rec.flatten(proof, R["order"]), st=st, stmt=label, shape=(nseq_of_label(label),))
    lap("flatten")
    del R
    if tl:
        OC.log("  [request] " + ", ".join(TS))
    OC.load_proof = lambda prefix: d
    return OC.main(proof_path, cache, out, K, zk)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 3, len(a) > 4 and a[4] == "zk", a[5] if len(a) > 5 else None)
