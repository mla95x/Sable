"""Outer layers: layer k + 1 proves that the verifier of layer k accepts (Poseidon2 main proofs).

Every layer proof starts with its public input X, (m, 4) field elements (layer.prove's pub):
  layer 1   X = digest of the main statement (binds it before any challenge)
  layer 2   X = layer 1's X, then the claims on layer 1's statement-dependent public columns
            (point and value per column), which layer 2 leaves to the final verifier
  layer 3+  X = the previous layer's X
Layer k + 1's circuit is the recorded verifier of layer k, followed by publish(): every value of X is
asserted equal to a public-input source ("p" limbs), so layer k + 1's statement columns are X at fixed
rows (algchip.pub_map), which layer k + 2's verifier evaluates in-circuit (layer.pub_mle).  From layer 3
on, the verified proof has the same shape at every layer, so the circuits repeat."""
import hashlib
import numpy as np
from ..field import P
from . import layer, trx, alg, p2chip as PC, algchip as AC, trxchip as X_

D = 4


def digest(stmt):
    """The main statement (bytes) as 2 F4 values of 30-bit limbs."""
    h = hashlib.sha256(b"sable-statement|" + bytes(stmt)).digest()
    w = np.frombuffer(h, dtype=np.uint32).astype(np.int64) & ((1 << 30) - 1)
    return w.reshape(2, D)


def record(verify_fn, check=None, rows=None):
    """Record verify_fn() (a layer.verify with pub=True, returning (X, deferred)) and publish its outputs:
    returns (the RecTranscript, the next layer's public input (m, 4), the layout of the deferred claims
    [(column, point length)]).  check(F, X, aux, deferred, digest): checks the deferred claims in the circuit (the
    statement private, zk/recur/stmtmap.py), verify_fn verifying layer 1 with aux; then only the digest
    of layer 1's public input is published and nothing is deferred, or, if check returns values (the
    statement's commitments, zk/recur/stmtmap.py), those.  rows: publish only these rows of X (a client's
    final proof: the head's commitment and its sequence's)."""
    from ..fe import fe
    F = fe(D)
    out = []

    def run():
        res = verify_fn()
        if check is not None:                  # layer 1 verified with aux: publish its digest
            X, deferred, dg, A = res
            pubs = check(F, X, A, deferred, dg)
            vals, deferred = (pubs if pubs is not None else [dg[:, 0], dg[:, 1]]), []
        else:
            X, deferred = res
            vals = [X[i] for i in (range(X.shape[0]) if rows is None else rows)]
        for _, pt, v in deferred:
            vals += [np.ascontiguousarray(pt[:, j]) for j in range(pt.shape[1])] + [v]
        vals = [F.c(v) for v in vals]
        alg.publish(vals)
        out.append(np.array([[int(x) % P for x in v] for v in vals], dtype=np.int64))
        out.append([(c, pt.shape[1]) for c, pt, _ in deferred])
    rt = trx.record(run)
    return rt, out[0], out[1]


def final_check(X, stmt, layout, stmt_cols):
    """The final verifier's check of the public input X of the last layer: the statement digest, and
    every deferred claim (layout: record's) against layer 1's statement columns stmt_cols (computed from
    the statement).  Returns True or raises ValueError."""
    from ..field import Ext
    E = Ext(D)
    X = np.asarray(X, dtype=np.int64) % P
    if X.shape[0] < 2 or not (X[:2] == digest(stmt)).all():
        raise ValueError("outer: the proof is for another statement")
    off = 2
    for col, n in layout:
        if off + n + 1 > X.shape[0]:
            raise ValueError("outer: public input too short")
        pt, v = X[off:off + n].T, X[off + n]
        off += n + 1
        if not E.eq(v, layer.sparse_mle(E, stmt_cols[col], pt)):
            raise ValueError(f"outer: statement column {col[0]}.{col[1]}")
    if off != X.shape[0]:
        raise ValueError("outer: public input length")
    return True


def build(rt, X, host=False):
    """Layer k + 1 from the recorded verifier of layer k: (prover domains, verifier domains, statement
    spec for layer.verify, (plan, ap)).  (plan, ap) depend only on the shape of the verified proof: with
    prepare() they build the next proof's domains by fill(), without recording it."""
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    doms, spec = fill(plan, ap, rt.msgs, X, host)
    return doms, vdomains(plan, ap), spec, (plan, ap)


def vdomains(plan, ap):
    """The verifier's domains of the layer (no column data)."""
    return PC.domains(plan) + AC.domains(ap)


class _Stmt:
    def __init__(self, statement):
        self.statement = statement


class _Ops:
    """The op DAG without the tracer's bookkeeping (what node_values reads; picklable)."""

    def __init__(self, g, statement):
        self.ops, self.asserts, self.lists, self.rt = g.ops, g.asserts, g.lists, _Stmt(statement)


def prepare(plan, ap, X):
    """The per-shape part of a built layer, (plan, ap) of build(), detached from its tracer: what fill()
    needs for every later proof of the shape (pickle it with cachefile.save)."""
    ap.g = _Ops(ap.g, {"pub": X.reshape(-1).tolist()})
    return dict(plan=plan, ap=ap)


def fill(plan, ap, msgs, X, host=False, gpu=False, skel=None, log=None):
    """A proof's domains and statement spec from the per-shape (plan, ap): the witness of the verified
    proof's messages msgs and the public input X (the record's, which a later proof computes from its
    statement, outer_cached._commits).  gpu: node values on the GPU and the algebra witness as lazy device
    columns (as layer 1's, dagdev / algchip.witness_gpu); skel: a directory with the layer's per-shape
    skeleton and fixed columns (l1prep), captured on the first call, from which the domains are assembled
    instead of built."""
    import time
    t, T = time.time(), []

    def lap(k):
        nonlocal t
        T.append(f"{k} {time.time() - t:.1f}s")
        t = time.time()
    st = {"pub": X.reshape(-1).tolist()}
    W = PC.witness(plan, msgs)
    lap("Poseidon2")
    if gpu:
        from .dagdev import evaluate_gpu, evaluate_prep
        if skel:                            # the DAG's per-shape arrays and levels kept in the skeleton directory
            V, bad = evaluate_prep(ap.g, skel, msgs, W["draws"], W["qs"], st, log=log)
        else:
            V, bad = evaluate_gpu(ap.g, msgs, W["draws"], W["qs"], st, keep=True, log=log)
        assert not bad, f"{len(bad)} failing assertions"
        lap("node values")
        WA = AC.witness_gpu(ap, V, W["draws"], statement=st)
    else:
        V, bad = AC.node_values(ap, msgs, W["draws"], W["qs"], st)
        assert not bad, f"{len(bad)} failing assertions"
        lap("node values")
        WA = AC.witness(ap, V, W["draws"], statement=st)
    del V
    lap("algebra")
    X_.HOST[0] = host
    try:
        if skel:
            import os
            from . import l1prep
            if not os.path.exists(os.path.join(skel, l1prep.SKEL)):
                l1prep.capture(plan, ap, W, WA, None, st, skel, log=lambda *a: None)
                lap("capture (once per shape)")
            doms = l1prep.assemble(plan, ap, W, WA, None, st, skel)
        else:
            doms = PC.domains(plan, W) + AC.domains(ap, WA, statement=st)
    finally:
        X_.HOST[0] = False
    lap("domains")
    if log:
        log("    [fill] " + ", ".join(T))
    spec = layer.statement_cols(doms)
    pm = AC.pub_map(ap)
    for key in [k for k in spec if k[0] == "algsrc"]:
        rows, k = pm.get(key, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        data = np.array(spec[key])
        data[rows] = 0
        if data.any():                      # raised: python -O drops asserts (review 2026-11-29)
            raise ValueError(f"statement column {key} holds more than the public input")
        spec[key] = (rows, k)
    return doms, spec
