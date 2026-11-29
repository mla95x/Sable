"""The LogUp chunk assignment is pinned in layer 1 (docs/spec-2026-11-27-assign-pin.md; harness finding 2026-11-27).

A cheating prover sends an assignment message with its last byte changed (XOR 1) and keeps the honest assignment for
its own bookkeeping, so the transcript absorbs the changed bytes and every later challenge is derived from them (the
harness's `assign` fault). The main verifier rejects the proof. Checks, on tiny dense and MoE models:
  T1 forgery: the layer-1 witness of the cheating proof, built from the structure recorded on an honest proof of another
     statement, fails a constraint of the pinned domain (limb or words); the honest proof of the same statement passes.
  T2 coverage: with the pin removed, the record stops at the coverage check (the assignment message is read by the
     sponge alone).
  Control (the code before the fix): with the pin and the coverage check removed, the cheating proof satisfies layer 1.
Proofs on the GPU; the checks in a host-only subprocess (as scripts/l1_models.py). Run with ZK_HASH=poseidon2."""
import os
import pickle
import subprocess
import sys
import tempfile


def _cheat_proof(M, seed, salt, bits):
    from zk import logup
    from scripts import l1_models as L
    orig = logup.Chunks.assign_bytes

    def flipped(self):
        b = bytearray(orig(self))
        b[-1] ^= 1
        return bytes(b)
    logup.Chunks.assign_bytes = flipped
    try:
        import zk.llm as llm
        verify = llm.verify
        llm.verify = lambda *a, **k: None              # make() verifies its proof: the cheating proof must not pass
        try:
            P = L.make(M, seed, salt, bits)
        finally:
            llm.verify = verify
    finally:
        logup.Chunks.assign_bytes = orig
    return P


def _prove(kind, d):
    import torch
    from zk import llm
    from scripts import l1_models as L
    M = L.model(kind)
    A = L.make(M, 2, bytes(32), L.BITS[kind])
    B = L.make(M, 7, bytes(range(32)), L.BITS[kind])
    C = _cheat_proof(M, 7, bytes(range(32)), L.BITS[kind])
    assert C["msgs"] != B["msgs"], "the fault was not applied"
    sh = llm.Shp(M.cfg, L.B_, L.S_, *(L.BITS[kind] or llm.block_bits(M.cfg)), L.NGEN)
    try:
        llm.verify(M, sh, C["tokens"].cuda(), torch.as_tensor(C["targets"]).cuda(), C["msgs"], C_W=C["cw"],
                   salt=bytes(range(32)))
        raise AssertionError("the main verifier accepted a proof with a changed chunk assignment")
    except (ValueError, AssertionError, IndexError, RuntimeError) as e:
        if "accepted a proof" in str(e):
            raise
        print(f"{kind}: main verifier rejects the cheating proof ({type(e).__name__}: {str(e)[:60]})", flush=True)
    for P in (A, B, C):
        P["bits"] = (P.pop("sh").cb, None)
    f = os.path.join(d, f"{kind}.pkl")
    pickle.dump(L._cpu(dict(M=M, A=A, B=B, C=C, bits=L.BITS[kind])), open(f, "wb"))
    return f


def _check(f, mode):
    """mode: pin (the fix), nopin (pin removed: the coverage check must stop the record), control (pin and coverage
    check removed: the old code)."""
    from zk import ext, llm
    from zk.recur import trx, trxchip as X, p2chip as PC, algchip as AC
    from scripts import l1_models as L
    d = pickle.load(open(f, "rb"))
    M, A = d["M"], d["A"]
    A["sh"] = llm.Shp(M.cfg, L.B_, L.S_, *(d["bits"] or llm.block_bits(M.cfg)), L.NGEN)
    X.HOST[0], ext.CPU[0] = True, True
    if mode in ("nopin", "control"):
        llm._pin_assign = lambda tr, i: None
    if mode == "control":
        PC.coverage = lambda plan, rt: None
    rt = trx.record(lambda: llm.verify(M, A["sh"], A["tokens"], A["targets"], A["msgs"], C_W=A["cw"], cpu=True),
                    statement=A["st"])
    ap = AC.APlan(rt.alg, rt)
    try:
        plan = PC.Plan(rt, ap.mval, ap.qbit)
    except ValueError as e:
        assert mode == "nopin" and "read by no check" in str(e), e
        print(f"RESULT nopin: record stopped by the coverage check ({str(e)[:110]})", flush=True)
        return
    assert mode != "nopin", "the coverage check let the unpinned assignment through"
    out = {}
    for name in ("B", "C"):
        P = d[name]
        W = PC.witness(plan, P["msgs"], P["label"])
        V, bad = AC.node_values(ap, P["msgs"], W["draws"], W["qs"], P["st"])
        WA = AC.witness(ap, V, W["draws"], statement=P["st"])
        fails, unb = X.host_check(PC.domains(plan, W, P["label"]) + AC.domains(ap, WA, statement=P["st"]))
        out[name] = (len(bad), list(fails), len(unb))
    i = getattr(rt, "assign_msg", None)
    form = "-" if i is None else ("halves (limb domain)" if i in plan.pinned_h else "words (words domain)")
    print(f"RESULT {mode}: assignment pinned as {form}; honest B {out['B']}, cheating C {out['C']}", flush=True)
    assert out["B"] == (0, [], 0), out["B"]
    if mode == "pin":
        assert any(n[0] in ("p2limb", "p2words") for n in out["C"][1]), f"the pin did not reject: {out['C']}"
    else:
        assert out["C"] == (0, [], 0), f"control: the old code was expected to accept the cheating proof: {out['C']}"


def test_assign_pin(kinds=("qwen2", "moe")):
    from zk.mhash import TR_P2
    if not TR_P2:                                  # the proofs must be Poseidon2 main proofs (layer 1 records those)
        subprocess.run([sys.executable, "-m", "tests.test_assign_pin", *kinds],
                       env=dict(os.environ, ZK_HASH="poseidon2"), check=True)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ZK_HASH="poseidon2")
    with tempfile.TemporaryDirectory() as d:
        for kind in kinds:
            f = _prove(kind, d)
            for mode in ("pin", "nopin", "control"):
                r = subprocess.run([sys.executable, "-m", "tests.test_assign_pin", "check", f, mode], env=env,
                                   capture_output=True, text=True)
                res = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
                print(f"{kind}: {res[-1] if res else r.stderr[-600:]}", flush=True)
                assert r.returncode == 0, f"{kind} {mode}: {r.stderr[-1500:]}"


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        _check(sys.argv[2], sys.argv[3])
    else:
        test_assign_pin(tuple(sys.argv[1:]) or ("qwen2", "moe"))
        print("ok")
