"""Layer 1 pins the GLM layout and LogUp chunk-assignment messages (docs/zk/assignment-pin.md).  Layer 1 is recorded
from an honest tiny GLM proof A; then the Poseidon2 chip's constraints (p2chip domains, trxchip.host_check) and the algebra chip's assertions
(algchip.node_values) are evaluated on the layer-1 witness of
  - honest B (another prompt): no failing constraint, no failing assertion;
  - B_assign: B proved with the assignment message's last byte XOR 1 (the coordinator sends the changed bytes, so
    the native transcript, every challenge and every later message are consistent with them; the ranks prove with
    the honest assignment);
  - B_layout: B proved with one digit of the layout message's "queries" value changed (sent, so re-signed likewise).
With the pins both forgeries fail at the pinned rows (p2limb or p2words, by the message's mode); control (a tree
without p2rec.pin_bytes, run with PYTHONPATH pointing at it): both show 0 failing constraints and 0
failing assertions (the bug); ZK_PIN_CONTROL=1 makes pin_bytes a no-op in this tree (the same control without a
second tree), and ZK_PIN_EXPECT=fixed|control refuses a run of the other kind (a PYTHONPATH that loaded the wrong zk).
The native verifier rejects both forgeries (checked).

  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 ZK_PIN_EXPECT=fixed python -m tests.test_glm_pin_bytes
  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 ZK_PIN_EXPECT=control ZK_PIN_CONTROL=1 python -m tests.test_glm_pin_bytes
  ZK_PIN_ONLY=B|assign|layout: only that witness's check (run the three at once on separate GPU pairs)
  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 python -m tests.test_glm_pin_bytes hash     # sha256 of the tiny main
        proof (run in this tree and in the base tree: equal hashes = main proofs byte-identical)"""
import hashlib
import sys
import numpy as np


def _proof(name, forge=None):
    import zk.transcript as T
    from zk import glmdist as GD, logup
    from scripts.glm_layer1 import inputs, statement, label_of
    spec, rel, C_T, toks, targets = inputs(name)
    o_sb, o_ab = T.Transcript.send_bytes, logup.Chunks.assign_bytes

    def sb(self, b=None):
        if forge == "layout" and b is not None and bytes(b).startswith(b"layout|"):
            b = bytes(b)
            k = b.index(b'"queries": ') + len(b'"queries": ')
            b = b[:k] + bytes([b[k] ^ 1]) + b[k + 1:]           # one digit of the PCS query count
        return o_sb(self, b)

    def ab(self):
        b = bytearray(o_ab(self))
        b[-1] ^= 1                                               # the last lookup's chunk index
        return bytes(b)
    T.Transcript.send_bytes = sb
    if forge == "assign":
        logup.Chunks.assign_bytes = ab
    try:
        proof, _, _, _ = GD.prove(spec, 2, [0, 1])
    finally:
        T.Transcript.send_bytes, logup.Chunks.assign_bytes = o_sb, o_ab
    return dict(spec=spec, rel=rel, C_T=C_T, toks=toks, targets=targets, proof=proof,
                label=label_of(rel, toks, targets), st=statement(toks, targets))


def hash_main():
    from zk import proofio
    p = _proof("tiny")
    print("tiny GLM main proof sha256", hashlib.sha256(proofio.dump_proof(p["proof"])).hexdigest())


def main():
    from zk import glmdist as GD, ext
    from zk.recur_glm import trx, p2rec, trxchip as X, algchip as AC, p2chip as PC
    from scripts.glm_layer1 import verifier
    from scripts.layer1_cached_glm import AlgData
    from zk import glmrelease
    import os
    if os.environ.get("ZK_PIN_CONTROL") == "1" and hasattr(p2rec, "pin_bytes"):
        p2rec.pin_bytes = lambda tr, b: None     # control in this tree: the base code's (no pins) behaviour
    fixed = hasattr(p2rec, "pin_bytes") and os.environ.get("ZK_PIN_CONTROL") != "1"
    want = os.environ.get("ZK_PIN_EXPECT")       # "fixed" / "control": refuse a run of the other kind
    assert want in (None, "fixed" if fixed else "control"), f"expected a {want} run, this tree is " \
        f"{'fixed' if fixed else 'control'} (zk loaded from {p2rec.__file__})"
    A = _proof("tiny")
    B, Ba, Bl = _proof("tiny:7"), _proof("tiny:7", "assign"), _proof("tiny:7", "layout")
    for name, p in (("B_assign", Ba), ("B_layout", Bl)):
        try:
            GD.verify(p["spec"], p["proof"], release=p["rel"], vmodel=dict(toks=p["toks"], targets=p["targets"]))
            raise AssertionError(f"the native verifier accepted {name}")
        except (ValueError, RuntimeError) as e:
            print(f"native verifier rejects {name}: {str(e)[:120]}")
    ext.CPU[0] = True
    rt = trx.record(verifier(A["spec"], A["rel"], A["C_T"], A["toks"], A["targets"], A["proof"], pin=True),
                    statement=A["st"])
    order = list(rt.sh.order)
    rt.vocab = int(glmrelease.config(A["rel"]).V)
    ap = AC.APlan(AlgData(rt.alg, A["st"]), rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    print(f"{'fixed' if fixed else 'CONTROL'}: pinned messages {len(plan.pinned)}")
    X.HOST[0] = True
    res = {}
    only = os.environ.get("ZK_PIN_ONLY")         # one witness per process (B, assign or layout): the three host
    cases = (("honest B", B), ("B_assign", Ba), ("B_layout", Bl))   # checks are independent, run them at once
    if only:
        cases = tuple(c for c in cases if c[0] == {"B": "honest B", "assign": "B_assign", "layout": "B_layout"}[only])
    for name, p in cases:
        msgs = p2rec.flatten(p["proof"], order)
        W = PC.witness(plan, msgs, p["label"])
        doms = PC.domains(plan, W, p["label"])
        fails, _ = X.host_check(doms)                    # constraints (lookups need the algebra chip)
        _, bad = AC.node_values(ap, msgs, W["draws"], W["qs"], statement=p["st"])
        pins = {(d.name, len(d.constraints) - 1) for d in doms if d.name in ("p2limb", "p2words")
                and any(c.name == "pin" for c in d.cols)}  # the pin constraint is each domain's last
        where = sorted({f for f in fails if f in pins})
        print(f"  {name}: {len(fails)} failing constraints {sorted(set(fails))[:6]}, at pin constraints {where}, "
              f"{len(bad)} failing assertions")
        res[name] = (fails, bad, where)
    if "honest B" in res:
        assert not res["honest B"][0] and not res["honest B"][1], "honest proof rejected"
    for name in ("B_assign", "B_layout"):
        if name not in res:
            continue
        fails, bad, where = res[name]
        if fixed:
            assert where, f"{name} not caught at the pin constraints"
        else:
            assert not fails and not bad, f"control: {name} was caught"
    if only:
        print(f"{'fixed' if fixed else 'CONTROL'} ({only} only): {', '.join(res)} as expected")
        return
    print("fixed: both forgeries fail at the pinned rows" if fixed else
          "CONTROL: both forgeries pass layer 1's constraints and assertions (bug reproduced)")


if __name__ == "__main__":
    hash_main() if sys.argv[1:] == ["hash"] else main()
