"""Query levels after the list-size correction (docs/spec-2026-11-24-list-size.md): the commitments are analysed in the
unique-decoding regime, with 177 queries at rate 1/2 (main proof, layers 1-2) and 89 at rate 1/8 (final layer). Each
verifier rejects a proof opened at the old Johnson-regime count (153 / 51), which a verifier at the old count accepts
(control). Layers 1-2 bind their parameters through the transcript label (rule 8): a proof under a label with other
parameters, or another layer's label, is rejected. Tiny model and synthetic protocol; runs on the GPU."""
import math


def test_query_terms():
    from zk import gpcs
    from zk.recur import zkpcs
    assert gpcs.QUERIES == 177 and zkpcs.R == 3 and zkpcs.QUERIES == 89
    for rate, q, pow_bits in ((1 / 2, gpcs.QUERIES, 29.98), (1 / 8, zkpcs.QUERIES, 30.0)):
        bits = -q * math.log2((1 + rate) / 2) + pow_bits         # per query 1 - delta, delta < (1 - rate) / 2
        assert bits >= 103.3, (rate, q, bits)


def test_main_proof_queries():
    import torch
    from zk import llm
    from scripts import l1_models as L
    M = L.model("qwen2")
    bits = L.BITS["qwen2"] or llm.block_bits(M.cfg)
    sh = llm.Shp(M.cfg, L.B_, L.S_, *bits, L.NGEN)
    cw = llm.weights_digest(M, sh)
    pr = torch.randint(0, M.cfg.V, (L.B_, L.S_), generator=torch.Generator().manual_seed(3))
    tokens, targets = llm.greedy_decode(M, pr.cuda(), L.NGEN)
    salt = bytes([9]) * 32

    def ver(msgs, **kw):
        try:
            return llm.verify(M, sh, tokens, targets, msgs, C_W=cw, salt=salt, **kw)
        except (ValueError, AssertionError, IndexError):
            return False
    good = llm.prove(M, sh, tokens, targets, C_W=cw, salt=salt)
    assert ver(good)
    old = llm.prove(M, sh, tokens, targets, C_W=cw, salt=salt, queries=153)
    assert not ver(old), "a proof with 153 queries passed the 177-query verifier"
    assert ver(old, queries=153)                                              # control: the old count accepts it
    print("main proof: 177 queries required; a 153-query proof is rejected (accepted at the old count)")


def test_layer_queries_and_label():
    from zk.transcript import Transcript
    from zk.recur import layer
    from tests.test_layer1 import build
    doms, vdoms = build()
    vk = layer.setup(doms, writer_check=False)  # GLM finding F1 (docs/spec-2026-11-29-k8-qwen.md section 5): the BLAKE3 draw writer is refused by writers.check
    sc = layer.statement_cols(doms)

    def run(lab_p, lab_v, kw_p, kw_v):
        tr = Transcript(lab_p, 4)
        layer.prove(tr, doms, **kw_p)
        try:
            return layer.verify(Transcript(lab_v, 4, msgs=tr.msgs), vdoms, vk, sc, **kw_v)
        except (ValueError, AssertionError, IndexError):
            return False
    lab = layer.label(b"layer1")
    assert b"q177" in lab and b"lg14" in lab
    assert run(lab, lab, {}, {})
    old = layer.label(b"layer1", queries=153)
    assert not run(old, lab, dict(queries=153), {}), "a 153-query layer proof was accepted"
    assert run(old, old, dict(queries=153), dict(queries=153))                # control: at the old count it verifies
    try:                                                                      # a label that misstates the parameters
        run(old, lab, {}, {})
        raise AssertionError("prove accepted a label that does not match its parameters")
    except ValueError:
        pass
    assert not run(layer.label(b"outer"), lab, {}, {}), "a proof under another layer's label was accepted"
    print("layers: 177 queries required; labels bind the parameters and the layer")
    test_bare_role_refused(doms, vdoms, vk, sc)


def test_bare_role_refused(doms=None, vdoms=None, vk=None, sc=None):
    """2026-11-26 (q16): scripts/outer_cached.py proved layer 1 under the bare role b"layer1" and verified it under
    label(b"layer1"), so every pair's layer-2 record failed ("LogUp grinding"). A bare layer role is now refused by
    prove and by verify; another bare label (tests' synthetic protocols) is still accepted. Control: the code before
    the fix (0313ecb) proves under the bare role without complaint."""
    from zk.transcript import Transcript
    from zk.recur import layer
    if doms is None:
        from tests.test_layer1 import build
        doms, vdoms = build()
        vk, sc = layer.setup(doms, writer_check=False), layer.statement_cols(doms)   # F1, as above
    tr = Transcript(layer.label(b"layer1"), 4)
    layer.prove(tr, doms)
    for bare in layer.ROLES:
        for side in ("prove", "verify"):
            try:
                if side == "prove":
                    layer.prove(Transcript(bare, 4), doms)
                else:
                    layer.verify(Transcript(bare, 4, msgs=tr.msgs), vdoms, vk, sc)
            except ValueError as e:
                assert "bare layer role" in str(e), e
                continue
            raise AssertionError(f"{side} accepted the bare label {bare!r}")
    layer.prove(Transcript(b"toy-protocol", 4), doms)                        # not a layer role: allowed
    print("layers: a bare layer role is refused by prove and verify")


def test_final_layer_floor():
    from zk.recur import zkl, zkpcs
    good = {"params": dict(queries=zkpcs.QUERIES, grind=30, R=zkpcs.R, logup_grind=14, nbeta=1)}
    zkl.check_floor(good)
    for k, v in (("queries", 51), ("grind", 29), ("logup_grind", 13)):
        try:
            zkl.check_floor({"params": dict(good["params"], **{k: v})})
            raise AssertionError(f"a final-layer key with {k} = {v} passed the floor")
        except ValueError:
            pass
    print("final layer: keys below 89 queries (the Johnson-regime 51 included) are refused")


if __name__ == "__main__":
    test_query_terms()
    test_final_layer_floor()
    test_layer_queries_and_label()                                            # includes test_bare_role_refused
    test_main_proof_queries()
    print("ok")
