"""The client's key file and verifier (zk/recur/zkkey.py, scripts/zk_client_glm.py) on the tiny two-client chain of
scripts/zk_tiny_glm.py: the key file round-trips exactly (same digest, same structure digest); the client accepts its
own proof with the published digest and its own sequence; it rejects another digest, a key file whose domains or
statement spec were changed (the structure digest), a sequence of another client, a sequence that fails the
policy's checks, and a truncated proof.  Runs with ZK_HASH=poseidon2."""
import json
import os
import subprocess
import sys


def _run():
    import numpy as np
    from scripts import l1_models_glm as LM, zk_tiny_glm as Z, zk_client_glm as C
    from zk import proofio
    from zk.recur_glm import zkkey, zkl
    M = LM.model("qwen2")
    A = LM.make(M, 2, bytes(32), LM.BITS["qwen2"])
    LM._cpu(M)
    ap, plan = Z.layer1(M, A)
    out = Z.chain(ap, plan, A)
    msgs, K = out[0]
    kb = zkkey.dumps(K["vk"], K["vdoms"], K["spec"])
    vk, vdoms, spec = zkkey.loads(kb)
    assert zkkey.digest(vk) == zkkey.digest(K["vk"]) and zkl.structure(vdoms, spec) == K["vk"]["struct"]
    dg = zkkey.digest(K["vk"])
    head, x, y = Z.client(A, 0)
    V, S, ng = A["sh"].cfg.V, A["sh"].S, A["sh"].ng
    seq = dict(x=[int(v) for v in x], y=[int(v) for v in y], V=V, S=S, ngen=ng, policy={})
    pb = proofio.dumps(msgs)
    assert C.verify(kb, dg, pb, head, seq, floor=False)
    print("client accepts its own proof with the published digest")

    def rejects(*a):
        try:
            C.verify(*a, floor=False)
        except Exception as e:
            print("  rejected:", type(e).__name__, str(e)[:90])
            return True
        return False
    body = json.loads(kb)
    bad_dom = json.loads(kb)
    di = next(i for i, d in enumerate(bad_dom["domains"]) if d["constraints"])
    bad_dom["domains"][di]["constraints"] = bad_dom["domains"][di]["constraints"][1:]
    bad_spec = json.loads(kb)
    bad_spec["spec"] = bad_spec["spec"][1:]
    _, x1, y1 = Z.client(A, 1)
    seq1 = dict(seq, x=[int(v) for v in x1], y=[int(v) for v in y1])
    seq_bad = dict(seq, y=list(seq["y"][:-2]) + [seq["y"][-1], seq["y"][-2]] if seq["y"][-1] != seq["y"][-2] else seq["y"])
    assert rejects(kb, "00" * 32, pb, head, seq)
    assert rejects(json.dumps(bad_dom).encode(), dg, pb, head, seq)
    assert rejects(json.dumps(bad_spec).encode(), dg, pb, head, seq)
    assert rejects(kb, dg, pb, head, seq1)
    assert rejects(kb, dg, proofio.dumps(msgs[:-1]), head, seq)
    assert body["digest"] == dg
    assert rejects(kb, dg, pb, head, dict(seq, policy=dict(gmax=ng + 1)))      # a policy the head does not encode
    try:                                       # the tiny keys' parameters (20 queries) are below the budget
        C.verify(kb, dg, pb, head, seq)
        raise AssertionError("a key below the soundness budget accepted")
    except ValueError as e:
        assert "below the soundness budget" in str(e), e
    print("another digest, changed domains or spec, another client's sequence, a truncated proof: rejected")


def test_zkkey():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _run()
    else:
        test_zkkey()
