"""The statement kept private past layer 1 (zk/recur/stmtmap.py), on tiny-model Poseidon2 main proofs A and B
(scripts/zk_tiny_glm.py), two sequences (clients) per batch: layer 1 takes the statement as public input,
layer 2 checks layer 1's statement columns in the circuit and publishes the commitments of the statement's
head and of each sequence, and each client gets a zero-knowledge proof of layer 2's verifier that publishes
the head's commitment and its own sequence's.  Checks: each client's proof verifies against its own
sequence only; the layer-2 and zero-knowledge circuits are the same for A and B; a layer-1 proof of B
bound to A's statement fails in layer 2.  Runs with
ZK_HASH=poseidon2."""
import os
import subprocess
import sys


def _run():
    import hashlib
    from scripts import l1_models_glm as LM, zk_tiny_glm as Z
    M = LM.model("qwen2")
    A = LM.make(M, 2, bytes(32), LM.BITS["qwen2"])
    B = LM.make(M, 7, bytes(range(32)), LM.BITS["qwen2"])
    LM._cpu(M)
    ap, plan = Z.layer1(M, A)
    rb = Z.chain(ap, plan, B)
    for q, (msgs, K) in rb.items():
        assert Z.final(msgs, K, *Z.client(B, q))
        for wrong in [Z.client(B, 1 - q), Z.client(A, q)]:
            try:
                Z.final(msgs, K, *wrong)
                raise AssertionError("accepted another sequence")
            except ValueError:
                pass
    print("each client's proof verifies against its own sequence only")
    ra = Z.chain(ap, plan, A)
    h = lambda vk: hashlib.sha256(repr(sorted((k, bytes(b"".join(v)) if isinstance(v, list) else repr(v))
                                              for k, v in vk.items())).encode()).hexdigest()
    assert h(ra[0][1]["vk2"]) == h(rb[0][1]["vk2"]) and all(ra[q][1]["vk"] == rb[q][1]["vk"] for q in ra)
    print("layer-2 and zero-knowledge circuits are the same for both statements")
    try:
        Z.chain(ap, plan, B, claim=A)
        raise AssertionError("layer 2 accepted a layer-1 proof bound to another statement")
    except (ValueError, AssertionError) as e:
        assert "accepted" not in str(e), e
        print("layer-1 proof of B bound to A's statement: rejected in layer 2:", str(e)[:80])
    # a nonzero padding element of layer 1's public input (free without _pad_zero: layer 2 publishes commitments of the
    # head and the sequences only; the native layer-1 verifier ignores the padding) is rejected by layer 2
    try:
        Z.chain(ap, plan, B, xpad=1)
        raise AssertionError("layer 2 accepted a layer-1 public input with nonzero padding")
    except ValueError as e:
        assert "public input padding" in str(e), e
        print("nonzero padding of layer 1's public input: rejected in layer 2")
    from zk.recur_glm import stmtmap as SM, p2chip as PC   # control: no padding check, no coverage check
    pz, cv = SM.StatementMap._pad_zero, PC.coverage
    SM.StatementMap._pad_zero = lambda *a: None
    try:
        try:
            Z.chain(ap, plan, B, xpad=1)
            raise AssertionError("the coverage check let the unread padding through")
        except ValueError as e:
            assert "read by no check" in str(e), e
            print("without the padding check, the coverage check stops layer 2's record")
        PC.coverage = lambda plan, rt, report=False: []
        rp = Z.chain(ap, plan, B, xpad=1)
        assert all(Z.final(msgs, K, *Z.client(B, q)) for q, (msgs, K) in rp.items())
        print("control: without both checks the nonzero padding passes every layer")
    finally:
        SM.StatementMap._pad_zero, PC.coverage = pz, cv


def test_zk_stmt():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _run()
    else:
        test_zk_stmt()
