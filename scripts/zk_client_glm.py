"""A client's verifier of its zero-knowledge final proof, with no input from the server beyond the proof and the key file.

  python -m scripts.zk_client_glm KEY.json DIGEST PROOF HEAD.hex SEQ.json

KEY.json    the final layer's key file for (model release, policy, shape, client position) (zk/recur/zkkey.py),
            from anywhere: only its digest is trusted
DIGEST      the key's digest (hex), from a trusted source: published with the model release, like h_circ
PROOF       the client's final proof (zk/proofio format, scripts/outer_cached_glm.py layer3.zk<q>.proof)
HEAD.hex    the statement head (llm.statement_head: model release, policy, shape), which the client knows
SEQ.json    the client's own sequence: {"x": prompt and reply tokens, "y": targets, "V": vocabulary size,
            "S": sequence length, "ngen": generated tokens, "policy": its policy (llm.Policy keywords: gmax,
            stop, theta, ctx_bound, autoregressive; tokenizer, template, hpre as hex)}; the policy must be the
            one the head encodes, and the sequence is checked against it (stopping rule, G_max, context bound)

Exit status 0 and "accept" when: the key file's key has the published digest, the final proof verifies under it,
its public input is the head's commitment and the client's own sequence commitment, and the sequence passes the
policy's checks (llm.check_sequence).  Anything else: "reject: <reason>", exit status 1."""
import json
import sys
import numpy as np
from zk import llm, proofio
from zk.field import P
from zk.recur_glm import zkl, zkkey


def verify(key_bytes, digest, proof_bytes, head, seq, floor=True):
    vk, vdoms, spec = zkkey.loads(key_bytes)
    if zkkey.digest(vk) != digest.strip().lower():
        raise ValueError("the key's digest differs from the published one")
    if floor:
        zkl.check_floor(vk)
    msgs = proofio.loads(proof_bytes)
    X = zkl.verify(zkl.transcript(msgs, hash=vk["hash"]), vdoms, vk, spec, expected_digest=digest.strip().lower())
    x, y = np.asarray(seq["x"], dtype=np.int64), np.asarray(seq["y"], dtype=np.int64)
    want = np.concatenate([llm.global_commit(head), llm.seq_commit(x, y)]).reshape(-1, 4)
    if not np.array_equal(np.asarray(X, dtype=np.int64) % P, want):
        raise ValueError("the proof is for another statement")
    policy = _policy(seq.get("policy", {}))
    pol = policy.encode()
    if head[:2] != b"Q|" or head[2:6] != len(pol).to_bytes(4, "little") or head[6:6 + len(pol)] != pol:
        raise ValueError("the head encodes another policy than the client's")
    llm.check_sequence(policy, seq["V"], seq["S"], seq["ngen"], x, y)
    return True


def _policy(p):
    kw = dict(p)
    for k in ("tokenizer", "template", "hpre"):
        if k in kw:
            kw[k] = bytes.fromhex(kw[k])
    if "stop" in kw:
        kw["stop"] = tuple(int(t) for t in kw["stop"])
    return llm.Policy(**kw)


def main(argv):
    key_f, digest, proof_f, head_f, seq_f = argv
    try:
        verify(open(key_f, "rb").read(), digest, open(proof_f, "rb").read(),
               bytes.fromhex(open(head_f).read().strip()), json.load(open(seq_f)))
    except Exception as e:                  # a malformed proof or key may raise anything: never accept on an error
        print(f"reject: {type(e).__name__}: {e}")
        return 1
    print("accept")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
