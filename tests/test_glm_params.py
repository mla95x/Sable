"""The GLM main proof binds its soundness parameters (docs/zk/commitment-unique-decoding.md; every parameter bound
into the transcript): the layout message carries the commitment's queries / proof of work / class bounds, the lookup grinding
(glmproof.GRIND_LOOKUP), the LogUp chunk limit (logup.GLM_LIMIT) and the table rows, and the verifier rejects a proof
made under other values.  Needs 2 GPUs (tiny 2-rank proof, as tests/test_glm_binding.py).

  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 python -m tests.test_glm_params

Control (a verifier that does not bind them): the proof ground at 13 bits is accepted by the 12-bit verifier, and a
verifier with a larger chunk limit accepts the default proof."""
import copy
from zk import glmdist as GD, glmproof as GP, logup

SPEC = dict(kind="tiny", L="4", T=256, ngen=8)


def verify(proof):
    try:
        return GD.verify(SPEC, copy.deepcopy(proof))
    except ValueError as e:
        print("  rejected:", str(e)[:120])
        return False


def main():
    proof, _, _, _ = GD.prove(SPEC, 2, [0, 1])
    assert verify(proof), "honest proof rejected"
    # lookup grinding: the coordinator grinds (glmdist), so a patched constant makes a 13-bit proof
    g = GP.GRIND_LOOKUP
    GP.GRIND_LOOKUP = 13
    try:
        p13, _, _, _ = GD.prove(SPEC, 2, [0, 1])
    finally:
        GP.GRIND_LOOKUP = g
    assert not verify(p13), "a proof made with 13-bit lookup grinding passed the 12-bit verifier"
    # a verifier with another LogUp chunk limit (the proof's chunks fit both limits)
    lim = logup.GLM_LIMIT
    logup.GLM_LIMIT = (1 << 31) - (1 << 24)
    try:
        assert not verify(proof), "a proof made under another GLM_LIMIT accepted"
    finally:
        logup.GLM_LIMIT = lim
    print("GLM main proof: lookup grinding and chunk limit bound by the layout message")


if __name__ == "__main__":
    main()
