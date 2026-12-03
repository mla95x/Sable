"""Cross-statement layer-1 records of the GLM verifier (as tests/test_rec_cross.py):
the tiny GLM model's layer 1 recorded from main proofs of three statements (two random prompts and a constant one)
must be the same circuit (scripts/layer1_cached._fingerprint), and the recorder must not refuse a constant
(ZK_ALG_CONST_OK unset: every untracked extension constant or const-const assertion raises, naming its call site).
Needs 2 GPUs and ZK_HASH=poseidon2:

  CUDA_VISIBLE_DEVICES=0,1 ZK_HASH=poseidon2 python -m tests.test_glm_rec_cross

Control: without the refusal the three fingerprints differ whenever a verifier value of the recorded proof
became a constant."""
import os
import sys


def main(specs=("tiny", "tiny:7", "tinyc:5")):
    assert os.environ.get("ZK_HASH") == "poseidon2" and os.environ.get("ZK_ALG_CONST_OK") != "1"
    from zk import glmdist as GD, ext
    from zk.recur_glm import trx
    from scripts.glm_layer1 import inputs, verifier, statement
    from scripts.layer1_cached_glm import _fingerprint
    fp = {}
    for name in specs:
        spec, rel, C_T, toks, targets = inputs(name)
        proof, _, _, _ = GD.prove(spec, 2, [0, 1])
        ext.CPU[0] = True
        try:
            rt = trx.record(verifier(spec, rel, C_T, toks, targets, proof, pin=True), statement=statement(toks, targets))
        finally:
            ext.CPU[0] = False
        fp[name] = _fingerprint(rt)
        print(name, fp[name], flush=True)
    assert len(set(fp.values())) == 1, fp
    print("GLM layer 1: three statements (two random prompts, one constant) record the same circuit")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("tiny", "tiny:7", "tinyc:5"))
