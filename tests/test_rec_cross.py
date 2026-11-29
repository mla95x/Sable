"""Cross-statement records (2026-11-23 audit): layer 1 recorded from main proofs of different statements must be the
same circuit (scripts/layer1_cached._fingerprint: ops, constants, source pool, assertions, permutations, draws,
bits, grinds, roots, pins).  Tiny dense and MoE models with key blocks (KEYBLK = 7: nbb > 0, the 16K path where
lz_scale made a claim value a constant) and three statements: two random prompts and a constant one (duplicate key
tiles, where a column gather linked the wrong column).  Runs with ZK_HASH=poseidon2 on the GPU."""
import os
import subprocess
import sys


def _run(kind):
    import torch
    from zk import model, foattn, evalfo, llm
    model.KEYBLK = foattn.KEYBLK = evalfo.KEYBLK = 7
    from scripts import l1_models as L
    from scripts.layer1_cached import _fingerprint
    from zk.recur import trx, trxchip as X
    M = L.model(kind)
    bits = L.BITS[kind] or llm.block_bits(M.cfg)
    sh = llm.Shp(M.cfg, L.B_, L.S_, *bits, L.NGEN)
    cw = llm.weights_digest(M, sh)
    prompts = {"rand2": torch.randint(0, M.cfg.V, (L.B_, L.S_), generator=torch.Generator().manual_seed(2)),
               "rand7": torch.randint(0, M.cfg.V, (L.B_, L.S_), generator=torch.Generator().manual_seed(7)),
               "rep0": torch.full((L.B_, L.S_), 5, dtype=torch.int64)}
    proofs = {}
    for name, pr in prompts.items():
        tokens, targets = llm.greedy_decode(M, pr.cuda(), L.NGEN)
        salt = bytes([len(name)]) * 32
        msgs = llm.prove(M, sh, tokens, targets, C_W=cw, salt=salt)
        st = dict(x=[int(v) for v in tokens.reshape(-1).tolist()], y=[int(v) for v in targets.reshape(-1).tolist()])
        proofs[name] = (tokens.cpu(), targets.cpu(), msgs, salt, st)
    L._cpu(M)
    sh = llm.Shp(M.cfg, L.B_, L.S_, *bits, L.NGEN)       # a fresh shape: the prover's caches device tensors
    X.HOST[0] = True
    fp = {}
    for name, (tokens, targets, msgs, salt, st) in proofs.items():
        rt = trx.record(lambda: llm.verify(M, sh, tokens, targets, msgs, C_W=cw, salt=salt, cpu=True), statement=st)
        fp[name] = _fingerprint(rt)
    print(kind, fp, flush=True)
    assert len(set(fp.values())) == 1, fp
    print(f"{kind}: records of three statements (two random, one constant prompt) with key blocks are identical")


def test_rec_cross():
    for kind in ("qwen2", "moe"):
        env = dict(os.environ, ZK_HASH="poseidon2")
        subprocess.run([sys.executable, __file__, "run", kind], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        _run(sys.argv[2])
    else:
        test_rec_cross()
