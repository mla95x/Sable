"""zk/glmdecode.py: incremental F_O equals glm_model.forward bit for bit on the tiny model: a prompt at
once, then one token at a time across MLA pool and KDA chunk boundaries, steps of several tokens, and
several sequences of different lengths together.  python -m tests.test_glm_decode"""
import torch
from zk import glm_ref as R, glm_model as G, glmdecode as Dc


def main():
    cfg = R.tiny_cfg()
    get = R.random_get(cfg, device="cuda")
    g = torch.Generator().manual_seed(5)
    M = G.quantize(cfg, get, torch.randint(0, cfg.V, (256,), generator=g).cuda(), dev="cuda")
    full = lambda t: G.forward(M, t)[-1]
    # one sequence: prompt of 120 (the KDA chunk is 128), then single tokens to 300, checking every step
    toks = torch.randint(0, cfg.V, (300,), generator=g).cuda()
    dec = Dc.Decoder(M, 1)
    z = dec.extend([toks[:120]])[0]
    assert torch.equal(z, full(toks[:120])), "prompt"
    for t in range(120, 300):
        z = dec.extend([toks[t:t + 1]])[0]
        assert torch.equal(z, full(toks[:t + 1])), f"single token at {t}"
    print("one token at a time 120 -> 300: identical")
    # steps of several tokens, several sequences of different lengths at once
    seqs = [torch.randint(0, cfg.V, (n,), generator=g).cuda() for n in (290, 131, 257, 7)]
    dec = Dc.Decoder(M, len(seqs))
    pos = [3, 1, 128, 5]
    z = dec.extend([s[:p] for s, p in zip(seqs, pos)])
    for i, (s, p) in enumerate(zip(seqs, pos)):
        assert torch.equal(z[i], full(s[:p])), f"prompt of sequence {i}"
    steps = [37, 1, 5, 64, 2]
    for k in steps:
        nxt = [min(len(s), p + k) for s, p in zip(seqs, pos)]
        live = [i for i in range(len(seqs)) if nxt[i] > pos[i]]
        sub = Dc.Decoder.__new__(Dc.Decoder)
        sub.M, sub.caches = M, [dec.caches[i] for i in live]
        z = sub.extend([seqs[i][pos[i]:nxt[i]] for i in live])
        for j, i in enumerate(live):
            assert torch.equal(z[j], full(seqs[i][:nxt[i]])), f"sequence {i} at {nxt[i]}"
        pos = nxt
    print("multi-token steps, 4 sequences together: identical")


if __name__ == "__main__":
    main()
