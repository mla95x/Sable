"""glmeval.Pipeline.generate (greedy generation on ranks, zk/glmdecode.py) equals one-process greedy decoding
with glm_model.forward on the tiny model.  python -m tests.test_glm_generate [gpu,gpu]"""
import os
import sys
import torch


def main():
    from zk import glmdist as GD, glmeval, glm_model as G
    spec = dict(kind="tiny", L="4", T=256, ngen=8)
    gpus = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1").split(",")]
    M, _, _, _ = GD.build_model(spec)
    g = torch.Generator().manual_seed(7)
    prompts = {i: torch.randint(0, M.cfg.V, (n,), generator=g).tolist() for i, n in enumerate((5, 37, 128, 130, 61))}
    pipe = glmeval.Pipeline(len(gpus), gpus, spec=spec)
    out = pipe.generate(prompts, 12, lambda i, t: False, group=2)
    pipe.close()
    for i, p in prompts.items():                       # reference: full forward per generated token
        toks = list(p)
        for _ in range(12):
            toks.append(int(G.forward(M, torch.tensor(toks).cuda())[-1].argmax()))
        assert out[i] == toks[len(p):], (i, out[i], toks[len(p):])
    print("pipeline greedy generation == full-forward greedy decoding (5 prompts, 12 tokens)")


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
