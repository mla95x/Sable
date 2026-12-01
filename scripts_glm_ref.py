"""Float reference of GLM-5.3-Flash on wikitext-2 (CPU): next-token NLL of one window.

usage: python scripts_glm_ref.py S [out.pt]
Saves tokens, logits and the per-layer residual RMS to out.pt (default glm_ref_S.pt).
The checkpoint directory is SABLE_GLM_REF_MODEL (zk/glm_ref.py); the WikiText-2 file is wiki_parquet()."""
import os
import sys
import time
import torch
import pandas as pd
from zk import glm_ref as R

# the WikiText-2 raw test split at the dataset revision of the measured runs (the GLM calibration stream and
# every prompt window are tokens of this file)
WIKI_REPO, WIKI_REV = "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def wiki_parquet():
    """SABLE_WIKI_PARQUET if set, else the file from the Hugging Face hub cache (downloaded once)."""
    p = os.environ.get("SABLE_WIKI_PARQUET")
    if p:
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(WIKI_REPO, WIKI_FILE, repo_type="dataset", revision=WIKI_REV)


def wiki_tokens(S, offset=0):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(R.CKPT + "/tokenizer.json")
    text = "".join(pd.read_parquet(wiki_parquet())["text"].tolist())
    ids = tok.encode(text[:200000]).ids
    return torch.tensor(ids[offset:offset + S])


def main():
    S = int(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else f"glm_ref_{S}.pt"
    torch.set_num_threads(96)
    cfg = R.GLM53
    get = R.ckpt_get(R.Ckpt())
    toks = wiki_tokens(S)
    t0 = time.time()
    X = R.embed(cfg, get, toks)
    stats = []
    for l in range(cfg.L):
        X = R.layer(cfg, get, l, X)
        stats.append((X.pow(2).mean().sqrt().item(), X.abs().max().item()))
        print(f"layer {l}: rms {stats[-1][0]:.3f} max {stats[-1][1]:.1f}  {time.time() - t0:.0f}s", flush=True)
    z = R.head(cfg, get, X)
    nll = torch.nn.functional.cross_entropy(z[:-1].float(), toks[1:])
    print(f"S={S} nll {nll.item():.4f} ppl {nll.exp().item():.2f}")
    torch.save(dict(tokens=toks, logits=z.to(torch.bfloat16), stats=stats), out)


if __name__ == "__main__":
    main()
