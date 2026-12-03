"""q17 part 1: perplexity of F_O and BF16 at long windows (measurement wrapper; imports the repository, edits nothing).

usage (from <home>/Sable-gpubuild, PYTHONPATH=<home>/Sable-gpubuild:<home>/zkbench/q17,
SABLE_ARCH / SABLE_FO_MODEL / HF_HUB_CACHE / SABLE_DATA as in zkbench/q16/queue.sh):

  python -m q17scripts.ppl_long VARIANT OUTDIR JOB [JOB ...]
    VARIANT  fo   : F_O as the proofs prove it: zk.model.load_model, zk.model.forward (teacher-forced, the function
                    zk/llm.py decode() runs) and zk.model.final_logits on chunks of CHUNK positions; logits are
                    integers in units of 2^EZ = 2^-8 and are scaled by 2^EZ before log_softmax, as scripts/acc.py does
             bf16 : transformers, the Hugging Face weights (scripts/paths.hf_snapshot), torch.bfloat16, the decoder
                    stack once per window (no attention mask: causal), lm_head on chunks of CHUNK positions
    JOB      CORPUS:S[:NWIN]   CORPUS wiki (WikiText-2 raw test split, scripts/paths.wikitext2, the whole split
                               tokenized once, consecutive non-overlapping windows of S tokens, as scripts/acc.py's
                               wiki_ids with CTX = S) or pg19 (PG-19 test, emozilla/pg19-test in /huggingface_cache:
                               the first S tokens of each book with at least S tokens, in dataset order);
                               NWIN: only the first NWIN windows
             check:PKL[,PKL]       F_O only: the saved main-proof statements (q16/chains/<pair>.pkl): argmax of
                               final_logits(forward(tokens)) at the last NGEN positions must equal the proved targets

Per window (resumable: a window whose file exists is skipped), OUTDIR/<corpus>_<S>/w<idx>.npz holds nll (float32,
S - 1 per-token negative log-likelihoods, nats; positions 0 .. S-2 predict tokens 1 .. S-1, as scripts/acc.py),
pred (int32 greedy predictions), sum (float64 sum of nll), sec (wall time), undefined (F_O's prover-side domain check
failed: zk.model.WitnessError, the honest prover would abort; nll empty). OUTDIR/<corpus>_<S>/done.json when all
windows are present. Every number printed is also in the files."""
import glob
import json
import math
import os
import sys
import time
import numpy as np
import torch

from scripts import paths

CHUNK = int(os.environ.get("Q17_CHUNK", "2048"))
PG19 = os.environ.get("SABLE_PG19_GLOB", "/huggingface_cache/hub/datasets--emozilla--pg19-test/snapshots/*/data/*.parquet")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def windows(tok, corpus, S):
    if corpus == "wiki":
        ids = tok(paths.wikitext2("test"))["input_ids"]
        return [ids[i:i + S] for i in range(0, len(ids) - S + 1, S)], dict(tokens=len(ids))
    if corpus == "pg19":
        import pyarrow.parquet as pq
        fs = sorted(glob.glob(PG19))
        assert len(fs) == 1, fs
        t = pq.read_table(fs[0])
        texts, names = t.column("text").to_pylist(), t.column("short_book_title").to_pylist() \
            if "short_book_title" in t.column_names else [str(i) for i in range(t.num_rows)]
        out, books = [], []
        for b, (txt, nm) in enumerate(zip(texts, names)):
            ids = tok(txt)["input_ids"]
            if len(ids) >= S:
                out.append(ids[:S])
                books.append(b)
        return out, dict(file=fs[0], books=len(texts), books_used=books)
    raise SystemExit(f"unknown corpus {corpus}")


class FO:
    def __init__(self):
        from zk import model as mdl
        self.mdl = mdl
        t0 = time.time()
        self.M = mdl.load_model(paths.fo_model())          # layers on the GPU (same function as layers_on="cpu")
        log(f"F_O loaded from {paths.fo_model()} in {time.time() - t0:.0f}s")

    @torch.no_grad()
    def hidden(self, toks):
        mdl = self.mdl
        with mdl.deferred_checks():
            h = mdl.forward(self.M, toks)
        return h

    @torch.no_grad()
    def logits(self, h):                                   # float logits (nats scale) of rows h
        mdl = self.mdl
        with mdl.deferred_checks():
            z = mdl.final_logits(self.M, h)
        return z.to(torch.float32) * (2.0 ** mdl.EZ)

    @torch.no_grad()
    def argmax_int(self, h):                               # integer argmax, as zk.model.sample(theta = 0)
        mdl = self.mdl
        with mdl.deferred_checks():
            z = mdl.final_logits(self.M, h)
        return torch.argmax(z, dim=1)


class BF16:
    def __init__(self):
        from transformers import AutoModelForCausalLM
        t0 = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(paths.hf_snapshot(), dtype=torch.bfloat16).cuda().eval()
        log(f"BF16 loaded from {paths.hf_snapshot()} in {time.time() - t0:.0f}s, attention "
            f"{getattr(self.model.config, '_attn_implementation', '?')}")

    @torch.no_grad()
    def hidden(self, toks):
        return self.model.model(toks).last_hidden_state[0]

    @torch.no_grad()
    def logits(self, h):
        return self.model.lm_head(h).float()


def run_windows(m, variant, wins, outd, nwin):
    os.makedirs(outd, exist_ok=True)
    n = len(wins) if nwin is None else min(nwin, len(wins))
    for i in range(n):
        f = os.path.join(outd, f"w{i:04d}.npz")
        if os.path.exists(f):
            continue
        w = wins[i]
        S = len(w)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        toks = torch.tensor([w], dtype=torch.int64, device="cuda")
        undefined, msg = False, ""
        nll, pred = [], []
        try:
            h = m.hidden(toks)
            for a in range(0, S - 1, CHUNK):
                b = min(S - 1, a + CHUNK)
                lg = m.logits(h[a:b])
                tgt = toks[0, a + 1:b + 1]
                lp = torch.log_softmax(lg, dim=-1)
                nll.append((-lp.gather(1, tgt.view(-1, 1))[:, 0]).cpu())
                pred.append(lg.argmax(dim=-1).to(torch.int32).cpu())
                del lg, lp
            del h
        except Exception as e:                             # noqa: BLE001
            if type(e).__name__ != "WitnessError":
                raise
            undefined, msg = True, str(e)
        sec = time.time() - t0
        nl = torch.cat(nll).numpy().astype(np.float32) if nll else np.zeros(0, np.float32)
        pr = torch.cat(pred).numpy() if pred else np.zeros(0, np.int32)
        s = float(nl.astype(np.float64).sum())
        tmp = f + ".tmp.npz"
        np.savez(tmp, nll=nl, pred=pr, sum=s, sec=sec, undefined=undefined, msg=msg, S=S)
        os.replace(tmp, f)
        top1 = float((pr == np.array(w[1:], dtype=np.int32)).mean()) if len(pr) else float("nan")
        log(f"{variant} {os.path.basename(outd)} window {i + 1}/{n}: " +
            (f"UNDEFINED ({msg})" if undefined else f"nll {s:.4f} ({s / (S - 1):.5f}/token, ppl {math.exp(s / (S - 1)):.4f}) "
             f"top1 {top1:.4f}") + f" {sec:.1f}s peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    return n


def summarize(outd, n):
    fs = [os.path.join(outd, f"w{i:04d}.npz") for i in range(n)]
    if not all(os.path.exists(f) for f in fs):
        return None
    rows = [np.load(f) for f in fs]
    und = [i for i, r in enumerate(rows) if bool(r["undefined"])]
    x = np.array([float(r["sum"]) / (int(r["S"]) - 1) for r in rows if not bool(r["undefined"])])
    res = dict(windows=n, undefined=und, tokens=int(sum(len(r["nll"]) for r in rows)),
               ppl=float(math.exp(x.mean())) if len(x) else None,
               se_ppl=float(math.exp(x.mean()) * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None,
               seconds=float(sum(float(r["sec"]) for r in rows)))
    json.dump(res, open(os.path.join(outd, "done.json"), "w"))
    return res


def proof_check(m, pkls):
    import pickle
    ok = True
    for p in pkls:
        d = pickle.load(open(p, "rb"))
        assert os.path.realpath(d["model"]) == os.path.realpath(paths.fo_model()), (d["model"], paths.fo_model())
        B, S, _, _, ngen = d["shape"]
        assert d["theta"] == 0
        tokens, targets = d["tokens"].cuda(), d["targets"].cuda()
        t0 = time.time()
        h = m.hidden(tokens).reshape(B, S, -1)
        y = m.argmax_int(h[:, S - ngen:].reshape(B * ngen, -1)).reshape(B, ngen)
        eq = bool(torch.equal(y, targets))
        ok &= eq
        log(f"proofcheck {os.path.basename(p)}: B={B} S={S} ngen={ngen}: argmax of F_O = proved targets: {eq} "
            f"({int((y == targets).sum())}/{B * ngen}) {time.time() - t0:.1f}s")
        del h
        torch.cuda.empty_cache()
    return ok


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    variant, outdir, jobs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths.hf_snapshot())
    m = FO() if variant == "fo" else BF16() if variant == "bf16" else None
    assert m is not None, variant
    rc = 0
    for job in jobs:
        if job.startswith("check:"):
            assert variant == "fo"
            ok = proof_check(m, job[6:].split(","))
            open(os.path.join(outdir, "proofcheck.txt"), "a").write(f"{time.strftime('%F %T')} {job} {ok}\n")
            rc |= 0 if ok else 2
            continue
        parts = job.split(":")
        corpus, S = parts[0], int(parts[1])
        nwin = int(parts[2]) if len(parts) > 2 else None
        outd = os.path.join(outdir, f"{corpus}_{S}")
        t0 = time.time()
        wins, meta = windows(tok, corpus, S)
        log(f"{corpus} S={S}: {len(wins)} windows ({meta if corpus == 'wiki' else {k: v for k, v in meta.items() if k != 'books_used'}}), "
            f"tokenized in {time.time() - t0:.0f}s")
        os.makedirs(outd, exist_ok=True)
        json.dump(dict(meta, windows_available=len(wins)), open(os.path.join(outd, "meta.json"), "w"))
        n = run_windows(m, variant, wins, outd, nwin)
        res = summarize(outd, n)
        log(f"RESULT {variant} {corpus}_{S} {json.dumps(res)}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
