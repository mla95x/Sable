"""q17 part 1 summary: per model and window set, F_O and BF16 perplexity with standard errors over windows, and the
paired difference F_O - BF16 per window.

usage: python -m q17scripts.ppl_summary PPLDIR [OUT.json]
PPLDIR/<model>/{fo,bf16}/<corpus>_<S>/w*.npz (q17scripts.ppl_long).  Only windows present for both variants and
defined for F_O enter the paired statistics; missing or undefined windows are listed.

Per window w with n = S - 1 scored tokens, x_w = (sum of per-token NLL) / n (nats/token; equal n for all windows).
  perplexity     exp(mean_w x_w), standard error exp(mean x) * sd(x) / sqrt(W)   (delta method through exp)
  paired         d_w = x_w(F_O) - x_w(BF16): mean d (nats/token) and its standard error sd(d) / sqrt(W);
                 excess perplexity exp(mean d) - 1 (%), standard error 100 exp(mean d) sd(d) / sqrt(W)
  by position    mean per-token NLL of each variant in position bins of the window (positions 0-based of the
                 predicting token), pooled over windows, and the paired difference's mean and standard error over windows
  agreement      fraction of positions where F_O's and BF16's greedy predictions agree; top-1 of each."""
import glob
import json
import math
import os
import sys
import numpy as np

BINS = (0, 512, 2048, 4096, 8192, 16384)


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "w*.npz"))):
        out[int(os.path.basename(f)[1:5])] = np.load(f)
    return out


def summary(fo, bf, S, targets):
    common = sorted(set(fo) & set(bf))
    und = [i for i in common if bool(fo[i]["undefined"])]
    ids = [i for i in common if i not in und]
    W = len(ids)
    r = dict(windows_fo=len(fo), windows_bf16=len(bf), windows_paired=W, undefined_fo=und,
             missing=sorted(set(fo) ^ set(bf)), tokens_per_window=S - 1)
    if W < 2:
        return r
    xf = np.array([float(fo[i]["sum"]) / (S - 1) for i in ids])
    xb = np.array([float(bf[i]["sum"]) / (S - 1) for i in ids])
    d = xf - xb
    sq = math.sqrt(W)
    for name, x in (("fo", xf), ("bf16", xb)):
        r[f"ppl_{name}"] = math.exp(x.mean())
        r[f"se_ppl_{name}"] = math.exp(x.mean()) * x.std(ddof=1) / sq
        r[f"nll_{name}"] = x.mean()
    r["d_nll"] = d.mean()
    r["se_d_nll"] = d.std(ddof=1) / sq
    r["excess_pct"] = 100 * (math.exp(d.mean()) - 1)
    r["se_excess_pct"] = 100 * math.exp(d.mean()) * d.std(ddof=1) / sq
    r["windows_fo_worse"] = int((d > 0).sum())
    pf = np.stack([fo[i]["pred"] for i in ids])
    pb = np.stack([bf[i]["pred"] for i in ids])
    tg = np.stack([targets[i] for i in ids]) if targets is not None else None
    r["agree"] = float((pf == pb).mean())
    if tg is not None:
        r["top1_fo"] = float((pf == tg).mean())
        r["top1_bf16"] = float((pb == tg).mean())
    nf = np.stack([fo[i]["nll"] for i in ids]).astype(np.float64)
    nb = np.stack([bf[i]["nll"] for i in ids]).astype(np.float64)
    bins = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        if a >= S - 1:
            break
        b = min(b, S - 1)
        dw = nf[:, a:b].mean(1) - nb[:, a:b].mean(1)
        bins.append(dict(pos=[a, b], nll_fo=nf[:, a:b].mean(), nll_bf16=nb[:, a:b].mean(), d_nll=dw.mean(),
                         se_d_nll=dw.std(ddof=1) / sq))
    r["by_position"] = bins
    r["seconds_fo"] = float(sum(float(fo[i]["sec"]) for i in ids))
    r["seconds_bf16"] = float(sum(float(bf[i]["sec"]) for i in ids))
    return r


def main():
    root = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "summary.json")
    res = {}
    for md in sorted(glob.glob(os.path.join(root, "*", "fo"))):
        model = os.path.basename(os.path.dirname(md))
        for d in sorted(glob.glob(os.path.join(md, "*_*"))):
            if not os.path.isdir(d):
                continue
            name = os.path.basename(d)
            S = int(name.rsplit("_", 1)[1])
            fo, bf = load(d), load(os.path.join(root, model, "bf16", name))
            tg = None
            if fo:
                # targets: the window's tokens 1 .. S-1 are not stored; F_O and BF16 top-1 need them, so they are
                # recomputed from top-1 = (pred == token) only when the tokens file exists
                tf = os.path.join(d, "tokens.npy")
                if os.path.exists(tf):
                    t = np.load(tf)
                    tg = {i: t[i, 1:] for i in range(t.shape[0])}
            res[f"{model}/{name}"] = summary(fo, bf, S, tg)
    json.dump(res, open(out, "w"), indent=1, default=float)
    for k, r in res.items():
        if "ppl_fo" in r:
            print(f"{k:22s} W={r['windows_paired']:3d}  F_O {r['ppl_fo']:.4f} ({r['se_ppl_fo']:.4f})  BF16 "
                  f"{r['ppl_bf16']:.4f} ({r['se_ppl_bf16']:.4f})  excess {r['excess_pct']:+.2f}% ({r['se_excess_pct']:.2f})"
                  f"  d_nll {r['d_nll']:+.5f} ({r['se_d_nll']:.5f})  agree {r['agree']:.4f}"
                  + (f"  undefined {r['undefined_fo']}" if r["undefined_fo"] else ""))
            for b in r["by_position"]:
                print(f"    pos {b['pos'][0]:5d}-{b['pos'][1]:5d}: F_O {b['nll_fo']:.4f} BF16 {b['nll_bf16']:.4f} "
                      f"d {b['d_nll']:+.4f} ({b['se_d_nll']:.4f})")
        else:
            print(f"{k:22s} incomplete: {r}")


if __name__ == "__main__":
    main()
