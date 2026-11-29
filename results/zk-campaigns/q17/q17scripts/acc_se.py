"""q17 part 2 summary: accuracy of F_O and BF16 from scripts/acc.py outputs, with paired standard errors.

usage: python -m q17scripts.acc_se ACCDIR   (ACCDIR/<model>/acc_{fo,bf16}_{wiki,mmlu,gsm8k}.json, acc_*_wiki.npz)
Run from Sable-gpubuild with SABLE_DATA / HF_HUB_CACHE set (the MMLU and GSM8K answers are re-read with scripts/acc.py's
own item lists; the model's tokenizer is not needed).
  wiki   per window w (2,048 tokens, 2,047 scored): x_w = NLL_w / 2047; perplexity exp(mean x) with standard error
         exp(mean x) sd(x)/sqrt(W); paired d_w = x_w(F_O) - x_w(BF16): excess exp(mean d) - 1 with standard error
         exp(mean d) sd(d)/sqrt(W); greedy agreement
  mmlu   per question correct (pred == answer); accuracy with binomial standard error; paired d_i = c_i(F_O) - c_i(BF16):
         mean and sd(d)/sqrt(n); n10 (F_O only), n01 (BF16 only); McNemar z = (n10 - n01)/sqrt(n10 + n01)
  gsm8k  per problem correct as scripts/acc.py scores it (numeric match of gsm8k_pred within 1e-6); same paired
         statistics; F_O-undefined problems
The Sable paper's Qwen3 values (paper-zk tab:acc-summary) are printed for comparison."""
import json
import math
import os
import re
import sys
import numpy as np

PAPER = {"q3": dict(bf16=dict(ppl=7.444, mmlu=81.8, gsm8k=93.9), fo=dict(ppl=7.933, mmlu=80.4, gsm8k=92.2)),
         "a3b": dict(bf16=dict(ppl=8.455, mmlu=79.6, gsm8k=92.7), fo=dict(ppl=8.618, mmlu=78.0, gsm8k=91.4)),
         "q25": dict(bf16=dict(ppl=5.151, mmlu=83.2, gsm8k=88.6), fo=dict(ppl=5.580, mmlu=81.8, gsm8k=88.0))}


def paired(cf, cb):
    cf, cb = np.asarray(cf, float), np.asarray(cb, float)
    n = len(cf)
    d = cf - cb
    n10, n01 = int(((cf == 1) & (cb == 0)).sum()), int(((cf == 0) & (cb == 1)).sum())
    return dict(n=n, acc_fo=100 * cf.mean(), se_fo=100 * math.sqrt(cf.mean() * (1 - cf.mean()) / n),
                acc_bf16=100 * cb.mean(), se_bf16=100 * math.sqrt(cb.mean() * (1 - cb.mean()) / n),
                diff=100 * d.mean(), se_diff=100 * d.std(ddof=1) / math.sqrt(n), n10_fo_only=n10, n01_bf16_only=n01,
                mcnemar_z=(n10 - n01) / math.sqrt(n10 + n01) if n10 + n01 else 0.0)


def gsm_ok(p, ans):
    return int(p != "" and abs(float(p) - float(ans)) < 1e-6) if re.fullmatch(r"-?\d+\.?\d*", p or "x") else 0


def main():
    root = sys.argv[1]
    from scripts import acc as sa
    res = {}
    for m in sorted(os.listdir(root)):
        d = os.path.join(root, m)
        if not os.path.isdir(d):
            continue
        r = res[m] = {}
        J = lambda v, t: json.load(open(f"{d}/acc_{v}_{t}.json")) if os.path.exists(f"{d}/acc_{v}_{t}.json") else None
        wf, wb = f"{d}/acc_fo_wiki.npz", f"{d}/acc_bf16_wiki.npz"
        if os.path.exists(wf) and os.path.exists(wb):
            a, b = np.load(wf), np.load(wb)
            xf, xb = a["window_nll"] / 2047.0, b["window_nll"] / 2047.0
            dd = xf - xb
            W = len(dd)
            r["wiki"] = dict(windows=W, ppl_fo=math.exp(xf.mean()), se_ppl_fo=math.exp(xf.mean()) * xf.std(ddof=1) / math.sqrt(W),
                             ppl_bf16=math.exp(xb.mean()), se_ppl_bf16=math.exp(xb.mean()) * xb.std(ddof=1) / math.sqrt(W),
                             excess_pct=100 * (math.exp(dd.mean()) - 1),
                             se_excess_pct=100 * math.exp(dd.mean()) * dd.std(ddof=1) / math.sqrt(W),
                             agree=float((a["preds"] == b["preds"]).mean()),
                             tokens=int(len(a["preds"])))
            for v in ("fo", "bf16"):
                j = J(v, "wiki")
                if j:
                    r["wiki"][f"acc_py_ppl_{v}"] = j["ppl"]
                    r["wiki"][f"top1_{v}"] = j["top1"]
        jf, jb = J("fo", "mmlu"), J("bf16", "mmlu")
        if jf and jb:
            items = sa.mmlu_items()
            ans = [it[1] for it in items]
            assert len(ans) == len(jf["preds"]) == len(jb["preds"])
            r["mmlu"] = paired([int(p == a) for p, a in zip(jf["preds"], ans)], [int(p == a) for p, a in zip(jb["preds"], ans)])
            r["mmlu"].update(macro_fo=100 * jf["macro_acc"], macro_bf16=100 * jb["macro_acc"])
        jf, jb = J("fo", "gsm8k"), J("bf16", "gsm8k")
        if jf and jb:
            items = sa.gsm8k_items()
            ans = [it[1] for it in items]
            r["gsm8k"] = paired([gsm_ok(p, a) for p, a in zip(jf["preds"], ans)], [gsm_ok(p, a) for p, a in zip(jb["preds"], ans)])
            r["gsm8k"].update(undefined_fo=jf.get("undefined"), gen_tokens_fo=jf.get("gen_tokens"),
                              gen_tokens_bf16=jb.get("gen_tokens"))
    json.dump(res, open(os.path.join(root, "summary.json"), "w"), indent=1)
    for m, r in res.items():
        P = PAPER.get(m, {})
        if "wiki" in r:
            w = r["wiki"]
            print(f"{m} wiki ({w['windows']} windows): F_O {w['ppl_fo']:.4f} ({w['se_ppl_fo']:.3f}) BF16 {w['ppl_bf16']:.4f} "
                  f"({w['se_ppl_bf16']:.3f}) excess {w['excess_pct']:+.2f}% ({w['se_excess_pct']:.2f}) agree {w['agree']:.4f}"
                  + (f" | paper F_O {P['fo']['ppl']} BF16 {P['bf16']['ppl']}" if P else ""))
        for t in ("mmlu", "gsm8k"):
            if t in r:
                x = r[t]
                print(f"{m} {t} (n={x['n']}): F_O {x['acc_fo']:.2f} ({x['se_fo']:.2f}) BF16 {x['acc_bf16']:.2f} ({x['se_bf16']:.2f}) "
                      f"diff {x['diff']:+.2f} ({x['se_diff']:.2f}) F_O only {x['n10_fo_only']} BF16 only {x['n01_bf16_only']} "
                      f"z {x['mcnemar_z']:+.2f}" + (f" | paper F_O {P['fo'][t]} BF16 {P['bf16'][t]}" if P else ""))


if __name__ == "__main__":
    main()
