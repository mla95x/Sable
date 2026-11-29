"""Qwen3 rows of paper-zk tab:acc-summary from campaign q17 (this machine) and its GLM-machine part (acc_glm/).

Inputs (all logged runs of the q17 code, e1de4e5 / acc-shard 602ec1c, code id 90f0a54dd1878a63):
  acc/{q3,a3b}/acc_bf16_{wiki.npz,wiki.json,mmlu.json,gsm8k.json}, acc/{q3,a3b}/acc_fo_{wiki.npz,wiki.json}, acc/q3/acc_fo_mmlu.json
  acc_glm/p2_q3_gsm8k_fo/acc_fo_gsm8k.json, acc_glm/p2_a3b_mmlu_fo/acc_fo_mmlu.json,
  acc_glm/p2_a3b_gsm8k_fo_split/acc_fo_gsm8k.json (merged shards, scripts/acc_merge.py)
WikiText-2: 145 windows of 2,047 scored tokens; perplexity exp(mean NLL), its standard error by the delta method over the
windows; excess over BF16 paired by window.  Tasks: binomial standard errors.  FP8 is not re-measured (Sable paper)."""
import json
import os
import sys
import numpy as np

Q = "/home/moonmath/zkbench/q17"
T = 296815 / 145


def wiki(m):
    b = np.load(f"{Q}/acc/{m}/acc_bf16_wiki.npz")["window_nll"] / T
    f = np.load(f"{Q}/acc/{m}/acc_fo_wiki.npz")["window_nll"] / T
    for v, x in (("bf16", b), ("fo", f)):
        r = json.load(open(f"{Q}/acc/{m}/acc_{v}_wiki.json"))["ppl"]
        assert abs(np.exp(x.mean()) - r) < 1e-9 * r, (m, v)          # the windows reproduce the logged perplexity
    W = len(b)
    se = lambda x: np.exp(x.mean()) * x.std(ddof=1) / np.sqrt(W)
    d = f - b
    ex = np.exp(d.mean()) - 1
    return dict(bf16=(np.exp(b.mean()), se(b)), fo=(np.exp(f.mean()), se(f)),
                excess=(100 * ex, 100 * (1 + ex) * d.std(ddof=1) / np.sqrt(W)))


def task(path):
    r = json.load(open(path))
    p, n = r["acc"], r["n"]
    return 100 * p, 100 * np.sqrt(p * (1 - p) / n), n


def r1(x):
    return f"{np.floor(x * 10 + 0.5) / 10:.1f}"


def main():
    src = {"q3": {"mmlu_fo": f"{Q}/acc/q3/acc_fo_mmlu.json", "gsm8k_fo": f"{Q}/acc_glm/p2_q3_gsm8k_fo/acc_fo_gsm8k.json"},
           "a3b": {"mmlu_fo": f"{Q}/acc_glm/p2_a3b_mmlu_fo/acc_fo_mmlu.json",
                   "gsm8k_fo": f"{Q}/acc_glm/p2_a3b_gsm8k_fo_split/acc_fo_gsm8k.json"}}
    for m, name in (("q3", "Qwen3-32B"), ("a3b", "Qwen3-30B-A3B")):
        w = wiki(m)
        mb, mf = task(f"{Q}/acc/{m}/acc_bf16_mmlu.json"), task(src[m]["mmlu_fo"])
        gb = task(f"{Q}/acc/{m}/acc_bf16_gsm8k.json")
        gf = task(src[m]["gsm8k_fo"]) if os.path.exists(src[m]["gsm8k_fo"]) else None
        assert mb[2] == mf[2] == 14042 and gb[2] == 1319 and (gf is None or gf[2] == 1319)
        print(f"% {name}")
        print(f"{name} & BF16 & \\({w['bf16'][0]:.3f}\\ ({w['bf16'][1]:.2f})\\) & & \\({r1(mb[0])}\\ ({r1(mb[1])})\\) & "
              f"\\({r1(gb[0])}\\ ({r1(gb[1])})\\) \\\\")
        print(f"& \\(\\FO\\) & \\({w['fo'][0]:.3f}\\ ({w['fo'][1]:.2f})\\) & \\(+{w['excess'][0]:.2f}\\ ({w['excess'][1]:.2f})\\) & "
              f"\\({r1(mf[0])}\\ ({r1(mf[1])})\\) & " + (f"\\({r1(gf[0])}\\ ({r1(gf[1])})\\)" if gf else "PENDING") + " \\\\")
        print(f"%   raw: wiki {w}; mmlu bf16 {mb[:2]} fo {mf[:2]}; gsm8k bf16 {gb[:2]} fo {gf[:2] if gf else None}")
        print(f"%   deltas: mmlu {mf[0] - mb[0]:+.2f} points, gsm8k " + (f"{gf[0] - gb[0]:+.2f} points" if gf else "pending"))


if __name__ == "__main__":
    sys.exit(main())
