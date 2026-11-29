"""Accuracy summary of the proved F_O (paper-zk, sec-eval "Accuracy of F_O"), from logged runs only.

Qwen2.5-32B-Instruct: F_O = zkbench/fo/llm_sumcheck_qwen32b_FO.pt (sha256 837c0afa..., the file the q16 proofs prove),
measured in zkbench/acc (2026-11-24/25): WikiText-2 (145 windows of 2,048 tokens, 296,815 predictions), MMLU (14,042),
GSM8K (1,319). BF16 and FP8 (W8A8 E4M3, per-tensor, simulated by quantize-dequantize in BF16) from the Sable paper's
logged runs (Sable-gpubuild/results: acc_{bf16,fp8}_{mmlu,gsm8k}.json, rev2026-10/acc/{bf16,fp8}.json). The script
checks that zkbench/acc's F_O outputs equal the Sable paper's F_O outputs item by item (they do: same function).
Standard errors: perplexity from the per-window NLL (all windows have 2,047 predictions; SE of the mean window NLL,
propagated through exp), the excess log perplexity paired over windows; task accuracies binomial, differences paired
(per-item correctness, SE of the mean paired difference).
Qwen3-32B and Qwen3-30B-A3B: the F_O files equal the first machine's (zkbench/acc/run.sh header), so their accuracy is
the Sable paper's Table tab:acc-qwen3 (per-window data on the first machine, not here; the paper's paired 95%
bootstrap intervals are quoted, no SE recomputed).
usage: python acc_summary_q16.py   (CPU only; reads the HF datasets cache for the gold answers)"""
import json, math, os, sys
os.environ.setdefault("HF_HUB_CACHE", "/home/moonmath/.cache/huggingface/hub")
os.environ.setdefault("SABLE_DATA", "/home/moonmath/.cache/huggingface")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
R = "/home/moonmath/Sable-gpubuild/results/"
A = "/home/moonmath/zkbench/acc/"
J = lambda p: json.load(open(p))

def wiki(name):
    p = A + f"wiki/{name}.json" if name in ("fo", "bf16") else R + f"rev2026-10/acc/{name}.json"
    d = J(p); return d

def mean_se(x):
    n = len(x); m = sum(x) / n
    return m, math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n)

out = {}
w = {n: wiki(n) for n in ("bf16", "fp8", "fo")}
assert J(A + "wiki/fo.json")["window_nll"] == J(R + "rev2026-10/acc/fo.json")["window_nll"]
T = w["bf16"]["tokens"]; nw = w["bf16"]["windows"]; tw = T / nw
assert tw == int(tw), "windows of unequal length"
for n, d in w.items():
    m, se = mean_se([v / tw for v in d["window_nll"]])
    out[f"ppl_{n}"] = (math.exp(m), math.exp(m) * se)          # delta method
    assert abs(math.exp(m) - d["ppl"]) < 1e-6
for n in ("fp8", "fo"):
    m, se = mean_se([(a - b) / tw for a, b in zip(w[n]["window_nll"], w["bf16"]["window_nll"])])
    out[f"dlogppl_{n}"] = (m, se)                               # excess log perplexity over BF16 (nats/token)
    out[f"excess_pct_{n}"] = (100 * (math.exp(m) - 1), 100 * math.exp(m) * se)

# tasks: gold answers from the datasets (as scripts/acc.py builds them)
import datasets
sys.path.insert(0, "/home/moonmath/Sable-gpubuild")
from scripts import paths
dm = datasets.load_dataset("cais/mmlu", "all", cache_dir=paths.datasets_cache("mmlu"))
gold_m = [ex["answer"] for ex in dm["test"]]
dg = datasets.load_dataset("openai/gsm8k", "main", cache_dir=paths.datasets_cache("gsm8k"))
gold_g = [e["answer"].split("####")[-1].strip().replace(",", "") for e in dg["test"]]
assert J(A + "acc_fo_mmlu.json")["preds"] == J(R + "acc_fo_mmlu.json")["preds"]
assert J(A + "acc_fo_gsm8k.json")["preds"] == J(R + "acc_fo_gsm8k.json")["preds"]
import re
def score(task, p, g):      # as scripts/acc.py: MMLU letter index; GSM8K numeric equality of the extracted number
    if task == "mmlu":
        return int(p == g)
    return int(p != "" and abs(float(p) - float(g)) < 1e-6) if re.fullmatch(r"-?\d+\.?\d*", p or "x") else 0
for task, gold in (("mmlu", gold_m), ("gsm8k", gold_g)):
    c = {}
    for n in ("bf16", "fp8", "fo"):
        p = J((A if n == "fo" else R) + f"acc_{n}_{task}.json")
        c[n] = [score(task, a, b) for a, b in zip(p["preds"], gold)]
        assert len(c[n]) == len(gold) and abs(sum(c[n]) / len(gold) - p["acc"]) < 1e-12, (n, task)
        acc = sum(c[n]) / len(gold); out[f"{task}_{n}"] = (100 * acc, 100 * math.sqrt(acc * (1 - acc) / len(gold)))
    for n in ("fp8", "fo"):
        m, se = mean_se([a - b for a, b in zip(c[n], c["bf16"])])
        b01 = sum(1 for a, b in zip(c[n], c["bf16"]) if a and not b); b10 = sum(1 for a, b in zip(c[n], c["bf16"]) if b and not a)
        out[f"{task}_d_{n}"] = (100 * m, 100 * se)
        out[f"{task}_disc_{n}"] = (b01, b10)                    # solved only by the variant / only by BF16
for k, v in out.items():
    print(f"{k:18s} " + " ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in v))
