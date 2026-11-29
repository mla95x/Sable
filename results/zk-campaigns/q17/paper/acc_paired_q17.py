"""Paired differences F_O - BF16 per item (Qwen3, campaign q17 and its GLM part): GSM8K problems and MMLU questions,
scored as scripts/acc.py scores them, checked against each result's logged accuracy.
run: cd <acc-shard worktree> && PYTHONPATH=. SABLE_DATA=~/.cache/huggingface python acc_paired_q17.py"""
import json, re
import numpy as np
import scripts.acc as A

Q = "/home/moonmath/zkbench/q17"
gold = [a for _, a in A.gsm8k_items()]
ans = [a for _, a, _ in A.mmlu_items()]


def ok_gsm(preds):
    return np.array([int(p != "" and abs(float(p) - float(g)) < 1e-6) if re.fullmatch(r"-?\d+\.?\d*", p or "x") else 0
                     for p, g in zip(preds, gold)])


def report(m, task, b, f, score):
    B, F = json.load(open(b)), json.load(open(f))
    ob, of = score(B["preds"]), score(F["preds"])
    assert abs(ob.mean() - B["acc"]) < 1e-12 and abs(of.mean() - F["acc"]) < 1e-12, (m, task)
    d = of - ob
    print(f"{m} {task}: bf16 {100 * ob.mean():.2f} fo {100 * of.mean():.2f} diff {100 * d.mean():+.2f} "
          f"se {100 * d.std(ddof=1) / np.sqrt(len(d)):.2f} only fo {int(((of == 1) & (ob == 0)).sum())} "
          f"only bf16 {int(((of == 0) & (ob == 1)).sum())}")


report("q3", "gsm8k", f"{Q}/acc/q3/acc_bf16_gsm8k.json", f"{Q}/acc_glm/p2_q3_gsm8k_fo/acc_fo_gsm8k.json", ok_gsm)
report("a3b", "gsm8k", f"{Q}/acc/a3b/acc_bf16_gsm8k.json", f"{Q}/acc_glm/p2_a3b_gsm8k_fo_split/acc_fo_gsm8k.json", ok_gsm)
mm = lambda preds: np.array([int(p == a) for p, a in zip(preds, ans)])
report("q3", "mmlu", f"{Q}/acc/q3/acc_bf16_mmlu.json", f"{Q}/acc/q3/acc_fo_mmlu.json", mm)
report("a3b", "mmlu", f"{Q}/acc/a3b/acc_bf16_mmlu.json", f"{Q}/acc_glm/p2_a3b_mmlu_fo/acc_fo_mmlu.json", mm)
