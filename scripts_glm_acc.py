"""Accuracy of the GLM-5.3-Flash F_O (zk/glmeval.py, the proven function) against the released FP8 model.

usage: python scripts_glm_acc.py VARIANT TASK [limit]
  VARIANT: fo (F_O on 8 cards, ZK_GPUS picks them), fp8 (the released checkpoint served by sglang at
           ACC_URL, default http://127.0.0.1:30000; the same token ids as F_O)
  TASK:    wiki (WikiText-2 test, windows of 2048 tokens over the first 32768: perplexity, top-1),
           mmlu (5-shot, test split, the next-token logits of " A".." D"), gsm8k (8-shot, greedy, at
           most 256 new tokens, exact match of the final number)
The task definitions are scripts_acc.py's (the dense model's evaluation).  Results go to
results/glm_acc_{VARIANT}_{TASK}.json; a run resumes from results/glm_ckpt_{VARIANT}_{TASK}.json."""
import json
import math
import os
import sys
import time
import re
import torch

# ACC_HF_HOME: an optional Hugging Face cache for the datasets, if HF_HOME is not writable
if os.environ.get("ACC_HF_HOME"):
    os.environ["HF_HOME"] = os.environ["ACC_HF_HOME"]
OUT = "results"
CTX, MAXTOK = 2048, 32768
BATCH_TOKENS = int(os.environ.get("ACC_BATCH_TOKENS", "32768"))


def tokenizer():
    from tokenizers import Tokenizer
    from zk import glm_ref as R
    return Tokenizer.from_file(R.CKPT + "/tokenizer.json")


def enc(tok, s):
    return tok.encode(s).ids


def wiki_windows(tok):
    import datasets
    d = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    ids = enc(tok, "".join(d["test"]["text"]))[:MAXTOK]
    return [ids[i:i + CTX] for i in range(0, len(ids) - CTX + 1, CTX)]


# the dense model's task definitions (scripts_acc.py), with the default dataset cache
def mmlu_items(limit=None):
    import datasets
    d = datasets.load_dataset("cais/mmlu", "all")
    dev = {}
    for ex in d["dev"]:
        dev.setdefault(ex["subject"], []).append(ex)

    def fmt(ex, ans=True):
        s = ex["question"].strip() + "\n"
        for L, c in zip("ABCD", ex["choices"]):
            s += f"{L}. {c}\n"
        return s + "Answer:" + (f" {'ABCD'[ex['answer']]}\n\n" if ans else "")
    items = []
    for ex in d["test"]:
        subj = ex["subject"]
        head = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        prompt = head + "".join(fmt(e) for e in dev[subj][:5]) + fmt(ex, ans=False)
        items.append((prompt, ex["answer"], subj))
    return items[:limit] if limit else items


def gsm8k_items(limit=None):
    import datasets
    d = datasets.load_dataset("openai/gsm8k", "main")
    shots = "".join(f"Question: {e['question']}\nAnswer: {e['answer']}\n\n" for e in list(d["train"])[:8])
    items = [(shots + f"Question: {e['question']}\nAnswer:", e["answer"].split("####")[-1].strip().replace(",", ""))
             for e in d["test"]]
    return items[:limit] if limit else items


def gsm8k_pred(text):
    text = text.split("Question:")[0]
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        s = m.group(1)
    else:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        s = nums[-1] if nums else ""
    s = s.replace(",", "").rstrip(".")
    return s


def failed(r):
    """A result of a sequence F_O could not evaluate (glmdist._layer_seqs_or_fail: outside its ranges)."""
    return isinstance(r, (tuple, list)) and len(r) == 3 and r[0] == "fail"


def batches_by_tokens(order, lens, cap):
    out, cur, n = [], [], 0
    for i in order:
        if cur and n + lens[i] > cap:
            out.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += lens[i]
    if cur:
        out.append(cur)
    return out


class Ckpt:
    """Per-item results of a run, saved after each batch (the machine may power off at any time)."""

    def __init__(self, variant, task):
        self.path = f"{OUT}/glm_ckpt_{variant}_{task}.json"
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}

    def has(self, i):
        return str(i) in self.d

    def get(self, i):
        return self.d[str(i)]

    def put(self, items):
        self.d.update({str(i): v for i, v in items})
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.d, f)
        os.replace(self.path + ".tmp", self.path)


# ------------------------------------------------------------------ models
class FOModel:
    """F_O on the cards' pipeline: score(seqs, score) for batches of token lists."""

    def __init__(self):
        from zk import glmeval
        gpus = [int(g) for g in os.environ.get("ZK_GPUS", "0,1,2,3,4,5,6,7").split(",")]
        self.pipe = glmeval.Pipeline(len(gpus), gpus)

    def run(self, jobs):
        """jobs: [(token lists, score)]; yields (job index, per-sequence scores)."""
        return self.pipe.run([([torch.tensor(s, dtype=torch.int64) for s in seqs], sc) for seqs, sc in jobs])

    def generate(self, prompts, ngen, stop, on_done):
        return self.pipe.generate(prompts, ngen, stop, group=int(os.environ.get("ACC_GROUP", "16")), on_done=on_done)


class FP8Model:
    """The released FP8 checkpoint in SGLang's offline engine (8-way tensor parallel; run with the
    sglang environment's python), fed the same token ids as F_O."""

    def __init__(self):
        import sglang as sgl
        from zk import glm_ref as R
        # SM120 (RTX PRO 6000): TileLang DSA kernels, no shared-expert fusion, bf16 KV, no DeepGEMM mHC prenorm
        # (HQ-runtime bench/glm53/configs.yaml, the configuration of its fp8_bf16 run)
        os.environ.setdefault("SGLANG_OPT_DEEPGEMM_HC_PRENORM", "0")
        self.eng = sgl.Engine(model_path=R.CKPT, tp_size=int(os.environ.get("ACC_TP", "8")), mem_fraction_static=0.85,
                              disable_radix_cache=True, log_level="error", trust_remote_code=True,
                              dsa_prefill_backend="tilelang", dsa_decode_backend="tilelang",
                              disable_shared_experts_fusion=True, kv_cache_dtype="bfloat16", context_length=40960)

    def run(self, jobs):
        for j, (seqs, sc) in enumerate(jobs):
            if sc[0] == "next":
                out = self.eng.generate(input_ids=seqs, sampling_params=dict(max_new_tokens=1, temperature=0.0),
                                        return_logprob=True, logprob_start_len=0, top_logprobs_num=1)
                res = []
                for s, o in zip(seqs, out):
                    lp = o["meta_info"]["input_token_logprobs"][1:]          # (logprob, id, _) of s[1:]
                    top = o["meta_info"]["input_top_logprobs"][1:len(s)]     # the top candidate for each of s[1:]
                    # aligned with lp: the top candidate is at least as likely as the token itself
                    assert all(t[0][0] >= x[0] - 1e-3 for t, x in zip(top, lp)), "top logprobs misaligned"
                    ok = sum(1 for k in range(len(s) - 1) if top[k][0][1] == s[k + 1])
                    res.append((-sum(x[0] for x in lp), len(s) - 1, ok))
            else:
                out = self.eng.generate(input_ids=seqs, sampling_params=dict(max_new_tokens=1, temperature=0.0),
                                        return_logprob=True, token_ids_logprob=list(sc[1]))
                res = []
                for o in out:
                    d = {x[1]: x[0] for x in o["meta_info"]["output_token_ids_logprobs"][0]}
                    res.append(([d[c] for c in sc[1]], -1))
            yield j, res

    def generate(self, prompts, ngen, stop, on_done):
        ids = list(prompts)
        B = int(os.environ.get("ACC_BHF", "128"))
        for k in range(0, len(ids), B):
            part = ids[k:k + B]
            out = self.eng.generate(input_ids=[prompts[i] for i in part],
                                    sampling_params=dict(max_new_tokens=ngen, temperature=0.0, stop=["Question:"],
                                                         stop_token_ids=list(EOS)))
            for i, o in zip(part, out):
                on_done(i, list(o["output_ids"]), None)


# ------------------------------------------------------------------ tasks
def run_wiki(m, tok, variant):
    wins = wiki_windows(tok)
    ck = Ckpt(variant, "wiki")
    todo = [i for i in range(len(wins)) if not ck.has(i)]
    jobs = []
    for b in batches_by_tokens(todo, {i: CTX for i in todo}, BATCH_TOKENS):
        jobs.append(([wins[i] for i in b], ("next", [torch.tensor(wins[i][1:]) for i in b])))
    idx = batches_by_tokens(todo, {i: CTX for i in todo}, BATCH_TOKENS)
    t0 = time.time()
    for j, res in m.run(jobs):
        ck.put(zip(idx[j], ({"fail": r[1], "msg": r[2]} if failed(r) else r for r in res)))
        print(f"  wiki {len(ck.d)}/{len(wins)} {time.time() - t0:.0f}s", flush=True)
    good = [i for i in range(len(wins)) if not isinstance(ck.get(i), dict)]
    nll = sum(ck.get(i)[0] for i in good)
    n = sum(ck.get(i)[1] for i in good)
    ok = sum(ck.get(i)[2] for i in good)
    return dict(windows=len(wins), failed=len(wins) - len(good), tokens=n, ppl=math.exp(nll / n), top1=ok / n,
                seconds=time.time() - t0)


def run_mmlu(m, tok, variant, limit):
    items = mmlu_items(limit)
    cid = [enc(tok, f" {L}")[-1] for L in "ABCD"]
    toks = [enc(tok, p) for p, _, _ in items]
    ck = Ckpt(variant, "mmlu")
    todo = sorted((i for i in range(len(items)) if not ck.has(i)), key=lambda i: len(toks[i]))
    idx = batches_by_tokens(todo, {i: len(toks[i]) for i in todo}, BATCH_TOKENS)
    jobs = [([toks[i] for i in b], ("last", cid)) for b in idx]
    t0, ntok = time.time(), 0
    for j, res in m.run(jobs):
        ck.put((i, {"fail": r[1], "msg": r[2]} if failed(r) else [r[0], r[1]]) for i, r in zip(idx[j], res))
        ntok += sum(len(toks[i]) for i in idx[j])
        print(f"  mmlu {len(ck.d)}/{len(items)} ({len(idx[j])} in batch) {time.time() - t0:.0f}s "
              f"{ntok / max(1e-9, time.time() - t0):.0f} tok/s", flush=True)
    by, correct, fails = {}, 0, {}
    for i, (_, ans, subj) in enumerate(items):
        r = ck.get(i)
        if isinstance(r, dict):                     # F_O outside its ranges: counted wrong
            fails[i] = r["fail"]
            ok = 0
        else:
            ok = int(max(range(4), key=lambda c: r[0][c]) == ans)
        correct += ok
        s = by.setdefault(subj, [0, 0])
        s[0] += ok
        s[1] += 1
    return dict(n=len(items), acc=correct / len(items), macro_acc=sum(a / b for a, b in by.values()) / len(by),
                failed=len(fails), failed_items=fails, by_subject={k: a / b for k, (a, b) in by.items()},
                seconds=time.time() - t0)


EOS = (154820, 154827, 154829)                 # generation_config.json


def gsm8k_score(text, ans):
    p = gsm8k_pred(text)
    return p, int(bool(re.fullmatch(r"-?\d+\.?\d*", p or "x")) and abs(float(p) - float(ans)) < 1e-6)


def run_gsm8k(m, tok, variant, limit):
    items = gsm8k_items(limit)
    ck = Ckpt(variant, "gsm8k")
    prompts = {i: enc(tok, items[i][0]) for i in range(len(items)) if not ck.has(i)}

    def stop(i, g):
        return g[-1] in EOS or (len(g) % 4 == 0 and "Question:" in tok.decode(g[-12:]))
    t0, ntok = time.time(), [0]

    def done(i, g, fail=None):
        text = tok.decode([t for t in g if t not in EOS])
        p, ok = gsm8k_score(text, items[i][1])
        ntok[0] += len(g)
        r = dict(pred=p, ok=0 if fail else ok, ntok=len(g))
        if fail:
            r.update(fail=fail[1], msg=fail[2])
        ck.put([(i, r)])
        k = len(ck.d)
        print(f"  gsm8k {k}/{len(items)} acc={sum(v['ok'] for v in ck.d.values()) / k:.4f} {time.time() - t0:.0f}s "
              f"{ntok[0] / max(1e-9, time.time() - t0):.1f} gen tok/s", flush=True)
    if prompts:
        m.generate(prompts, 256, stop, done)
    n = len(items)
    return dict(n=n, acc=sum(ck.get(i)["ok"] for i in range(n)) / n, seconds=time.time() - t0,
                gen_tokens=sum(ck.get(i)["ntok"] for i in range(n)))


def main():
    variant, task = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    os.makedirs(OUT, exist_ok=True)
    tok = tokenizer()
    m = FOModel() if variant == "fo" else FP8Model()
    res = {"wiki": lambda: run_wiki(m, tok, variant), "mmlu": lambda: run_mmlu(m, tok, variant, limit),
           "gsm8k": lambda: run_gsm8k(m, tok, variant, limit)}[task]()
    res.update(variant=variant, task=task, limit=limit)
    with open(f"{OUT}/glm_acc_{variant}_{task}{'' if limit is None else f'_{limit}'}.json", "w") as f:
        json.dump(res, f)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "by_subject"}), flush=True)
    if variant == "fo":
        m.pipe.close()


if __name__ == "__main__":
    main()
