"""Layer 1 (Poseidon2 main proofs) on tiny models of the three paper families: Qwen2.5 (dense), Qwen3
(QK-norm), Qwen3-MoE.  Per family: proofs A and B, the main verifier recorded on A, B's layer-1 witness
built from the recorded structure and checked on the host.
  ZK_HASH=poseidon2 python -m scripts.l1_models_glm DIR [qwen2|qwen3|moe ...]
(proofs on the GPU, written to DIR/<family>.pkl; each check in a host-only subprocess, as scripts/l1_p2_glm.py)"""
import os
import pickle
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from zk import model as mdl, llm
from zk.mhash import TR_P2
from zk.recur_glm import trx, trxchip as X, p2chip as PC, algchip as AC
from tests.tiny import tiny_get
from tests.test_llm import statement

CFGS = {"qwen2": dict(L=2, d=256, nh=4, nkv=2, dh=128, dff=384, V=1024),
        "qwen3": dict(L=2, d=256, nh=4, nkv=2, dh=128, dff=512, V=1024, qk_norm=True, qkv_bias=False),
        "moe": dict(L=2, d=256, nh=2, nkv=1, dh=128, dff=4 * 96, V=1024, qk_norm=True, qkv_bias=False,
                    moe=dict(E=8, k=4, de=96))}
B_, S_, NGEN = 2, 256, 16
# block bits as in the tiny tests (tests/test_cpuverify.py, tests/test_llm_moe.py)
BITS = {"qwen2": (7, 7), "qwen3": (8, 7), "moe": None}


def model(kind):
    cfg = mdl.Cfg(**CFGS[kind])
    get = tiny_get(cfg, 3)
    M = mdl.quantize_weights(cfg, get)
    mdl.calibrate(M, torch.randint(0, cfg.V, (1, 256), generator=torch.Generator().manual_seed(1)))
    if cfg.moe:
        mdl.fit_gate_exponents(M, get)
    return M


def make(M, seed, salt, bits=None):
    sh = llm.Shp(M.cfg, B_, S_, *(bits or llm.block_bits(M.cfg)), NGEN)
    tokens, targets = statement(M, B_, S_, NGEN, seed=seed)
    cw = llm.weights_digest(M, sh)
    msgs = llm.prove(M, sh, tokens, targets, C_W=cw, salt=salt)
    llm.verify(M, sh, tokens, targets, msgs, C_W=cw, salt=salt)
    st = dict(x=[int(v) for v in tokens.reshape(-1).tolist()],
              y=[int(v) for v in np.asarray(targets.cpu() if torch.is_tensor(targets) else targets).reshape(-1).tolist()])
    label = llm.statement(M, sh, tokens, targets, cw, None, bytes(32), salt)
    return dict(sh=sh, tokens=tokens.cpu(), targets=targets.cpu() if torch.is_tensor(targets) else targets, cw=cw,
                msgs=msgs, st=st, label=label, nseq=sh.B, head=llm.statement_head(M, sh, cw))


def run(kind, out):
    M = model(kind)
    A, B = make(M, 2, bytes(32), BITS[kind]), make(M, 7, bytes(range(32)), BITS[kind])
    for p in (A, B):
        p["bits"] = (p.pop("sh").cb, None)
    pickle.dump(_cpu(dict(M=M, A=A, B=B, bits=BITS[kind])), open(os.path.join(out, f"{kind}.pkl"), "wb"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-m", "scripts.l1_models_glm", out, "check", kind], env=env)
    return r.returncode == 0


def _cpu(o, seen=None):
    """o with every tensor it reaches (attributes, lists, tuples, dicts) moved to the host."""
    seen = set() if seen is None else seen
    if torch.is_tensor(o):
        return o.cpu()
    if id(o) in seen:
        return o
    seen.add(id(o))
    if isinstance(o, dict):
        for k in list(o):
            o[k] = _cpu(o[k], seen)
    elif isinstance(o, list):
        o[:] = [_cpu(v, seen) for v in o]
    elif isinstance(o, tuple):
        return type(o)(_cpu(v, seen) for v in o) if not hasattr(o, "_fields") else type(o)(*[_cpu(v, seen) for v in o])
    elif hasattr(o, "__dict__") and not isinstance(o, type) and type(o).__module__.startswith(("zk", "__main__", "scripts")):
        for k, v in list(vars(o).items()):
            setattr(o, k, _cpu(v, seen))
    return o


def check(kind, out):
    from zk import ext
    d = pickle.load(open(os.path.join(out, f"{kind}.pkl"), "rb"))
    M, A, B = d["M"], d["A"], d["B"]
    A["sh"] = llm.Shp(M.cfg, B_, S_, *(d["bits"] or llm.block_bits(M.cfg)), NGEN)
    X.HOST[0], ext.CPU[0] = True, True              # the host verifier (the recorder traces it)
    t0 = time.time()
    rt = trx.record(lambda: llm.verify(M, A["sh"], A["tokens"], A["targets"], A["msgs"], C_W=A["cw"], cpu=True),
                    statement=A["st"])
    ap = AC.APlan(rt.alg, rt)
    plan = PC.Plan(rt, ap.mval, ap.qbit)
    print(f"{kind}: record {time.time() - t0:.0f}s, {plan.N:,} permutations, {len(rt.alg.ops):,} algebra ops", flush=True)
    W = PC.witness(plan, B["msgs"], B["label"])
    V, bad = AC.node_values(ap, B["msgs"], W["draws"], W["qs"], B["st"])
    WA = AC.witness(ap, V, W["draws"], statement=B["st"])
    fails, unb = X.host_check(PC.domains(plan, W, B["label"]) + AC.domains(ap, WA, statement=B["st"]))
    print(f"{kind}: proof B from A's structure: failing assertions {len(bad)}, constraints {fails[:3]}, "
          f"unbalanced {len(unb)}", flush=True)
    sys.exit(0 if not bad and not fails and not unb else 1)


if __name__ == "__main__":
    assert TR_P2, "run with ZK_HASH=poseidon2"
    out = sys.argv[1]
    if sys.argv[2:3] == ["check"]:
        check(sys.argv[3], out)
    os.makedirs(out, exist_ok=True)
    ok = {}
    for kind in sys.argv[2:] or list(CFGS):
        try:
            ok[kind] = run(kind, out)
        except Exception:
            traceback.print_exc()
            ok[kind] = False
    print("RESULT", ok)
