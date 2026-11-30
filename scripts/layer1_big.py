"""Layer 1 for a saved full-model proof: record the main verifier, build the chunked layer-1 domains,
compute the verification key, prove, verify, and report times and sizes.
Usage: python -m scripts.layer1_big proof.pkl [out.pkl]  (proof as written by vsave: L, B, S, ngen, tokens,
targets, cw, msgs).

Legacy (BLAKE3 layer 1, not the Poseidon2 pipeline): layer.setup refuses this circuit at its setup-time writer
check (trxchip's draw writer has a committed identifier component; docs/zk/setup-checks.md), so this script stops at
setup until that writer is re-keyed."""
import copy
import gc
import os
import pickle
import resource
import sys
import time
import numpy as np
import torch
from zk import model as mdl, llm, ext, kern
from zk.transcript import Transcript
from zk.recur import trx, big, layer

MODEL = os.environ.get("SABLE_FO_MODEL", "llm_sumcheck_qwen32b_FO.pt")     # the F_O model file (scripts/paths.py)


def log(*a):
    print(*a, flush=True)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def model(L):
    M0 = mdl.load_model(MODEL, layers_on="cpu")
    M = copy.copy(M0)
    M.layers = M0.layers[:L]
    M.cfg = copy.copy(M0.cfg)
    M.cfg.L = L
    return M


d = pickle.load(open(sys.argv[1], "rb"))
nbytes = sum(len(m) if isinstance(m, (bytes, bytearray)) else 4 * np.asarray(m).size for m in d["msgs"])
log(f"main proof: {nbytes / 2**20:.1f} MiB, {len(d['msgs']):,} messages")
M = model(d["L"])
sh = llm.Shp(M.cfg, d["B"], d["S"], 10, 9, d["ngen"])
t0 = time.time()
llm.verify(M, sh, d["tokens"].cuda(), d["targets"], d["msgs"], C_W=d["cw"])
log(f"main verify (GPU) {time.time() - t0:.1f}s")
tab = M.__dict__.get("_tab_cache", {})
del M
gc.collect()
torch.cuda.empty_cache()
ext.CPU[0] = True
M = model(d["L"])
M._tab_cache = tab
st = dict(x=[int(v) for v in d["tokens"].reshape(-1).tolist()],
          y=[int(v) for v in np.asarray(d["targets"]).reshape(-1).tolist()])
t0 = time.time()
rt = trx.record(lambda: llm.verify(M, sh, d["tokens"], d["targets"], d["msgs"], C_W=d["cw"], cpu=True), statement=st)
lay = trx.layout(rt)
log(f"record {time.time() - t0:.0f}s (peak RSS {rss():.0f} GiB): {len(rt.alg.ops):,} algebra ops, "
    f"{len(rt.alg.asserts):,} assertions, {len(lay.mlog.ops):,} Merkle ops, stream {len(lay.stream):,} bytes")
del M
gc.collect()
ext.CPU[0] = False
t0 = time.time()
doms = big.build(lay, rt.alg, rt.msgs, st, log=log)
log(f"build {time.time() - t0:.0f}s (peak RSS {rss():.0f} GiB)")
with kern.fast_long():
    t0 = time.time()
    vk = layer.setup(doms)
    torch.cuda.synchronize()
    log(f"setup (verification key, once per shape) {time.time() - t0:.0f}s")
    tr = Transcript(layer.label(b"layer1"), 4)
    t0 = time.time()
    layer.prove(tr, doms)
    torch.cuda.synchronize()
    log(f"layer-1 prove {time.time() - t0:.0f}s, proof {tr.sent_bytes / 2**20:.1f} MiB, {len(tr.msgs):,} messages")
stmt = layer.statement_cols(doms)
vd = big.skeleton(doms)
t0 = time.time()
ok = layer.verify(Transcript(layer.label(b"layer1"), 4, msgs=tr.msgs), vd, vk, stmt)
log(f"layer-1 verify {time.time() - t0:.1f}s: {ok}")
if len(sys.argv) > 2:
    pickle.dump(dict(msgs=tr.msgs, vk=vk), open(sys.argv[2], "wb"), protocol=5)
