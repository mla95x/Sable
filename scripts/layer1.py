"""Prove and verify layer 1 (transcript, Merkle and algebra chips, columns committed by the PCS) for a
saved main proof on the GPU: records the main verifier, builds the witness from the messages, computes
the verification key (fixed-unit caps), proves, verifies, and reports sizes and times.
Usage: python -m scripts.layer1 proof.pkl [--full-opt] (proof as written by tests/test_cpuverify.prove; an
optional "salt").  Kernels with long sources build in fast-compile mode unless --full-opt.

Legacy (BLAKE3 layer 1, not the Poseidon2 pipeline): layer.setup now refuses this circuit at its setup-time writer
check (GLM finding F1: trxchip's draw writer has a committed identifier component; docs/spec-2026-11-29-k8-qwen.md
section 5), so this script stops at setup until that writer is re-keyed."""
import contextlib
import pickle
import sys
import time
import numpy as np
import torch
from zk import llm
from zk import domain as dm, kern
from zk.gkr import NBETA
from zk.fe import fe
from zk.transcript import Transcript
from zk.recur import trx, layer, mrkchip as MC, algchip as AC
from tests.test_cpuverify import SH

D = 4
d = pickle.load(open(sys.argv[1], "rb"))
M = d["M"]
sh = llm.Shp(M.cfg, *SH)
st = dict(x=[int(v) for v in d["tokens"].reshape(-1).tolist()], y=[int(v) for v in d["targets"].reshape(-1).tolist()])
t0 = time.time()
rt = trx.record(lambda: llm.verify(M, sh, d["tokens"], d["targets"], d["msgs"], C_W=d["cw"],
                                   salt=d.get("salt", bytes(32)), cpu=True), statement=st)
lay = trx.layout(rt)
ap = AC.APlan(rt.alg, lay)
tp, mp = MC.plans(lay, ap.qbit)
print(f"record + plans {time.time() - t0:.0f}s", flush=True)
t0 = time.time()
W = MC.layer_witness(tp, mp, rt.msgs)
draws = [v for _, _, v in lay.draws]
V, bad = AC.node_values(ap, rt.msgs, draws, lay.bits[-1][3], st)
assert not bad
WA = AC.witness(ap, V, draws, statement=st)
print(f"witness {time.time() - t0:.0f}s", flush=True)
doms = MC.layer_domains(tp, mp, rt.msgs, None, W, mval=ap.mval) + AC.domains(ap, WA, statement=st)
cells = sum((1 << x.n) * len(x.cols) for x in doms)
print(f"{len(doms)} domains, {cells / 1e6:.0f}M cells", flush=True)
FAST = "--full-opt" not in sys.argv
with kern.fast_long() if FAST else contextlib.nullcontext():
    t1 = time.time()
    vk = layer.setup(doms)
    torch.cuda.synchronize()
    print(f"setup (fixed-unit caps) {time.time() - t1:.0f}s", flush=True)
    tr = Transcript(layer.label(b"layer1"), D)
    t1 = time.time()
    layer.prove(tr, doms)
    torch.cuda.synchronize()
    print(f"prove {time.time() - t1:.0f}s, proof {tr.sent_bytes / 2**20:.1f} MiB", flush=True)
vdoms = MC.layer_domains(tp, mp, rt.msgs, None, mval=ap.mval) + AC.domains(ap, statement=st)
t1 = time.time()
ok = layer.verify(Transcript(layer.label(b"layer1"), D, msgs=tr.msgs), vdoms, vk, layer.statement_cols(doms))
print(f"verify {time.time() - t1:.0f}s: {ok}", flush=True)
