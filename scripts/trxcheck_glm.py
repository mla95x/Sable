"""Host check of layer 1 (transcript, Merkle and algebra chips) on a saved proof: the recorder's
layout and op DAG, the witness recomputed from the messages, every constraint and the memory balance.
Usage: python -m scripts.trxcheck_glm proof.pkl (as written by tests/test_cpuverify.prove; an optional "salt")."""
import pickle
import sys
import time
import numpy as np
from zk import llm
from zk.field import P
from zk.recur_glm import trx, trxchip as X, mrkchip as MC, algchip as AC
from tests.test_cpuverify import SH

X._dev = X.B._dev = MC._dev = AC._dev = lambda a: np.asarray(a, dtype=np.int64) % P
d = pickle.load(open(sys.argv[1], "rb"))
M = d["M"]
sh = llm.Shp(M.cfg, *SH)
st = dict(x=[int(v) for v in d["tokens"].reshape(-1).tolist()], y=[int(v) for v in d["targets"].reshape(-1).tolist()])
rt = trx.record(lambda: llm.verify(M, sh, d["tokens"], d["targets"], d["msgs"], C_W=d["cw"],
                                   salt=d.get("salt", bytes(32)), cpu=True), statement=st)
lay = trx.layout(rt)
t0 = time.time()
ap = AC.APlan(rt.alg, lay)
tp, mp = MC.plans(lay, ap.qbit)
W = MC.layer_witness(tp, mp, rt.msgs)
draws = [v for _, _, v in lay.draws]
V, bad_asserts = AC.node_values(ap, rt.msgs, draws, lay.bits[-1][3], st)
WA = AC.witness(ap, V, draws, statement=st)
fails, bad = X.host_check(MC.layer_domains(tp, mp, rt.msgs, None, W, mval=ap.mval) + AC.domains(ap, WA, statement=st))
print(f"{tp.N} transcript and {mp.N} Merkle compressions, {len(draws)} draws, {len(mp.log.roots)} root checks, "
      f"{len(rt.alg.ops)} algebra ops, {len(ap.asserts)} assertions ({time.time() - t0:.0f}s)")
print("failing assertions:", len(bad_asserts), "failing constraints:", fails, "unbalanced tuples:", len(bad))
assert not bad_asserts and not fails and not bad
