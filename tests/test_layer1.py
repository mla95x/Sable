"""A committed layer-1 proof (zk/recur/layer.py) of the synthetic protocol of tests/test_algchip.py:
the honest proof verifies; a changed proof message, a wrong verification key, and a prover that
changes a witness column after committing are rejected."""
import numpy as np
import torch
from zk import transcript as T
from zk.field import P
from zk.transcript import Transcript
from zk.recur import trx, layer, trxchip as X, algchip as AC
from tests.test_algchip import protocol

D = 4
PCS = dict(queries=20, grind=4)


def build():
    tr = Transcript(b"l1-test", D)
    protocol(tr, np.random.default_rng(3))
    rt = trx.record(lambda: protocol(T.Transcript(b"l1-test", D, msgs=tr.msgs)))
    lay = trx.layout(rt)
    ap = AC.APlan(rt.alg, lay)
    tp = X.Plan(lay)
    WT = X.witness(tp, rt.msgs)
    draws = [v for _, _, v in lay.draws]
    V, bad = AC.node_values(ap, rt.msgs, draws)
    assert not bad
    WA = AC.witness(ap, V, draws)
    doms = X.domains(tp, rt.msgs, None, WT, mval=ap.mval) + AC.domains(ap, WA)
    vdoms = X.domains(tp, rt.msgs, None, mval=ap.mval) + AC.domains(ap)
    return doms, vdoms


def check(msgs, vdoms, vk, stmt):
    try:
        return layer.verify(Transcript(layer.label(b"layer1", **PCS), D, msgs=msgs), vdoms, vk, stmt, **PCS)
    except ValueError as e:
        print("  rejected:", e)
        return False


def main():
    doms, vdoms = build()
    vk = layer.setup(doms, writer_check=False, **PCS)  # GLM finding F1 (docs/spec-2026-11-29-k8-qwen.md section 5): the BLAKE3 draw writer is refused by writers.check
    stmt = layer.statement_cols(doms)
    tr = Transcript(layer.label(b"layer1", **PCS), D)
    layer.prove(tr, doms, **PCS)
    assert check(tr.msgs, vdoms, vk, stmt)
    print(f"honest layer-1 proof verifies ({len(doms)} domains, {tr.sent_bytes / 2**10:.0f} KiB)")
    msgs = list(tr.msgs)
    i = next(i for i in range(len(msgs) - 1, -1, -1) if isinstance(msgs[i], np.ndarray) and msgs[i].ndim == 2)
    m = msgs[i].copy()
    m.reshape(-1)[0] = (m.reshape(-1)[0] + 1) % P
    msgs[i] = m
    assert not check(msgs, vdoms, vk, stmt)
    print("changed proof message: rejected")
    bad = {u: list(c) for u, c in vk.items()}
    u = next(iter(bad))
    b = bytearray(bad[u][0])
    b[0] ^= 1
    bad[u][0] = bytes(b)
    assert not check(tr.msgs, vdoms, bad, stmt)
    print("wrong verification key: rejected")
    col = next(c for c in doms[-1].cols if c.role != "public")

    def swap():                             # the committed witness differs from the proved one
        col.data[0] = (col.data[0] + 1) % P
    tr2 = Transcript(layer.label(b"layer1", **PCS), D)
    try:
        layer.prove(tr2, doms, after_commit=swap, **PCS)
        ok = check(tr2.msgs, vdoms, vk, stmt)
    except (ValueError, AssertionError) as e:
        print("  prover failed:", e)
        ok = False
    assert not ok
    print("witness changed after commitment: rejected")


if __name__ == "__main__":
    main()
