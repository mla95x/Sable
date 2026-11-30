"""Host-mode layer-1 columns (trxchip.HOST, as zk/recur/big.py builds them): narrowed to uint8 or
uint16 where the values allow, widened on upload.  The proof equals the one from device columns,
message for message, and verifies."""
import numpy as np
from zk.transcript import Transcript
from zk.recur_glm import layer, trxchip as X
from tests.glm.test_layer1 import build, check, PCS, D


def _proof(doms):
    tr = Transcript(layer.label(b"layer1", **PCS), D)
    layer.prove(tr, doms, **PCS)
    return tr.msgs


def test_layer1_host():
    doms, vdoms = build()
    ref = _proof(doms)
    X.HOST[0] = True
    try:
        hdoms, _ = build()
    finally:
        X.HOST[0] = False
    dt = {c.data.dtype for d in hdoms for c in d.cols if isinstance(c.data, np.ndarray)}
    assert np.dtype(np.uint8) in dt, dt
    msgs = _proof(hdoms)
    assert len(msgs) == len(ref)
    for a, b in zip(msgs, ref):
        assert (np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b)
    assert check(msgs, vdoms, layer.setup(hdoms, writer_check=False, **PCS), layer.statement_cols(hdoms))


if __name__ == "__main__":
    test_layer1_host()
    print("host-mode narrowed columns: same proof, verifies")
