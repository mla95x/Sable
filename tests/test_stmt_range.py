"""Layer 2's statement check bounds every token by the vocabulary (zk/recur/stmtmap.py, 2026-11-22 audit): a
sequence with a prompt token or a target >= V (another client's, chosen by the server) has no valid hints.  The
tiny model's V = 1024 is a power of two (its bit decomposition already bounds the tokens), so the check is
exercised with the bound set to 900 on statements below it; run natively (the commitments, which need a
recording, are skipped).  Runs with ZK_HASH=poseidon2."""
import os
import subprocess
import sys


def _run():
    import numpy as np
    from scripts import l1_models as LM, zk_tiny as Z
    from zk.recur import stmtmap as SM, big
    from zk.fe import fe
    M = LM.model("qwen2")
    A = LM.make(M, 2, bytes(32), LM.BITS["qwen2"])
    LM._cpu(M)
    ap, plan = Z.layer1(M, A)
    assert ap.vocab == M.cfg.V, (ap.vocab, M.cfg.V)
    doms = big.build_p2(plan, ap, A["msgs"], A["st"], A["label"], log=lambda *a: None)
    nsel = [d.n for d in doms if d.name == "algsel"][0]
    sm = SM.StatementMap(ap, plan, len(A["label"]), sel_n=nsel, src_rl=big.RL, nseq=A["nseq"])
    sm._commits = lambda *a: []
    F, ch = fe(4), np.random.default_rng(1).integers(0, 2**31 - 2**24, (4, 2))
    V = 900
    sm.vocab, sm.rng_keys = V, [k for k in sm.keys if (1 << sm.width[k]) > V]
    assert sm.rng_keys, sm.width

    def check(st):
        X = sm.public(A["label"], st)
        H, Ab = sm.aux(A["label"], st)
        sm.check(F, X, (H, ch, Ab), [], None)

    st = dict(x=[t % V for t in A["st"]["x"]], y=[t % V for t in A["st"]["y"]])
    check(st)
    for key, i, t in (("y", 0, V), ("x", 3, V + 5), ("y", 1, (1 << sm.width["y"]) - 1)):
        bad = {k: list(v) for k, v in st.items()}
        bad[key][i] = t
        try:
            check(bad)
            raise AssertionError(f"token {t} of {key} accepted")
        except ValueError as e:
            assert "beyond the vocabulary" in str(e), e
    print("tokens below the vocabulary accepted; a prompt token or target >= V rejected")


def test_stmt_range():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, __file__, "run"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        _run()
    else:
        test_stmt_range()
