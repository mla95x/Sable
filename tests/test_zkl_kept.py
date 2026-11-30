"""The final layer's writer check once per key (docs/zk/final-layer-kept-check.md): zkl.setup(..., checked=)
skips writers.check only for a key whose digest this code has checked.

GPU part (zkl.setup commits the fixed columns): an honest circuit is checked once, then served from the record (the
check is not called again, the key is equal); a forged circuit (a second live writer of identifier 1, whose reader
gets another value; tests/test_k8_qwen.forgeries 'dup') is checked and refused although the record holds the honest
key's digest; control: with key_digest replaced by a constant (a record keyed too coarsely) the forgery is accepted.
CPU part: scripts/outer_cached._zk_checked refuses a record made under another code identity, and gives no record
without a preparation.  Runs with ZK_HASH=poseidon2."""
import os
import pickle
import subprocess
import sys
import tempfile

PCS = dict(queries=6, grind=2)


def _honest_and_forged():
    from tests.test_k8_qwen import _memory, _reader
    vals = [11, 12, 13, 14]
    honest = [_memory([0, 1, 2, 3, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0], vals + [0] * 4, [0, 1, 1, 0, 0, 0, 0, 0],
                      "zero"), _reader([(1, 12), (2, 13)])]
    forged = [_memory([0, 1, 2, 3, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0], vals + [999, 0, 0, 0],
                      [0, 0, 1, 0, 1, 0, 0, 0], "zero"), _reader([(1, 999), (2, 13)])]
    return honest, forged


def gpu_part():
    from zk.recur import zkl, writers
    from tests.test_k8_qwen import TAG
    writers.ID_ARITY.update({TAG: 1})
    honest, forged = _honest_and_forged()
    calls = []
    real = writers.check

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)
    writers.check = counted
    out = {}
    try:
        checked = {}
        vk1 = zkl.setup(honest, spec={}, checked=checked, **PCS)
        out["honest, first"] = (len(calls), len(checked))
        vk2 = zkl.setup(honest, spec={}, checked=checked, **PCS)
        out["honest, kept"] = (len(calls), len(checked), zkl.key_digest(vk1) == zkl.key_digest(vk2),
                               pickle.dumps(vk1) == pickle.dumps(vk2))
        vk0 = zkl.setup(honest, spec={}, **PCS)                    # the default path: the same key
        out["default path, same key"] = pickle.dumps(vk0) == pickle.dumps(vk1)
        try:
            zkl.setup(forged, spec={}, checked=dict(checked), **PCS)
            out["forged, honest digest in the record"] = "accepted"
        except writers.WriterError as e:
            out["forged, honest digest in the record"] = f"refused: {str(e)[:90]}"
        real_kd = zkl.key_digest
        zkl.key_digest = lambda vk: b"\0" * 32                      # control: a record keyed too coarsely
        try:
            c2 = {}
            zkl.setup(honest, spec={}, checked=c2, **PCS)
            try:
                zkl.setup(forged, spec={}, checked=c2, **PCS)
                out["control (constant key digest): forged"] = "accepted"
            except writers.WriterError as e:
                out["control (constant key digest): forged"] = f"refused: {str(e)[:90]}"
        finally:
            zkl.key_digest = real_kd
    finally:
        writers.check = real
    return out


def spec_part():
    """A declared statement column whose domain data differ from the spec the key binds: a check
    that read the domain's values would differ from the verifier, which uses the spec's.  Array declaration: honest
    data with a spec that repeats identifier 1, and the reverse; (rows, k) declaration: data nonzero off the declared
    rows.  Each must be refused; a check that reads the domain's values accepts the first (control: SPEC_CONTROL=1)."""
    import numpy as np
    from zk import domain as dm
    from zk.recur import writers
    TAG = 200

    def mk(ids):
        d = dm.Domain("p2pub", 3, 1)
        cid = d.col("id", np.asarray(ids, dtype=np.int64), role="public")      # a statement column of p2pub
        one = d.col("one", np.ones(8, dtype=np.int64), role="public")
        cv = d.col("v", np.arange(8, dtype=np.int64) + 10)
        cm = d.col("m", np.ones(8, dtype=np.int64))
        d.lookup(TAG, cid, cv, num=-(one * cm))
        return d

    def run(d, spec):
        try:
            writers.check([d], stmt=spec, arity={TAG: 1})
            return "accepted"
        except writers.WriterError as e:
            return f"refused: {str(e)[:90]}"
    dup = np.asarray([0, 1, 2, 3, 1, 5, 6, 7])
    out = {"honest data, honest spec": run(mk(range(8)), {("p2pub", "id"): np.arange(8)}),
           "honest data, spec repeats id 1": run(mk(range(8)), {("p2pub", "id"): dup}),
           "data repeats id 1, honest spec": run(mk(dup), {("p2pub", "id"): np.arange(8)}),
           "(rows, k): data off the rows": run(mk(range(8)), {("p2pub", "id"): (np.arange(4), np.arange(4))})}
    return out


def cpu_part():
    import scripts.outer_cached as OC
    from zk.recur import codeid
    out = {"no preparation": OC._zk_checked(None)}
    with tempfile.TemporaryDirectory() as td:
        pp = os.path.join(td, "layer3.zk0.prep")
        out["fresh"] = OC._zk_checked(pp)[1]
        pickle.dump(dict(codeid=codeid.code_id(), checked={b"k" * 32: "d"}), open(pp + ".writers", "wb"))
        out["this code's record"] = OC._zk_checked(pp)[1]
        OC._zk_record_save(pp + ".writers", {b"k" * 32: "d", b"j" * 32: "e"})
        out["saved and reloaded"] = OC._zk_checked(pp)[1]
        pickle.dump(dict(codeid="0" * 16, checked={b"k" * 32: "d"}), open(pp + ".writers", "wb"))
        out["other code's record"] = OC._zk_checked(pp)[1]          # never trusted: empty, the check runs again
        open(pp + ".writers", "wb").write(b"torn")
        out["unreadable record"] = OC._zk_checked(pp)[1]
        OC._zk_record_save(pp + ".writers", {b"k" * 32: "d"})
        os.environ["ZK_VKCHECK"] = "1"
        try:
            out["ZK_VKCHECK"] = OC._zk_checked(pp)[1]
        finally:
            del os.environ["ZK_VKCHECK"]
    return out


def main(part):
    r = {"cpu": cpu_part, "gpu": gpu_part, "spec": spec_part}[part]()
    for k, v in r.items():
        print(f"  {k}: {v}", flush=True)
    if part == "spec":
        if os.environ.get("SPEC_CONTROL") == "1":
            assert r["honest data, spec repeats id 1"] == "accepted", r
        else:
            assert r["honest data, honest spec"] == "accepted", r
            for k in ("honest data, spec repeats id 1", "data repeats id 1, honest spec", "(rows, k): data off the rows"):
                assert r[k].startswith("refused"), (k, r[k])
    elif part == "cpu":
        assert r["no preparation"] == (None, None) and r["fresh"] == {} and r["this code's record"] == {b"k" * 32: "d"}, r
        assert r["saved and reloaded"] == {b"k" * 32: "d", b"j" * 32: "e"}, r
        assert r["other code's record"] == {} and r["unreadable record"] == {} and r["ZK_VKCHECK"] == {}, r
    else:
        assert r["honest, first"] == (1, 1), r
        assert r["honest, kept"] == (1, 1, True, True), r
        assert r["default path, same key"], r
        assert r["forged, honest digest in the record"].startswith("refused"), r
        assert r["control (constant key digest): forged"] == "accepted", r


def test_zkl_kept():
    env = dict(os.environ, ZK_HASH="poseidon2")
    subprocess.run([sys.executable, "-m", "tests.test_zkl_kept", "cpu"], env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
    subprocess.run([sys.executable, "-m", "tests.test_zkl_kept", "spec"], env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
    subprocess.run([sys.executable, "-m", "tests.test_zkl_kept", "gpu"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] in (["cpu"], ["gpu"], ["spec"]):
        main(sys.argv[1])
    else:
        test_zkl_kept()
