"""The final layer's verification key as a client receives it: a canonical JSON file (no pickle: loading a server's
pickle runs the server's code) holding the key (zkl.setup), the verifier's domains (their structure: no column data)
and the statement spec (outer.build).  The client trusts only the key's digest (zkl.key_digest), published with the
model release per (policy, shape, client position); zkl.verify checks that the domains and the spec are the ones
the key's structure digest fixes, so nothing else in the file needs to be trusted (2026-11-23).

  dumps(vk, vdoms, spec) -> bytes        loads(bytes) -> (vk, vdoms, spec)        digest(vk) -> hex
"""
import json
import numpy as np
from ..poly import Poly
from ..domain import Domain, Column
from . import zkl

FORMAT = "zkl-key-1"


def _poly(p):
    return sorted([[int(i) for i in k], int(v)] for k, v in p.t.items())


def _unpoly(x):
    return Poly({tuple(int(i) for i in k): int(v) for k, v in x})


def _val(x):
    """Statement-spec values: arrays, tuples, lists, ints, strings, bytes, None (tagged, so decoding is exact)."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind not in "iub":
            raise TypeError(f"zkkey: array of dtype {x.dtype}")
        return {"nd": [str(x.dtype), list(x.shape), x.astype(np.int64).reshape(-1).tolist()]}
    if isinstance(x, tuple):
        return {"tu": [_val(v) for v in x]}
    if isinstance(x, list):
        return {"li": [_val(v) for v in x]}
    if isinstance(x, (bytes, bytearray)):
        return {"by": bytes(x).hex()}
    if isinstance(x, (bool, np.bool_)):
        return {"bo": bool(x)}
    if isinstance(x, (int, np.integer)):
        return {"in": int(x)}
    if isinstance(x, str):
        return {"st": x}
    if x is None:
        return {"no": 0}
    raise TypeError(f"zkkey: cannot encode {type(x).__name__}")


def _unval(x):
    (t, v), = x.items()
    if t == "nd":
        dt, shape, flat = v
        return np.array(flat, dtype=np.int64).astype(np.dtype(dt)).reshape(shape)
    if t == "tu":
        return tuple(_unval(e) for e in v)
    if t == "li":
        return [_unval(e) for e in v]
    if t == "by":
        return bytes.fromhex(v)
    if t == "bo":
        return bool(v)
    if t == "in":
        return int(v)
    if t == "st":
        return str(v)
    if t == "no":
        return None
    raise ValueError(f"zkkey: unknown tag {t!r}")


def _dom(d):
    return dict(name=d.name, n=int(d.n), K=int(d.K), merge=bool(d.merge),
                cols=[[c.name, int(c.kind), int(c.c), bool(c.shared), c.role] for c in d.cols],
                constraints=[_poly(p) for p in d.constraints],
                lookups=[[_poly(t), [_poly(v) for v in vs], None if num is None else _poly(num)] for t, vs, num in d.lookups],
                dyn=[bool(x) for x in d.dyn])


def _undom(x):
    d = Domain(x["name"], int(x["n"]), int(x["K"]), bool(x["merge"]))
    d.cols = [Column(nm, int(k), int(c), bool(sh), role, None) for nm, k, c, sh, role in x["cols"]]
    d.constraints = [_unpoly(p) for p in x["constraints"]]
    d.lookups = [(_unpoly(t), [_unpoly(v) for v in vs], None if num is None else _unpoly(num)) for t, vs, num in x["lookups"]]
    d.dyn = [bool(v) for v in x["dyn"]]
    return d


def dumps(vk, vdoms, spec):
    key = dict(ext=[bool(e) for e in vk["ext"]], fcap=bytes(vk["fcap"]).hex(), hash=vk["hash"],
               params={k: int(v) for k, v in vk["params"].items()}, struct=bytes(vk["struct"]).hex())
    body = dict(format=FORMAT, key=key, digest=zkl.key_digest(vk).hex(), domains=[_dom(d) for d in vdoms],
                spec=[[_val(k), _val(v)] for k, v in spec.items()])
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def loads(b):
    """(vk, vdoms, spec) from a key file; raises ValueError on a malformed file or a key whose digest differs from
    the one the file states (the client compares that digest with the published one: digest(vk))."""
    try:
        x = json.loads(b)
        if x.get("format") != FORMAT:
            raise ValueError(f"zkkey: format {x.get('format')!r}")
        k = x["key"]
        vk = dict(ext=[bool(e) for e in k["ext"]], fcap=bytes.fromhex(k["fcap"]), hash=str(k["hash"]),
                  params={str(n): int(v) for n, v in k["params"].items()}, struct=bytes.fromhex(k["struct"]))
        vdoms = [_undom(d) for d in x["domains"]]
        spec = {_unval(kk): _unval(v) for kk, v in x["spec"]}
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"zkkey: malformed key file ({e})") from None
    if zkl.key_digest(vk).hex() != x["digest"]:
        raise ValueError("zkkey: the key's digest differs from the one the file states")
    return vk, vdoms, spec


def digest(vk):
    return zkl.key_digest(vk).hex()
