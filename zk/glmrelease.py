"""Model release of the GLM verifier: the public model data the verifier of a real-model proof takes from
a trusted source (the model publisher), never from the prover.

  cfg       the model configuration (glm_ref.GlmCfg fields) and cb, the block bits of the proof's layout
  C_W       digest of the weight commitment (the caps of every weight group)
  cal       the calibration's static exponents
  scalars   the model scalars (f_h, E_attn, ...)
  light     every layer without its large matrices (their shapes only: the matrices are bound by C_W)

The statement's h_circ hashes cal, scalars and light (glmproof.statement), and the verifier compares
the proof's weight caps with C_W.  A release is produced by the publisher's own run of the pipeline
(glmdist.prove returns its data; save() writes it) and identified by the SHA-256 of its file, which
is what gets published: load(path, digest) checks it.

File: one .npz (no pickle: np.load(allow_pickle=False)) holding the arrays and a JSON description
"__meta__" of the structure (dicts with any keys, lists, tuples, scalars, tensors with their dtype,
shape-only tensors, glm_model.GLayer objects)."""
import hashlib
import io
import json
import numpy as np
import torch

FORMAT = "sable-glm-release-1"
_DT = {torch.int8: "int8", torch.int16: "int16", torch.int32: "int32", torch.int64: "int64", torch.uint8: "uint8",
       torch.bool: "bool", torch.float32: "float32", torch.float64: "float64", torch.bfloat16: "bfloat16"}
_TD = {v: k for k, v in _DT.items()}


def from_vmodel(vmodel, spec, cfg=None, cb=10):
    """The release of a glmdist.prove run's model data (vmodel; its tokens and targets are not model data);
    cfg: the model configuration (default GLM-5.3-Flash), cb its block bits."""
    from . import glm_ref as R
    return {"format": FORMAT, "kind": spec["kind"], "cfg": dict(vars(cfg or R.GLM53)), "cb": cb,
            "layers": sorted(vmodel["light"]),
            "C_W": vmodel["C_W"], "cal": dict(vmodel["cal"]), "scalars": dict(vmodel["scalars"]),
            "light": dict(vmodel["light"])}


def config(rel):
    from . import glm_ref as R
    return R.GlmCfg(**rel["cfg"])


def _enc(v, arrs):
    from .glm_model import GLayer
    if torch.is_tensor(v):
        if v.dtype not in _DT:
            raise TypeError(f"release: tensor dtype {v.dtype}")
        if v.device.type == "meta":
            return {"meta": list(v.shape), "dtype": _DT[v.dtype]}
        x = v.detach().cpu().contiguous()
        if x.dtype == torch.bfloat16:
            x = x.view(torch.int16)
        arrs[f"a{len(arrs)}"] = x.numpy()
        return {"t": f"a{len(arrs) - 1}", "dtype": _DT[v.dtype]}
    if isinstance(v, bool) or v is None or isinstance(v, (int, float, str)):
        return {"v": v}
    if isinstance(v, bytes):
        return {"b": v.hex()}
    if isinstance(v, np.generic):
        return {"np": str(v.dtype), "v": v.item()}
    if isinstance(v, dict):
        return {"d": [[_enc(k, arrs), _enc(x, arrs)] for k, x in v.items()]}
    if isinstance(v, list):
        return {"l": [_enc(x, arrs) for x in v]}
    if isinstance(v, tuple):
        return {"tu": [_enc(x, arrs) for x in v]}
    if isinstance(v, GLayer):
        return {"glayer": {k: _enc(x, arrs) for k, x in vars(v).items()}}
    raise TypeError(f"release: cannot store {type(v).__name__}")


def _dec(n, arrs):
    from .glm_model import GLayer
    if not isinstance(n, dict) or len(n) == 0:
        raise ValueError("release: malformed")
    if "t" in n:
        a = arrs[n["t"]]
        t = torch.from_numpy(np.array(a))
        return t.view(torch.bfloat16) if n["dtype"] == "bfloat16" else t.to(_TD[n["dtype"]])
    if "meta" in n:
        return torch.empty(n["meta"], dtype=_TD[n["dtype"]], device="meta")
    if "np" in n:
        return np.dtype(n["np"]).type(n["v"])
    if "v" in n:
        return n["v"]
    if "b" in n:
        return bytes.fromhex(n["b"])
    if "d" in n:
        return {_dec(k, arrs): _dec(x, arrs) for k, x in n["d"]}
    if "l" in n:
        return [_dec(x, arrs) for x in n["l"]]
    if "tu" in n:
        return tuple(_dec(x, arrs) for x in n["tu"])
    if "glayer" in n:
        Ly = GLayer()
        for k, x in n["glayer"].items():
            setattr(Ly, k, _dec(x, arrs))
        return Ly
    raise ValueError("release: malformed")


def save(rel, path):
    """Write a release; returns the SHA-256 (hex) of the file, the release's published identity."""
    arrs = {}
    meta = json.dumps({k: _enc(v, arrs) for k, v in rel.items()}, sort_keys=True)
    arrs["__meta__"] = np.frombuffer(meta.encode(), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **arrs)
    b = buf.getvalue()
    with open(path, "wb") as fh:
        fh.write(b)
    return hashlib.sha256(b).hexdigest()


def load(path, digest=None):
    """Read a release; digest (hex): its expected SHA-256 (a mismatch raises)."""
    with open(path, "rb") as fh:
        b = fh.read()
    if digest is not None and hashlib.sha256(b).hexdigest() != digest.lower():
        raise ValueError("model release: the file's SHA-256 is not the expected one")
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arrs.pop("__meta__")).decode())
    rel = {k: _dec(v, arrs) for k, v in meta.items()}
    if rel.get("format") != FORMAT:
        raise ValueError(f"model release: format {rel.get('format')!r}")
    return rel
