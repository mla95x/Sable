import numpy as np
import pytest
from zk.recur_glm import gsort


@pytest.mark.parametrize("shape", [(3_000_000,), (2_000_000, 9), (1_500_000, 2)])
def test_unique_matches_numpy(shape, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    monkeypatch.setattr(gsort, "MIN", 1)
    rng = np.random.default_rng(1)
    x = rng.integers(-5, 40, size=shape, dtype=np.int64)
    if len(shape) == 1:
        x[::7] = rng.integers(0, 1 << 62, size=len(x[::7]))
    ax = 0 if len(shape) == 2 else None
    a = np.unique(x, axis=ax, return_index=True, return_inverse=True, return_counts=True)
    b = gsort.unique(x, axis=ax, return_index=True, return_inverse=True, return_counts=True)
    for u, v in zip(a, b):
        assert np.array_equal(u.reshape(-1), v.reshape(-1))
    assert np.array_equal(np.unique(x, axis=ax), gsort.unique(x, axis=ax))
