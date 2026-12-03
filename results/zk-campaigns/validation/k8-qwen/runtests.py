"""Minimal test runner (no pytest in the venv): python runtests.py tests.mod1 tests.mod2 ... runs every test_* function."""
import importlib, sys, time, traceback, inspect
res = []
for m in sys.argv[1:]:
    try:
        mod = importlib.import_module(m)
    except Exception as e:
        res.append((m, "import", "ERROR", 0.0, repr(e)[:300])); print(f"{m}: import ERROR {e!r}"[:400], flush=True); continue
    for name, f in sorted(vars(mod).items()):
        if name.startswith("test_") and callable(f) and inspect.isfunction(f) and f.__module__ == mod.__name__:
            if inspect.signature(f).parameters and any(p.default is inspect._empty for p in inspect.signature(f).parameters.values()):
                res.append((m, name, "SKIP(args)", 0.0, "")); continue
            t0 = time.time()
            try:
                f(); st, msg = "PASS", ""
            except Exception as e:
                st, msg = "FAIL", (traceback.format_exc()[-1500:])
            res.append((m, name, st, time.time() - t0, msg))
            print(f"{m}::{name}: {st} ({time.time() - t0:.1f}s) {msg[-600:] if msg else ''}", flush=True)
print("SUMMARY", {s: sum(1 for r in res if r[2] == s) for s in {r[2] for r in res}})
