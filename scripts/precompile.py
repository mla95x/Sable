"""Build every kernel of the manifest (zk/kern.py: the kernels earlier runs compiled) that the current code and
headers have not built yet, in parallel, so that the next run loads them from CuPy's disk cache instead of
compiling them one at a time (the first 45-layer 4K main proof compiled 919 kernels serially, ~35 min).

  python -m scripts.precompile [NPROC] [CARDS]       NPROC workers (default 64) over CARDS (default 0..7)

Run it after a code change or merge, with the cards free.  A kernel whose generating code changed since it was
recorded is built in its old form (harmless; the run compiles the new one); one whose headers changed is built
against the current headers, which is the common case after a header edit."""
import os
import sys
import time


def _init(cards, counter):
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cards[i % len(cards)])


def _build(job):
    full, opts = job
    import cupy as cp
    try:
        cp.RawModule(code=full, options=tuple(opts)).compile()
        return None
    except Exception as e:                  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:200]}"


def main(nproc=64, cards=None):
    import multiprocessing as mp
    from zk import kern
    cards = cards or list(range(8))
    items = kern.manifest_items()
    todo = []
    for src, D, fast, p2 in items:
        full, opts, key = kern._prepare(src, D, fast, p2)
        if not os.path.exists(kern._marker(full, opts)):
            todo.append((full, list(opts)))
    print(f"manifest {len(items)} kernels, {len(todo)} to build on {nproc} workers over cards {cards}", flush=True)
    if not todo:
        return 0
    t0, done, bad = time.time(), 0, 0
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    with ctx.Pool(nproc, initializer=_init, initargs=(cards, counter)) as pool:
        for job, err in zip(todo, pool.imap(_build, todo, chunksize=1)):
            done += 1
            if err is None:
                kern._mark(job[0], tuple(job[1]))
            else:
                bad += 1
                print("  failed:", err, flush=True)
            if done % 50 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    print(f"precompiled {done - bad} kernels in {time.time() - t0:.0f}s ({bad} failed)", flush=True)
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(1 if main(int(a[0]) if a else 64, [int(c) for c in a[1].split(",")] if len(a) > 1 else None) else 0)
