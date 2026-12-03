"""Batched evaluation of the GLM-5.3-Flash F_O on several cards (accuracy experiments, not the prover).

The model is the prover's: the same quantized layers and the calibration of the 16K proof spec
(glmdist.cal_dir), so the scores are those of the function the proofs attest.  Ranks own contiguous
layer ranges (glmdist.layer_ranges); a batch of sequences moves through them as a pipeline, every rank
working on another batch at each step (Rank.eval_step: one move of a layer's weights to the card per
batch).  The last rank turns the streams into scores (Rank._score), so no logits cross processes."""
import os
import time
from . import glmdist as GD


class Pipeline:
    def __init__(self, nw=8, gpus=None, T=16384, log=print, spec=None):
        """spec: the model (default the real one, 45 layers, the T-token proof's calibration; tests pass
        the tiny spec, whose ranks build the calibrated model themselves)."""
        import torch
        self.nw, self.log = nw, log
        self.spec = spec = spec or dict(kind="real", L="45", T=T, ngen=8, eval=True)
        nl = int(spec["L"]) if spec["kind"] == "real" else len(GD.build_model(spec)[0].layers)
        self.ranges = GD.layer_ranges(nl, nw)
        os.environ["ZK_LAYER_ASSIGN"] = ";".join(",".join(str(l) for l in range(a, b)) for a, b in self.ranges)
        t = time.time()
        self.pool = pool = GD.Pool(nw, spec, gpus or list(range(nw)))
        log(f"[eval] {nw} ranks built in {time.time() - t:.0f}s, layers {self.ranges}")
        if spec["kind"] != "real":
            return
        t = time.time()
        af = os.path.join(GD.cal_dir(spec), "attrs.pt")
        cached = pool.all("load_cal")
        if os.path.exists(af) and all(c is not None for c in cached):
            attrs = torch.load(af, weights_only=False)
            log(f"[eval] calibration from {GD.cal_dir(spec)}")
        else:
            Xc, cal, attrs = pool.local.calib_input(), {}, {}
            for r, (a, b) in enumerate(self.ranges):          # in layer order, as the prover's
                Xc, c, attrs = pool.one(r, "calibrate", Xc, attrs, a, b)
                cal.update(c)
            pool.call("save_cal", [(cal,)] * nw)
            torch.save(attrs, af + ".tmp")
            os.replace(af + ".tmp", af)
            log(f"[eval] calibration {time.time() - t:.0f}s, saved to {GD.cal_dir(spec)}")
        pool.all("set_attrs", attrs)

    def run(self, jobs):
        """jobs: [(token tensors, score)] batches, score as Rank._score.  Yields (job index, scores) in
        job order as the batches leave the last rank."""
        nw, R = self.nw, self.ranges
        pend = [None] * nw                        # pend[r]: (job index, streams) waiting for rank r
        k = 0
        while k < len(jobs) or any(p is not None for p in pend):
            args = [None] * nw
            if k < len(jobs):
                pend[0] = (k, None)
                args[0] = (dict(toks=jobs[k][0], a=R[0][0], b=R[0][1], score=jobs[k][1] if nw == 1 else None),)
                k += 1
            for r in range(1, nw):
                if pend[r] is not None:
                    j = pend[r][0]
                    args[r] = (dict(X=pend[r][1], a=R[r][0], b=R[r][1], score=jobs[j][1] if r == nw - 1 else None),)
            outs = self.pool.call("eval_step", args)
            nxt = [None] * nw
            for r in range(nw):
                if args[r] is None:
                    continue
                j = pend[r][0]
                if r == nw - 1:
                    yield j, outs[r]
                else:
                    nxt[r + 1] = (j, outs[r])
            pend = nxt

    def generate(self, prompts, ngen, stop, group=16, on_done=None):
        """Greedy generation (zk/glmdecode.py on the ranks): prompts {sequence id: token list}; at most
        ngen new tokens, fewer when stop(id, generated tokens) holds.  Sequences go in groups of at most
        `group` (similar lengths), up to one group per rank in flight, so each rank works on another group
        at every step.  on_done(id, generated tokens, failure or None) as each sequence ends (a failure:
        ("fail", layer, message), F_O's ranges left); returns {id: tokens}."""
        import collections
        import torch
        nw, R = self.nw, self.ranges
        order = sorted(prompts, key=lambda i: len(prompts[i]))
        waiting = collections.deque(order[k:k + group] for k in range(0, len(order), group))
        gen = {i: [] for i in prompts}
        fails = {}
        ready = collections.deque()
        for _ in range(min(nw, len(waiting))):
            ids = waiting.popleft()
            ready.append((ids, [torch.tensor(prompts[i], dtype=torch.int64) for i in ids]))
        pend = [None] * nw
        while ready or any(p is not None for p in pend):
            args = [None] * nw
            if ready:
                pend[0] = ready.popleft()
                ids, toks = pend[0]
                args[0] = (dict(ids=ids, toks=toks, a=R[0][0], b=R[0][1], head=nw == 1),)
            for r in range(1, nw):
                if pend[r] is not None:
                    ids, Xs = pend[r]
                    args[r] = (dict(ids=ids, X=Xs, a=R[r][0], b=R[r][1], head=r == nw - 1),)
            outs = self.pool.call("dec_step", args)
            nxt, finished = [None] * nw, []
            for r in range(nw):
                if args[r] is None:
                    continue
                ids = pend[r][0]
                if r < nw - 1:
                    nxt[r + 1] = (ids, outs[r])
                    continue
                live = []
                for i, t in zip(ids, outs[r]):
                    if isinstance(t, tuple):                  # ("fail", layer, message): F_O's ranges
                        finished.append(i)
                        fails[i] = t
                        if on_done is not None:
                            on_done(i, gen[i], t)
                        continue
                    gen[i].append(t)
                    if len(gen[i]) >= ngen or stop(i, gen[i]):
                        finished.append(i)
                        if on_done is not None:
                            on_done(i, gen[i], None)
                    else:
                        live.append(i)
                if live:
                    ready.append((live, [torch.tensor([gen[i][-1]], dtype=torch.int64) for i in live]))
                elif waiting:
                    ids = waiting.popleft()
                    ready.append((ids, [torch.tensor(prompts[i], dtype=torch.int64) for i in ids]))
            pend = nxt
            if finished:
                self.pool.all("dec_free", set(finished))
        return gen

    def close(self):
        self.pool.close()
