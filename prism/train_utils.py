"""Shared training utilities: CUDA-graph training step for any sequence model."""

import torch

from .unified import PRISMU


class _Logits(torch.nn.Module):
    def __init__(self, m, K, amp=False):
        super().__init__()
        self.m, self.K, self.amp = m, K, amp

    def forward(self, tokens):
        kw = {} if self.K is None else {"K": self.K}
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp, cache_enabled=False):
            return self.m(tokens, **kw)["logits"].float()


class GraphedTrainer:
    """Whole forward+backward as one CUDA graph per thinking budget K (static shapes).

    Token-sequential models are kernel-launch bound; capturing the step removes
    that overhead. Applied to every model alike (baselines use one graph).
    Falls back to eager on CPU or for a batch with a different shape.
    """

    def __init__(self, model, batch_shape, device, compile: bool = True, amp: bool = False):
        self.model = model
        self.graphs = {}
        self.shape = tuple(batch_shape)
        self.on = device.type == "cuda"
        self.example = torch.zeros(self.shape, dtype=torch.long, device=device)
        self.is_prism = isinstance(model, PRISMU)
        self.amp = amp and self.on
        # one memory pool for all K graphs: they replay strictly one after another, so the
        # pool is reused instead of holding K_max private copies of the activations
        self.pool = torch.cuda.graph_pool_handle() if self.on else None
        if self.is_prism and self.on and compile:
            for l in model.layers:
                l.use_compile = True

    def warm(self):
        """Capture every graph the run can draw (each training K) up front, so one-time costs
        (graph capture, Triton autotuning) are not charged to a wall-clock budget."""
        if not self.on:
            return
        if self.is_prism:
            lo, hi = self.model.K_train
            Ks = {lo, hi} if self.model.K_hi_prob is not None else set(range(lo, hi + 1))
        else:
            Ks = {None}
        for K in sorted(Ks, key=lambda k: -1 if k is None else k):
            self._capture(K)
        torch.cuda.synchronize()

    def _capture(self, K):
        if K not in self.graphs:
            fn = _Logits(self.model, K, self.amp)
            try:
                self.graphs[K] = torch.cuda.make_graphed_callables(
                    fn, (self.example,), num_warmup_iters=3, pool=self.pool)
            except TypeError:   # older torch: no shared pool
                self.graphs[K] = torch.cuda.make_graphed_callables(fn, (self.example,), num_warmup_iters=3)

    def __call__(self, tokens):
        K = self.model.sample_K() if self.is_prism else None
        if not self.on or tuple(tokens.shape) != self.shape:
            return _Logits(self.model, K, self.amp)(tokens)
        self._capture(K)
        return self.graphs[K](tokens.contiguous())
