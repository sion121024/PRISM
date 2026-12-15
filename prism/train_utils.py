"""Shared training utilities: CUDA-graph training step for any sequence model."""

import torch

from .unified import PRISMU


class _Logits(torch.nn.Module):
    def __init__(self, m, K):
        super().__init__()
        self.m, self.K = m, K

    def forward(self, tokens):
        kw = {} if self.K is None else {"K": self.K}
        return self.m(tokens, **kw)["logits"]


class GraphedTrainer:
    """Whole forward+backward as one CUDA graph per thinking budget K (static shapes).

    Token-sequential models are kernel-launch bound; capturing the step removes
    that overhead. Applied to every model alike (baselines use one graph).
    Falls back to eager on CPU or for a batch with a different shape.
    """

    def __init__(self, model, batch_shape, device, compile: bool = True):
        self.model = model
        self.graphs = {}
        self.shape = tuple(batch_shape)
        self.on = device.type == "cuda"
        self.example = torch.zeros(self.shape, dtype=torch.long, device=device)
        self.is_prism = isinstance(model, PRISMU)
        if self.is_prism and self.on and compile:
            for l in model.layers:
                l.use_compile = True

    def __call__(self, tokens):
        K = self.model.sample_K() if self.is_prism else None
        if not self.on or tuple(tokens.shape) != self.shape:
            kw = {} if K is None else {"K": K}
            return self.model(tokens, **kw)["logits"]
        if K not in self.graphs:
            self.graphs[K] = torch.cuda.make_graphed_callables(
                _Logits(self.model, K), (self.example,), num_warmup_iters=3)
        return self.graphs[K](tokens.contiguous())
