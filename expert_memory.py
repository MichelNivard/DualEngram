"""Model E's shared persistent memory.

Each reader routes the contextual state to a small set of one-neuron
experts. The lookup is the exact additive product-key search of Lample
et al. (1907.05242). The expert values follow the PEER idea used in
UltraMemV2 (2508.18756). Two readers share a single table. This hybrid
does not use UltraMem's Tucker router or implicit value expansion.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


class _Reader(nn.Module):
    """A layer-specific address space, input/output projections and gate."""

    def __init__(self, width, slots_side, dim, topk):
        super().__init__()
        self.topk = topk
        self.side = slots_side
        self.dim = dim
        self.keys = nn.Parameter(torch.empty(2, slots_side, 64))
        self.project = nn.Linear(width, 128 + dim, bias=False)
        self.output = nn.Linear(dim, width, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.normal_(self.keys, std=1 / math.sqrt(64))
        nn.init.normal_(self.project.weight, std=1 / math.sqrt(width))
        # A small nonzero write into the residual stream trains both the
        # experts and their routers immediately, with stable initial scale.
        nn.init.normal_(self.output.weight, std=0.25 / math.sqrt(dim))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.5)

    def route(self, q):
        """Return [tokens, topk] zero-based addresses and FP32 weights."""
        n = q.size(0)
        # Normalization is local to each half of a token/key. No batch
        # statistics, which would expose future tokens in a causal decoder.
        subq = _norm(q.reshape(n, 2, 64)).transpose(0, 1)
        keys = _norm(self.keys)
        half = torch.bmm(subq, keys.transpose(1, 2))
        scores, indices = half.topk(self.topk, dim=-1, sorted=False)
        # Only the k*k best candidates can contain the final top-k.
        # Promote after top-k to avoid a FP32 [2, tokens, side] allocation.
        a, b = scores.float().unbind(0)
        pairs = (a.unsqueeze(-1) + b.unsqueeze(-2)).flatten(1)
        best, selected = pairs.topk(self.topk, dim=-1, sorted=False)
        row = indices[0].gather(1, selected // self.topk)
        col = indices[1].gather(1, selected % self.topk)
        return row * self.side + col, (best / math.sqrt(128)).softmax(-1)

    def forward(self, x, slots):
        h = _norm(x.reshape(-1, x.size(-1))).to(self.project.weight.dtype)
        q, z = self.project(h).split((128, self.dim), dim=-1)
        rows, mixing = self.route(q)
        # One sparse gather per read. U and V are views of the same rows,
        # so repeated accesses from either layer share one optimizer state.
        u, v = slots(rows).to(z.dtype).chunk(2, dim=-1)
        activation = F.silu(torch.bmm(u, z.unsqueeze(-1)).squeeze(-1))
        coeff = activation * mixing.to(activation.dtype)
        pooled = torch.bmm(coeff.unsqueeze(1), v).squeeze(1)
        delta = self.gate(h).sigmoid() * self.output(_norm(pooled))
        return x + delta.reshape_as(x).to(x.dtype)


class ExpertMemory(nn.Module):
    """Independent contextual readers, one trainable sparse BF16 table.

    Use RowRMS on slots.weight and a dense optimizer on readers. All
    table rows are selectable, including row zero. No document history
    or forward-time writes live here. The table changes on optimizer steps.
    """

    def __init__(self, width, slots_side=1560, dim=256, topk=8):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, slots_side, dim, topk)):
            raise ValueError("Expert dimensions must be positive integers")
        if not 2 <= topk <= slots_side:
            raise ValueError("Need at least two candidates and topk <= slots_side")
        self.readers = nn.ModuleList(
            _Reader(width, slots_side, dim, topk) for _ in range(2)
        )
        table = torch.empty(slots_side**2, 2 * dim, dtype=torch.bfloat16)
        nn.init.normal_(table, std=1 / math.sqrt(dim))
        self.slots = nn.Embedding(slots_side**2, 2 * dim, sparse=True, _weight=table)

    def forward(self, x, reader):
        if type(reader) is not int or reader not in (0, 1):
            raise ValueError("reader must be 0 or 1")
        return self.readers[reader](x, self.slots)
