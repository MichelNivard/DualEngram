"""One causal fast-weight product-key layer for DualEngram.

Adapted from the method of Zhao & Jones (2026), arxiv.org/abs/2601.00671.
Local steps are written analytically so they work in torch.inference_mode()
and the outer LM optimizer can backpropagate through them during training.
Only slow projections and initial subkeys are checkpointed. Each forward
starts with independent, empty value tables for the rows of this batch.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _distance(q, keys):
    """Squared Euclidean distance with a positive floor for inverse weighting."""
    cross = q @ keys.transpose(-2, -1)
    return (
        q.square().sum(-1, keepdim=True)
        + keys.square().sum(-1).unsqueeze(-2)
        - 2.0 * cross.to(q.dtype)
    ).clamp_min(0.0) + 1e-3


def _select(distance, k):
    """Exact top k on the Cartesian product of the two log-IDW scores."""
    side = distance.size(-1)
    d, index = distance.topk(k, dim=-1, largest=False, sorted=False)
    score = -d.log()
    left, right = score.unbind(1)
    joint = left.unsqueeze(-1) + right.unsqueeze(-2)
    selected, pair = joint.flatten(-2).topk(k, dim=-1, sorted=False)
    a, b = index.unbind(1)
    rows = a.gather(-1, pair // k) * side + b.gather(-1, pair % k)
    return rows, selected.softmax(-1), score, index


def _step_keys(keys, q, score, index, keep):
    """One gradient step on negative entropy of average marginal usage.

    `keep` selects tokens from the final document in each batch row. A
    document which ended in this chunk can have no further memory reads.
    """
    weight = keep[:, None, :, None].to(score.dtype)
    weight = weight / weight.sum(2, keepdim=True).clamp_min(1)
    prob = score.softmax(-1)
    marginal = keys.new_zeros(keys.shape[:-1]).scatter_add_(
        2, index.flatten(2), (prob * weight).flatten(2)
    )
    logp = marginal.clamp_min(1e-12).log().gather(2, index.flatten(2)).view_as(score)
    # Derivative through marginal averaging and the selected-key softmax.
    ds = weight * prob * (logp - (logp * prob).sum(-1, keepdim=True))
    # d(-log(eps + ||q-k||^2))/dk = 2 exp(score) (q-k).
    shape = (*q.shape[:-1], keys.size(-2))
    coeff = keys.new_zeros(shape).scatter_(-1, index, 2 * score.exp() * ds)
    grad = (coeff.transpose(-2, -1) @ q).to(keys.dtype) - coeff.sum(2).unsqueeze(
        -1
    ) * keys
    return keys - grad


def _step_values(table, rows, prob, pred, targets, gate, keep, carry):
    """Gated lookahead reconstruction update with per-row collision averaging.

    Targets are observed hidden vectors at t+1. A chunk's last query has
    no eligible target; writes are visible starting at the next chunk.
    """
    batch, nrows, dim = table.shape
    index = rows[:, :-1].reshape(batch, -1)
    valid = keep[:, :-1].unsqueeze(-1)
    weight = prob[:, :-1]
    count = weight.new_zeros(batch, nrows).scatter_add_(
        1, index, valid.expand_as(weight).flatten(1).to(weight.dtype)
    )
    denom = count.gather(1, index).view_as(weight).clamp_min(1)
    residual = (targets[:, 1:] - pred[:, :-1]) * gate[:, :-1]
    delta = (weight * valid / denom).unsqueeze(-1) * residual.unsqueeze(-2)
    # Fresh storage leaves the prior state unchanged for autograd.
    updated = table * carry[:, None, None]
    return updated.scatter_add_(
        1,
        index.unsqueeze(-1).expand(-1, -1, dim),
        delta.reshape(batch, -1, dim).to(table.dtype),
    )


class FastMemory(nn.Module):
    """Fast PKM before a transformer block with a gated additive read.

    Differences from the paper include a pure additive residual, normalized
    subqueries, trainable initial subkeys and explicit per-document resets.
    Prefix replay (pass the whole current window) is used for generation.
    The module never persists state across unrelated batches or windows.
    """

    def __init__(self, width, slots_side=128, dim=128, topk=8, chunk=128, bos=50256):
        super().__init__()
        if (
            min(width, slots_side, dim, topk) < 1
            or dim % 2
            or chunk < 2
            or topk > slots_side
        ):
            raise ValueError("Invalid fast memory dimensions, top-k or chunk size")
        self.side = slots_side
        self.dim = dim
        self.topk = topk
        self.chunk = chunk
        self.bos = bos
        self.qv = nn.Linear(width, 2 * dim, bias=False)
        self.gate = nn.Linear(width, 1)
        self.out = nn.Linear(dim, width, bias=False)
        self.keys = nn.Parameter(
            torch.randn(2, slots_side, dim // 2) / math.sqrt(dim // 2)
        )
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.normal_(self.out.weight, std=0.1 / math.sqrt(dim))

    def forward(self, x, ids):
        batch, time, width = x.shape
        if ids.shape != x.shape[:2] or width != self.qv.in_features:
            raise ValueError("Expected states [B,T,width] and matching IDs [B,T]")
        if time <= self.chunk:
            return x

        # All expensive dense projections are batched across the entire window.
        h = F.rms_norm(x, (width,), eps=1e-6)
        q, targets = self.qv(h).float().chunk(2, dim=-1)
        targets = F.layer_norm(targets, (self.dim,))
        gate = self.gate(h).float().sigmoid()
        q = q.view(batch, time, 2, -1).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-4)
        initial = F.normalize(self.keys.float(), dim=-1, eps=1e-4)
        keys = initial.unsqueeze(0).expand(batch, -1, -1, -1)
        # Queries after a boundary must use the initial subkeys immediately,
        # even when preceding tokens in the same chunk use adapted subkeys.
        start_distances = _distance(q, keys)
        table = x.new_zeros(
            batch,
            self.side**2,
            self.dim,
            dtype=torch.bfloat16 if x.is_cuda else torch.float32,
        )
        base = torch.arange(batch, device=x.device).view(batch, 1, 1) * (self.side**2)
        result = []
        for start in range(0, time, self.chunk):
            stop = min(start + self.chunk, time)
            span = slice(start, stop)
            doc = (ids[:, span] == self.bos).cumsum(-1, dtype=torch.int32)
            before_reset = doc == 0
            queries = q[:, :, span]
            distances = start_distances[:, :, span]
            if start:
                distances = torch.where(
                    before_reset[:, None, :, None], _distance(queries, keys), distances
                )
            rows, prob, score, index = _select(distances, self.topk)
            if start:
                # index_select saves only row indices for backward. gather
                # would retain a full fast table for every completed chunk.
                where = (rows + base).flatten()
                retrieved = table.view(-1, self.dim).index_select(0, where)
                retrieved = retrieved.view(*rows.shape, self.dim)
                pred = (retrieved.float() * prob.unsqueeze(-1)).sum(-2)
                pred = pred * before_reset.unsqueeze(-1)
                result.append(pred)
            else:
                pred = targets.new_zeros(batch, stop - start, self.dim)

            if stop < time:
                carry = before_reset[:, -1]
                keep = doc == doc[:, -1:]
                table = _step_values(
                    table,
                    rows,
                    prob,
                    pred,
                    targets[:, span],
                    gate[:, span],
                    keep,
                    carry,
                )
                keys = torch.where(carry[:, None, None, None], keys, initial)
                keys = _step_keys(keys, queries, score, index, keep)

        # The first chunk always sees an empty table. An empty lookup
        # contributes exactly zero, including after a document reset.
        read = F.rms_norm(torch.cat(result, dim=1), (self.dim,), eps=1e-3)
        read = self.out((gate[:, self.chunk :] * read).to(x.dtype))
        return torch.cat(
            (x[:, : self.chunk], x[:, self.chunk :] + read.to(x.dtype)), dim=1
        )
