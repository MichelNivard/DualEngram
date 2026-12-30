"""Frozen sentence->successor IVF memory. One query per completed sentence.

Spherical k-means groups *keys*. Overfull lists are split into bounded pages
along a random direction, then every page gets its own normalized centroid.
Pages retain either individual transitions or pre-aggregated means with their
support counts. The fine lookup reranks individual rows by cosine, visiting at most
probes * page_size rows. Values never enter the index construction.
Set SENTENCE_BANK_TORCH=1 to force PyTorch even when Triton is installed.
"""

import math
import os
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

triton = None
if os.getenv("SENTENCE_BANK_TORCH") != "1":
    try:
        import triton
        import triton.language as tl
    except (ImportError, OSError, RuntimeError):
        triton = None


if triton is not None:

    @triton.jit
    def _score_pages(
        Q,
        K,
        START,
        LENGTH,
        OUT,
        D: tl.constexpr,
        PAGE: tl.constexpr,
        PROBES: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        # A block scores a contiguous slab of keys for one query. No replicated
        # [queries, probes * page_size, dim] candidate tensor in device memory.
        tile = tl.program_id(0)
        pair = tile // tl.cdiv(PAGE, BLOCK_R)
        offset = (tile % tl.cdiv(PAGE, BLOCK_R)) * BLOCK_R
        start = tl.load(START + pair)
        length = tl.load(LENGTH + pair)
        row = offset + tl.arange(0, BLOCK_R)
        dim = tl.arange(0, BLOCK_D)
        q = tl.load(Q + (pair // PROBES) * D + dim, mask=dim < D, other=0.0)
        x = tl.load(
            K + (start + row[:, None]) * D + dim[None, :],
            mask=(row[:, None] < length) & (dim[None, :] < D),
            other=0.0,
        )
        scores = tl.sum(x.to(tl.float32) * q[None, :].to(tl.float32), axis=1)
        tl.store(
            OUT + pair * PAGE + row, tl.where(row < length, scores, -float("inf")), mask=row < PAGE
        )


def _assign(x, centers):
    # Bound build-time scratch even for a multi-million pair corpus.
    block = min(16_384, max(1, 64_000_000 // len(centers)))
    ct = centers.T.contiguous()
    return torch.cat([(part @ ct).argmax(dim=1) for part in x.split(block)])


def _index(keys, page_size, iters, seed):
    n, d = keys.shape
    device = keys.device
    rng = torch.Generator(device=device).manual_seed(seed)
    dtype = torch.float16 if keys.is_cuda else torch.float32
    x = keys.to(dtype)
    # A sampled Lloyd fit avoids many passes across the full corpus.
    nc = min(32_768, math.ceil(n / page_size))
    sample = x[torch.randperm(n, device=device, generator=rng)[: min(12 * nc, 262_144)]]
    centers = sample[:nc]
    for _ in range(iters):
        labels = _assign(sample, centers)
        sums = torch.zeros(nc, d, device=device).index_add_(0, labels, sample.float())
        centers = torch.where(
            sums.norm(dim=1, keepdim=True) > 0, F.normalize(sums, dim=1).to(dtype), centers
        )
    labels = _assign(x, centers)
    counts = torch.bincount(labels, minlength=nc)
    pages = (counts + page_size - 1) // page_size
    owner = torch.repeat_interleave(pages)
    within = torch.arange(len(owner), device=device) - (pages.cumsum(0) - pages)[owner]
    starts = (counts.cumsum(0) - counts)[owner] + within * counts[owner] // pages[owner]
    lengths = torch.diff(starts, append=starts.new_tensor([n]))
    # Secondary ordering improves locality for clusters spanning multiple pages.
    direction = F.normalize(torch.randn(d, generator=rng, device=device), dim=0).to(dtype)
    order = (x @ direction).argsort()
    order = order[labels[order].argsort(stable=True)]
    page_ids = torch.repeat_interleave(lengths, output_size=n)
    sums = torch.zeros(len(starts), d, device=device)
    for ids, rows in zip(page_ids.split(65_536), order.split(65_536)):
        sums.index_add_(0, ids, x[rows].float())
    return order, F.normalize(sums, dim=1).half(), starts, lengths


def _torch_scores(q, keys, starts, lengths, page_size):
    # CPU / no-Triton path. Caller bounds chunk size for this materialization.
    offset = torch.arange(page_size, device=keys.device)
    ids = starts[:, :, None] + offset
    mask = offset >= lengths[:, :, None]
    ids.masked_fill_(mask, 0)
    candidates = keys[ids.flatten(1)].to(q.dtype)
    scores = torch.bmm(candidates, q.unsqueeze(-1)).squeeze(-1).float()
    return scores.masked_fill_(mask.flatten(1), -torch.inf)


class SentenceBank:
    """Immutable pairs and routing tensors. Keep separate from model/optimizer."""

    _fields = (
        "keys",
        "values",
        "counts",
        "centers",
        "starts",
        "lengths",
        "key_mean",
        "value_mean",
        "page_values",
    )

    def __init__(self, tensors, page_size, seed):
        self.page_size = page_size
        self.seed = seed
        values, lengths = tensors["values"], tensors["lengths"]
        if "counts" not in tensors:
            # Legacy format-1 raw banks store exactly one pair per row.
            tensors["counts"] = values.new_ones(len(values), dtype=torch.int32)
        if "page_values" not in tensors or "value_mean" not in tensors:
            # One FP32 weighted sum per routing page. Chunk the multiplication
            # to avoid allocating a multi-gigabyte FP32 copy of the value bank.
            counts = tensors["counts"]
            owner = torch.repeat_interleave(lengths, output_size=len(values))
            sums = values.new_zeros((len(lengths), values.shape[1]), dtype=torch.float32)
            support = counts.new_zeros(len(lengths), dtype=torch.int64)
            support.index_add_(0, owner, counts.long())
            for rows, block, n in zip(owner.split(65536), values.split(65536), counts.split(65536)):
                sums.index_add_(0, rows, block.float() * n[:, None])
            tensors["page_values"] = (sums / support[:, None]).half()
            if "value_mean" not in tensors:
                tensors["value_mean"] = sums.sum(0) / support.sum()
        for name in self._fields:
            setattr(self, name, tensors[name])
        self.device = self.keys.device
        self.dim = self.keys.shape[1]
        self._shuffle = None
        self._fused = self.keys.is_cuda and triton is not None and self.dim <= 1024

    def __len__(self):
        return len(self.keys)

    def stats(self):
        support = self.counts.sort().values
        n = len(support)
        median = (int(support[(n - 1) // 2]) + int(support[n // 2])) / 2
        return {
            "rows": len(self),
            "transitions": int(support.sum(dtype=torch.int64)),
            "nonempty": n,
            "support_min": int(support[0]),
            "support_median": median,
            "support_max": int(support[-1]),
            "dim": self.dim,
            "pages": len(self.starts),
            "page_size": self.page_size,
            "bytes": sum(getattr(self, f).nbytes for f in self._fields),
        }

    @classmethod
    @torch.no_grad()
    def build(cls, batches, slots=2_500_000, device="cuda", seed=7, page_size=256, iters=5):
        """Take up to slots valid aligned pairs from an iterable of (q, v) matrices.

        Each row pairs a complete sentence with its immediate successor within
        one reference document. The caller must enforce disjoint documents.
        """
        return cls._build(batches, slots, device, seed, page_size, iters, means=False)

    @classmethod
    @torch.no_grad()
    def from_means(cls, batches, slots=2_500_000, device="cuda", seed=7, page_size=256, iters=5):
        """Ingest (mean_key, mean_successor, support) blocks from a larger corpus.

        Nonempty rows are indexed up to the slot limit. Normalize only the key
        for cosine search. The magnitude of the mean successor carries
        information about agreement among the contributing transitions.
        """
        return cls._build(batches, slots, device, seed, page_size, iters, means=True)

    @classmethod
    def _build(cls, batches, slots, device, seed, page_size, iters, means):
        if slots < 1 or page_size < 1 or iters < 0:
            raise ValueError("Require positive slots, page_size and nonnegative iters")
        device = torch.device(device)
        filled = 0
        keys = values = counts = None
        with torch.autocast(device_type=device.type, enabled=False):
            for batch in batches:
                if means:
                    q, v, support = batch
                else:
                    q, v = batch
                q = torch.as_tensor(q, device=device, dtype=torch.float32)
                v = torch.as_tensor(v, device=device, dtype=torch.float32)
                if q.ndim != 2 or v.shape != q.shape or not q.shape[1]:
                    raise ValueError("Keys and values must have identical [N, dim] shapes")
                if keys is None:
                    keys = torch.empty(slots, q.shape[1], dtype=torch.float16, device=device)
                    values = torch.empty_like(keys)
                    counts = torch.ones(slots, dtype=torch.int32, device=device)
                if keys.shape[1] != q.shape[1]:
                    raise ValueError("Embedding dimension changed across reference batches")
                if not (torch.isfinite(q).all() & torch.isfinite(v).all()):
                    raise ValueError("Nonfinite reference embeddings")
                if means:
                    support = torch.as_tensor(support, device=device)
                    if support.shape != (len(q),) or support.dtype not in (
                        torch.int32,
                        torch.int64,
                    ):
                        raise ValueError("Support must be an integer vector of length N")
                    if ((support < 0) | (support > torch.iinfo(torch.int32).max)).any():
                        raise ValueError("Support must fit in a nonnegative int32")
                    valid = support > 0
                    if (valid & (q.norm(dim=1) == 0)).any():
                        raise ValueError("A nonempty address must have a nonzero key")
                else:
                    valid = (q.norm(dim=1) > 0) & (v.norm(dim=1) > 0)
                index = torch.where(valid)[0][: slots - filled]
                end = filled + len(index)
                keys[filled:end] = F.normalize(q[index], dim=1)
                if means:
                    values[filled:end] = v[index]
                    counts[filled:end] = support[index]
                else:
                    values[filled:end] = F.normalize(v[index], dim=1)
                filled = end
                if filled == slots:
                    break
            if not filled:
                raise ValueError("No nonzero reference pairs")
            keys, values = keys[:filled], values[:filled]
            order, centers, starts, lengths = _index(keys, page_size, iters, seed)
            state = {
                "keys": keys[order],
                "values": values[order],
                "counts": counts[order],
                "centers": centers,
                "starts": starts,
                "lengths": lengths,
                "key_mean": keys.mean(0, dtype=torch.float32),
            }
            if not means:
                state["value_mean"] = values.mean(0, dtype=torch.float32)
            return cls(state, min(page_size, filled), seed)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": 1,
                "seed": self.seed,
                "page_size": self.page_size,
                "tensors": {f: getattr(self, f) for f in self._fields},
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=True)
        if state.get("format") != 1:
            raise ValueError("Unsupported sentence bank format")
        return cls(state["tensors"], state["page_size"], state["seed"])

    def to(self, device):
        return type(self)(
            {f: getattr(self, f).to(device) for f in self._fields}, self.page_size, self.seed
        )

    def _scores(self, q, starts, lengths):
        batch, probes = starts.shape
        if self._fused:
            try:
                scores = torch.empty(
                    batch, probes * self.page_size, device=self.device, dtype=torch.float32
                )
                grid = (batch * probes * triton.cdiv(self.page_size, 16),)
                _score_pages[grid](
                    q,
                    self.keys,
                    starts,
                    lengths,
                    scores,
                    self.dim,
                    self.page_size,
                    probes,
                    triton.next_power_of_2(self.dim),
                    16,
                )
                return scores
            except Exception as exc:  # noqa: BLE001 - custom compiler errors vary by Triton version
                warnings.warn(f"Fused IVF scorer unavailable, using PyTorch: {exc}")
                self._fused = False
        # Also bound memory on the first batch after a failed kernel compilation.
        step = max(1, 32_000_000 // (self.dim * probes * self.page_size))
        return torch.cat(
            [
                _torch_scores(x, self.keys, s, l, self.page_size)
                for x, s, l in zip(q.split(step), starts.split(step), lengths.split(step))
            ]
        )

    def _pages(self, q, probes):
        dtype = torch.float16 if self.keys.is_cuda else torch.float32
        q = F.normalize(q, dim=1).to(dtype).contiguous()
        page_scores, pages = (q @ self.centers.to(dtype).T).topk(probes, dim=1, sorted=False)
        return q, page_scores, pages

    def _neighbors(self, q, pages, k, temperature, mode):
        """Internal zero-based row IDs. Padding must also be masked after shuffling."""
        starts, lengths = self.starts[pages], self.lengths[pages]
        scores = self._scores(q, starts, lengths)
        sims, where = scores.topk(min(k, scores.size(1)), dim=1, sorted=False)
        ids = starts.gather(1, where // self.page_size) + where % self.page_size
        # Padded scores are -inf. Their softmax weight is zero.
        valid = torch.isfinite(sims)
        ids.masked_fill_(~valid, 0)
        if mode == "shuffled":
            if self._shuffle is None:
                rng = torch.Generator().manual_seed(1349 + self.seed)
                self._shuffle = torch.randperm(len(self), generator=rng).to(self.device)
            ids = self._shuffle[ids]
        return ids, (sims / temperature).softmax(dim=1), valid

    def _read(self, q, k, temperature, mode, probes):
        present = q.norm(dim=1, keepdim=True) > 0
        q, page_scores, pages = self._pages(q, probes)
        if mode == "mean":
            weights = (page_scores.float() / temperature).softmax(dim=1)
            mixed = (weights.unsqueeze(-1) * self.page_values[pages].float()).sum(dim=1)
            return torch.where(present, mixed - self.value_mean, 0.0)
        ids, weights, _ = self._neighbors(q, pages, k, temperature, mode)
        table, mean = (
            (self.keys, self.key_mean) if mode == "key" else (self.values, self.value_mean)
        )
        mixed = (table[ids].float() * weights.unsqueeze(-1)).sum(dim=1)
        return torch.where(present, mixed - mean, 0.0)

    def _queries(self, q, k, temperature, probes):
        if k < 1 or probes < 1 or not 0 < temperature < math.inf:
            raise ValueError("Invalid top-k, number of probes or temperature")
        q = torch.as_tensor(q, dtype=torch.float32, device=self.device)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"Queries must have shape [N, {self.dim}]")
        probes = min(probes, len(self.starts))
        step = max(1, min(4096, 32_000_000 // max(len(self.starts), probes * self.page_size)))
        return q, probes, step

    @torch.no_grad()
    def route(self, q, k=8, temperature=0.07, mode="next", probes=8):
        """Return [N, K] one-based embedding IDs (long) and FP32 interpolation weights.

        K is capped at the candidate width of the probed pages. Zero queries,
        padded slots and disabled reads have ID and weight zero. No successor
        vectors are accessed. Perform the learned embedding lookup outside
        this function so that its parameters can receive gradients.
        """
        if mode not in ("next", "shuffled", "off"):
            raise ValueError(f"Unsupported route mode {mode!r}")
        q, probes, step = self._queries(q, k, temperature, probes)
        if mode == "off" or len(q) == 0:
            shape = (len(q), min(k, probes * self.page_size))
            return q.new_zeros(shape, dtype=torch.long), q.new_zeros(shape)
        rows, weights = [], []
        with torch.autocast(device_type=self.device.type, enabled=False):
            for block in q.split(step):
                present = block.norm(dim=1, keepdim=True) > 0
                x, _, pages = self._pages(block, probes)
                ids, w, valid = self._neighbors(x, pages, k, temperature, mode)
                missing = ~(present & valid)
                rows.append((ids + 1).masked_fill_(missing, 0))
                weights.append(w.masked_fill_(missing, 0))
        return torch.cat(rows), torch.cat(weights)

    @torch.no_grad()
    def lookup(self, q, k=8, temperature=0.07, mode="next", probes=8):
        """Return [N, dim] centered float32 vectors. Zero queries yield exact zeros.

        For a diagnostic exhaustive lookup, set probes >= bank.stats()['pages']
        on a small bank. Normal reads have fixed candidate cost per query.
        """
        if mode not in ("next", "mean", "key", "shuffled", "off"):
            raise ValueError(f"Unknown memory mode {mode!r}")
        q, probes, step = self._queries(q, k, temperature, probes)
        if mode == "off" or len(q) == 0:
            return torch.zeros_like(q)
        with torch.autocast(device_type=self.device.type, enabled=False):
            return torch.cat([self._read(x, k, temperature, mode, probes) for x in q.split(step)])
