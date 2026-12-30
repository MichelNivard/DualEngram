"""CPU product quantization and mergeable sentence-pair summaries.

Fit once on reference addresses. Distribute that *same file* to all workers.
Use an independent seed per worker for the uniform representative pair.
Each worker records FP32 sums, I32 support and a matched FP16 key/value pair
with the largest independent random priority in each occupied cell. On disk
the sums become unnormalized FP16 means. Merge with count weighting, never
by averaging the worker means. Empty cells emit no rows.
"""

from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from threadpoolctl import ThreadpoolController, threadpool_limits

_DEFAULT_SIZES = (50, 50, 50, 20)
_MAX_COUNT = np.iinfo(np.int32).max
_BLOCK = 16384


def _write(path, tensors, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "data"
        save_file(tensors, staged, metadata=metadata)
        staged.replace(path)


def _matrix(x, dim=None):
    x = np.asarray(x, dtype=np.float32, order="C")
    if x.ndim != 2 or not x.shape[1] or (dim is not None and x.shape[1] != dim):
        raise ValueError("Expected an [N, dim] embedding matrix")
    return x


def _lengths(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def _unit(x):
    return x / np.maximum(_lengths(x)[:, None], np.float32(1e-12))


def _fit_group(z, k, rng, iters):
    """Spherical Lloyd steps followed by calibration of the marginal occupancies."""
    n, d = z.shape
    subset = _unit(z[rng.choice(n, min(n, 65536), replace=False)])
    centers = subset[:k].copy()
    offsets = np.zeros(k, np.float32)
    for _ in range(iters):
        scores = subset @ centers.T
        scores += offsets
        labels = scores.argmax(1)
        support = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, subset)
        live = _lengths(sums) > 0
        centers[live] = _unit(sums[live])
        offsets -= 0.13 / np.sqrt(d) * np.log((support + 1) / (len(subset) / k + 1))
    # Unnormalized subgroup scores compile into one linear projection at read
    # time. Calibrate those scores on the entire bootstrap sample. A fixed
    # bias gently discourages large cells. Each marginal can still be unequal.
    scores = z @ centers.T
    for _ in range(5):
        labels = np.argmax(scores + offsets, axis=1)
        support = np.bincount(labels, minlength=k)
        offsets -= 0.2 / np.sqrt(d) * np.log((support + 1) / (n / k + 1))
    return centers, offsets


class Codebook:
    """A fixed product code. Centroids and PCA are folded into one affine map."""

    def __init__(self, weights, bias, sizes, threads):
        self.sizes = tuple(int(k) for k in sizes)
        self.dim = weights.shape[0]
        self.slots = prod(self.sizes)
        if (
            not self.sizes
            or min(self.sizes) < 1
            or self.slots > _MAX_COUNT
            or threads < 1
            or weights.shape != (self.dim, sum(self.sizes))
            or bias.shape != (sum(self.sizes),)
        ):
            raise ValueError("Invalid product code dimensions")
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.bias = np.ascontiguousarray(bias, dtype=np.float32)
        self.threads = threads
        self._controller = ThreadpoolController()
        digest = sha256(np.asarray((*self.sizes, self.dim), dtype="<i4").tobytes())
        digest.update(self.weights.tobytes())
        digest.update(self.bias.tobytes())
        self.fingerprint = digest.hexdigest()

    @classmethod
    def fit(cls, keys, sizes=_DEFAULT_SIZES, seed=7, threads=2, iters=8, shrinkage=0.15):
        """Learn from addresses only, e.g. a 400k-row sample of Potion embeddings.

        Adjacent PCA axes rotate between product groups. Partial whitening
        reduces dominance by a few high-variance axes. The shrinkage term
        prevents amplification of near-zero-variance directions.
        """
        sizes = tuple(int(k) for k in sizes)
        x = _matrix(keys)
        d = x.shape[1]
        if not sizes or min(sizes) < 1 or len(sizes) > d or prod(sizes) > _MAX_COUNT:
            raise ValueError("Invalid subspace sizes")
        if threads < 1 or iters < 1 or not 0 < shrinkage <= 1:
            raise ValueError("Invalid fit settings")
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite bootstrap keys")
        lengths = _lengths(x)
        if np.any(lengths == 0):
            x = x[lengths > 0]
            lengths = lengths[lengths > 0]
        if len(x) < max(sizes):
            raise ValueError("Need at least one valid example per subspace centroid")
        rng = np.random.default_rng(seed)
        with threadpool_limits(limits=threads, user_api="blas"):
            x = x / lengths[:, None]
            mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
            x -= mean
            cov = (x.T @ x) / len(x)
            eig, rotation = np.linalg.eigh(cov.astype(np.float64))
            eig = np.maximum(eig, 0)
            if eig.mean() < 1e-15:
                raise ValueError("Bootstrap keys have no variation")
            shrink = np.sqrt((1 - shrinkage) * eig + shrinkage * eig.mean())
            projection = (rotation / shrink).astype(np.float32)[:, ::-1]
            weights, bias = [], []
            for group, k in enumerate(sizes):
                part = np.ascontiguousarray(projection[:, group :: len(sizes)])
                part /= np.float32(np.sqrt(part.shape[1]))
                centers, offset = _fit_group(x @ part, k, rng, iters)
                w = part @ centers.T
                weights.append(w)
                bias.append(offset - mean @ w)
        return cls(np.concatenate(weights, axis=1), np.concatenate(bias), sizes, threads)

    def save(self, path):
        _write(
            path,
            {"weights": self.weights, "bias": self.bias, "sizes": np.asarray(self.sizes, np.int32)},
            {"format": "sentence-pq-v1", "fingerprint": self.fingerprint},
        )

    @classmethod
    def load(cls, path, threads=2):
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
            code = cls(
                f.get_tensor("weights"), f.get_tensor("bias"), f.get_tensor("sizes"), threads
            )
        if meta.get("format") != "sentence-pq-v1" or meta.get("fingerprint") != code.fingerprint:
            raise ValueError("Product code fingerprint mismatch")
        return code

    def _route(self, unit_keys):
        with self._controller.limit(limits=self.threads, user_api="blas"):
            scores = unit_keys @ self.weights
        scores += self.bias
        ids = np.zeros(len(unit_keys), dtype=np.int32)
        start = 0
        for width in self.sizes:
            ids *= width
            ids += scores[:, start : start + width].argmax(axis=1).astype(np.int32)
            start += width
        return ids

    def route(self, keys):
        """Return int32 addresses, or -1 for zero embeddings."""
        x = _matrix(keys, self.dim)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite lookup keys")
        ids = np.empty(len(x), np.int32)
        for start in range(0, len(x), _BLOCK):
            part = x[start : start + _BLOCK]
            lengths = _lengths(part)
            out = self._route(part / np.maximum(lengths[:, None], np.float32(1e-12)))
            out[lengths == 0] = -1
            ids[start : start + len(part)] = out
        return ids


class Accumulator:
    """One writer per shard. Supply distinct seeds to independent sample shards."""

    def __init__(self, code, samples=True, seed=7):
        self.code = code
        shape = (code.slots, code.dim)
        self.counts = np.zeros(code.slots, np.int32)
        self.key_sums = np.zeros(shape, np.float32)
        self.value_sums = np.zeros(shape, np.float32)
        self._rng = np.random.default_rng(seed)
        self.priority = None
        if samples:
            # 64 random bits make accidental ties negligible even for huge cells.
            self.priority = np.zeros(code.slots, np.uint64)
            self.sample_keys = np.zeros(shape, np.float16)
            self.sample_values = np.zeros(shape, np.float16)

    def _add_block(self, keys, values):
        lengths = _lengths(keys)
        good = (lengths > 0) & (_lengths(values) > 0)
        if not good.all():
            keys, values, lengths = keys[good], values[good], lengths[good]
        if not len(keys):
            return 0
        ids = self.code._route(keys / lengths[:, None])
        if self.priority is not None:
            priority = self._rng.bit_generator.random_raw(len(keys))
            order = np.lexsort((priority, ids))
        else:
            order = ids.argsort(kind="stable")
        # Update one row per distinct address first. Only colliding examples
        # need the slower scatter-add. The last row has the highest priority.
        ordered = ids[order]
        last = np.empty(len(ids), bool)
        last[:-1] = ordered[:-1] != ordered[1:]
        last[-1] = True
        winners = order[last]
        rows = ids[winners]
        before = self.counts[rows]
        changes = np.diff(np.flatnonzero(last), prepend=-1)
        if (before + changes > _MAX_COUNT).any():
            raise OverflowError("Cell support exceeds I32 capacity")
        extras = order[~last]
        for sums, x in ((self.key_sums, keys), (self.value_sums, values)):
            sums[rows] += x[winners]
            if len(extras):
                np.add.at(sums, ids[extras], x[extras])
        if self.priority is not None:
            take = (before == 0) | (priority[winners] > self.priority[rows])
            chosen = winners[take]
            target = rows[take]
            self.priority[target] = priority[chosen]
            self.sample_keys[target] = keys[chosen]
            self.sample_values[target] = values[chosen]
        self.counts[rows] = before + changes
        return len(ids)

    def add(self, keys, values):
        """Add aligned raw inputs. Zero-vector pairs are ignored. Return count added."""
        keys, values = _matrix(keys, self.code.dim), _matrix(values, self.code.dim)
        if keys.shape != values.shape:
            raise ValueError("Expected aligned key and successor matrices")
        if not np.isfinite(keys).all() or not np.isfinite(values).all():
            raise ValueError("Nonfinite reference embeddings")
        return sum(
            self._add_block(keys[i : i + _BLOCK], values[i : i + _BLOCK])
            for i in range(0, len(keys), _BLOCK)
        )

    def stats(self):
        support = self.counts[self.counts > 0]
        pairs = int(support.sum(dtype=np.int64))
        occupied = len(support)
        sq = (support.astype(np.float64) ** 2).sum()
        return {
            "pairs": pairs,
            "slots": self.code.slots,
            "dim": self.code.dim,
            "occupied": occupied,
            "empty": self.code.slots - occupied,
            "min_support": int(support.min()) if occupied else 0,
            "max_support": int(support.max()) if occupied else 0,
            "mean_support": pairs / occupied if occupied else 0.0,
            "effective_slots": float(pairs * pairs / sq) if pairs else 0.0,
            "samples": self.priority is not None,
        }

    def _groups(self, batch_size):
        if batch_size < 1:
            raise ValueError("Expected a positive batch size")
        ids = np.flatnonzero(self.counts)
        for start in range(0, len(ids), batch_size):
            yield ids[start : start + batch_size]

    def means(self, batch_size=_BLOCK):
        """Yield unnormalized (mean address, mean successor, I32 support) batches."""
        for ids in self._groups(batch_size):
            count = self.counts[ids]
            divisor = count.astype(np.float32)[:, None]
            yield self.key_sums[ids] / divisor, self.value_sums[ids] / divisor, count

    def samples(self, batch_size=_BLOCK):
        """Yield original paired FP16 rows in the same live-cell order as means()."""
        if self.priority is None:
            raise ValueError("Representative samples were disabled")
        for ids in self._groups(batch_size):
            yield self.sample_keys[ids], self.sample_values[ids]

    def save(self, path):
        """Store raw FP16 means and exact int32 counts, plus optional samples."""
        tensors = {"counts": self.counts}
        divisor = np.maximum(self.counts, 1).astype(np.float32)[:, None]
        for name, sums in (("keys", self.key_sums), ("values", self.value_sums)):
            means = np.empty(sums.shape, np.float16)
            np.divide(sums, divisor, out=means, dtype=np.float32)
            tensors[name] = means
        if self.priority is not None:
            tensors.update(
                priority=self.priority,
                sample_keys=self.sample_keys,
                sample_values=self.sample_values,
            )
        _write(path, tensors, {"format": "sentence-means-v1", "fingerprint": self.code.fingerprint})

    def merge(self, path):
        """Count-weighted merge in bounded slices. Return added pair count."""
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
            if (
                meta.get("format") != "sentence-means-v1"
                or meta.get("fingerprint") != self.code.fingerprint
            ):
                raise ValueError("Incompatible sentence codebook or partial format")
            specs = {
                "counts": ("I32", [self.code.slots]),
                "keys": ("F16", list(self.key_sums.shape)),
                "values": ("F16", list(self.value_sums.shape)),
            }
            if self.priority is not None:
                specs.update(
                    priority=("U64", [self.code.slots]),
                    sample_keys=specs["keys"],
                    sample_values=specs["values"],
                )
            if not set(specs).issubset(f.keys()):
                raise ValueError("Partial lacks required tensors or samples")
            tensors = {name: f.get_slice(name) for name in specs}
            for name, tensor in tensors.items():
                if (tensor.get_dtype(), tensor.get_shape()) != specs[name]:
                    raise ValueError("Partial tensor dimensions or dtype differ")
            counts = tensors["counts"][:]
            if (counts < 0).any() or (counts > _MAX_COUNT - self.counts).any():
                raise OverflowError("Invalid or overflowing I32 support")
            for start in range(0, self.code.slots, _BLOCK):
                s = slice(start, min(self.code.slots, start + _BLOCK))
                count = counts[s]
                if not count.any():
                    continue
                divisor = count.astype(np.float32)[:, None]
                for name, sums in (("keys", self.key_sums), ("values", self.value_sums)):
                    x = tensors[name][s]
                    sums[s] += x.astype(np.float32) * divisor
                if self.priority is not None:
                    p = tensors["priority"][s]
                    take = (count > 0) & ((self.counts[s] == 0) | (p > self.priority[s]))
                    self.priority[s][take] = p[take]
                    self.sample_keys[s][take] = tensors["sample_keys"][s][take]
                    self.sample_values[s][take] = tensors["sample_values"][s][take]
                self.counts[s] += count
            return int(counts.sum(dtype=np.int64))
