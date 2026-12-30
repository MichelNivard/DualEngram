"""Small public-data-free tests for shard alignment, means and paired sampling."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from aggregate import Accumulator, Codebook
from safetensors import safe_open


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(815)
        raw = rng.standard_normal((16000, 32), dtype=np.float32)
        raw[:, :4] *= 2
        cls.x = unit(raw)
        cls.y = unit(rng.standard_normal(raw.shape, dtype=np.float32) + 0.4 * cls.x)
        cls.code = Codebook.fit(cls.x[:8000], sizes=(5, 5, 5, 4), threads=1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_code_roundtrip_and_heldout_balance(self):
        self.code.save(self.root / "shared")
        other = Codebook.load(self.root / "shared", threads=2)
        keys = self.x[8000:]
        ids = self.code.route(keys)
        self.assertEqual(self.code.fingerprint, other.fingerprint)
        np.testing.assert_array_equal(ids, other.route(keys))
        self.assertEqual(ids.dtype, np.int32)
        self.assertGreaterEqual(ids.min(), 0)
        self.assertLess(ids.max(), self.code.slots)
        for k in reversed(self.code.sizes):
            hist = np.bincount(ids % k, minlength=k)
            self.assertLess(hist.std() / hist.mean(), 0.15)
            ids //= k
        self.assertEqual(other.route(np.zeros((1, self.code.dim)))[0], -1)

    def test_default_product_and_similarity(self):
        rng = np.random.default_rng(8149)
        z = unit(rng.standard_normal((4096, 256), dtype=np.float32))
        code = Codebook.fit(z[:3072], iters=3, threads=1)
        self.assertEqual((code.slots, code.dim), (2_500_000, 256))
        got = code.route(z[3072:])
        near = code.route(unit(z[3072:] + 0.001 * z[:1024]))
        far = code.route(z[:1024])
        self.assertGreater((got == near).mean(), 0.9)
        self.assertLess((got == far).mean(), 0.01)

    def test_collisions_mean_norm_and_mask(self):
        a = Accumulator(self.code)
        self.assertEqual(a.stats()["pairs"], 0)
        keys = np.tile(self.x[0], (100, 1))
        keys[1] = 0
        vals = self.y[:100].copy()
        vals[2] = 0
        self.assertEqual(a.add(keys, vals), 98)
        q, v, n = next(a.means())
        np.testing.assert_allclose(q[0], self.x[0], atol=2e-6)
        np.testing.assert_allclose(v[0], np.delete(vals, [1, 2], axis=0).mean(0), atol=2e-6)
        self.assertEqual(n.dtype, np.int32)
        self.assertEqual(n.tolist(), [98])
        self.assertLess(np.linalg.norm(v), 0.5)
        self.assertEqual(a.stats()["occupied"], 1)
        json.dumps(a.stats(), allow_nan=False)

    def test_samples_prefer_largest_priority_and_preserve_pairs(self):
        seed = 126
        a = Accumulator(self.code, seed=seed)
        b = Accumulator(self.code, seed=seed)
        a.add(self.x, self.y)
        for k in range(0, len(self.x), 311):
            b.add(self.x[k : k + 311], self.y[k : k + 311])
        np.testing.assert_array_equal(a.counts, b.counts)
        np.testing.assert_array_equal(a.priority, b.priority)
        np.testing.assert_array_equal(a.sample_keys, b.sample_keys)
        np.testing.assert_array_equal(a.sample_values, b.sample_values)
        ids = self.code.route(self.x)
        score = np.random.default_rng(seed).bit_generator.random_raw(len(self.x))
        winners = np.array([np.argmax(np.where(ids == i, score, 0)) for i in np.unique(ids)])
        samples = list(a.samples(19))
        q, v = (np.concatenate(blocks) for blocks in zip(*samples))
        self.assertEqual(q.dtype, np.float16)
        np.testing.assert_array_equal(q, self.x[winners].astype(np.float16))
        np.testing.assert_array_equal(v, self.y[winners].astype(np.float16))

    def test_shard_merge_and_lossy_means(self):
        full, left, right = (Accumulator(self.code, seed=seed) for seed in range(3))
        full.add(self.x, self.y)
        for name, acc, part in (("l", left, slice(1000)), ("r", right, slice(1000, None))):
            acc.add(self.x[part], self.y[part])
            acc.save(self.root / name)
        merged = Accumulator(self.code)
        self.assertEqual(merged.merge(self.root / "l"), 1000)
        self.assertEqual(merged.merge(self.root / "r"), 15000)
        expected = np.maximum(left.priority, right.priority)
        np.testing.assert_array_equal(merged.priority, expected)
        np.testing.assert_array_equal(merged.counts, full.counts)
        for attr in ("sample_keys", "sample_values"):
            want = np.where(
                (left.priority > right.priority)[:, None], getattr(left, attr), getattr(right, attr)
            )
            np.testing.assert_array_equal(getattr(merged, attr), want)
        q, v, n = next(merged.means())
        x, y, m = next(full.means())
        np.testing.assert_array_equal(m, n)
        np.testing.assert_allclose(q, x, atol=2.5e-4)
        np.testing.assert_allclose(v, y, atol=2.5e-4)
        other = Accumulator(self.code)
        for name in ("r", "l"):
            other.merge(self.root / name)
        np.testing.assert_array_equal(other.sample_values, merged.sample_values)
        self.assertEqual(other.stats(), merged.stats())

    def test_multi_slice_means_only_and_errors(self):
        code = Codebook.fit(self.x[:4096], sizes=(15, 15, 8, 10), iters=2, threads=1)
        a = Accumulator(code, samples=False)
        a.add(self.x, self.y)
        file = self.root / "partial"
        a.save(file)
        with safe_open(file, framework="numpy") as f:
            self.assertEqual(set(f.keys()), {"keys", "values", "counts"})
        b = Accumulator(code, samples=False)
        self.assertEqual(b.merge(file), len(self.x))
        np.testing.assert_array_equal(b.counts, a.counts)
        with self.assertRaises(ValueError):
            Accumulator(code).merge(file)
        with self.assertRaises(ValueError):
            next(a.samples())
        with self.assertRaises(ValueError):
            Accumulator(self.code).merge(file)
        with self.assertRaises(ValueError):
            a.add(self.x, self.y[:-1])
        with self.assertRaises(ValueError):
            a.add(self.x[:1], self.y[:1] * np.inf)
        with self.assertRaises(ValueError):
            Codebook.fit(np.ones((128, 16), np.float32))

    def test_support_overflow(self):
        a = Accumulator(self.code)
        address = self.code.route(self.x[:1])[0]
        a.counts[address] = np.iinfo(np.int32).max
        with self.assertRaises(OverflowError):
            a.add(self.x[:1], self.y[:1])


if __name__ == "__main__":
    unittest.main()
