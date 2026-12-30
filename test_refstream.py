"""Reference stream checks. LIVE_REFERENCE=1 adds a real Hub range read."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import refstream as rs


class UnitModel:
    def encode(self, texts, normalize=True, max_length=None):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            if t.strip().startswith("drop"):
                continue
            out[i, ord(t.strip()[0])] = 1.0
        return out


class RefTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "source.parquet"

    def test_alignment_and_cap(self):
        docs = ["A. B! C? D. E. end", "F... G. drop. H. I!", "J?", "K. L.",
                "no punctuation", None, ""]
        pq.write_table(pa.table({"text": docs}), self.path, row_group_size=1)
        options = dict(paths=[self.path], model=UnitModel(), batch_size=3)
        with patch.object(rs, "document_split", return_value=("memory", 0)):
            for workers in [0, 2]:
                results = list(rs.pairs(**options, workers=workers, target_pairs=None))
                q, v = (np.concatenate(x, axis=0) for x in zip(*results))
                self.assertEqual(q.dtype, np.float32)
                self.assertEqual("".join(map(chr, q.argmax(axis=1))), "ABCDFHK")
                self.assertEqual("".join(map(chr, v.argmax(axis=1))), "BCDEGIL")
                self.assertTrue(all(0 < len(a) <= 3 for a, _ in results))
            capped = list(rs.pairs(**options, target_pairs=5))
            self.assertEqual(sum(len(x) for x, _ in capped), 5)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                list(rs.pairs(**options, target_pairs=8))
        self.assertTrue(self.path.is_file())

    def test_split(self):
        docs = [f"A {i}. B. C?" for i in range(500)]
        pq.write_table(pa.table({"text": docs}), self.path, row_group_size=32)
        eligible = sum(rs.document_split(doc, 91)[0] == "memory" for doc in docs)
        stream = rs.pairs(paths=[self.path], model=UnitModel(), target_pairs=None, batch_size=13)
        self.assertEqual(sum(len(q) for q, _ in stream), 2 * eligible)

    def test_inventory_and_bootstrap(self):
        fake = tuple(f"{i:04d}.parquet" for i in range(472))
        with patch.object(rs, "inventory", return_value=fake):
            boot = rs.files(bootstrap=True)
            self.assertEqual(boot, fake[:1])
            shards = [rs.files(shard=i, shard_count=16) for i in range(16)]
            self.assertEqual(sorted(x for s in shards for x in s), list(fake[1:]))
            self.assertEqual(shards[4], rs.files(shard=4, shard_count=16))
            with self.assertRaises(ValueError):
                rs.files(shard=4, shard_count=16, bootstrap=True)

    def test_evict_lookahead_and_preserve_unrelated_files(self):
        untouched = self.root / "retain"
        untouched.touch()

        def mock_fetch(name, directory):
            directory.mkdir(parents=True)
            out = directory / name
            out.touch()
            return out

        with patch.object(rs, "_fetch", side_effect=mock_fetch):
            files = rs._downloaded(["a", "b", "c"], self.root)
            a = next(files)
            self.assertTrue(a.exists())
            b = next(files)
            self.assertFalse(a.exists())
            self.assertTrue(b.exists())
            files.close()
            self.assertEqual(list(self.root.iterdir()), [untouched])

    @unittest.skipUnless(os.getenv("LIVE_REFERENCE") == "1", "requires live dataset and model")
    def test_real_sample(self):
        from huggingface_hub import HfFileSystem
        for sample in rs.COUNTS:
            self.assertEqual(len(rs.inventory(sample)), rs.COUNTS[sample])
        name, = rs.files(bootstrap=True)
        uri = f"datasets/{rs.REPO}@{rs.REVISION}/{name}"
        with HfFileSystem().open(uri, "rb", block_size=8 << 20, cache_type="readahead") as handle:
            table = pq.ParquetFile(handle).read_row_group(0, columns=["text"])
        pq.write_table(table, self.path)
        q, v = next(rs.pairs(paths=[self.path], target_pairs=2048, workers=0))
        for x in [q, v]:
            self.assertEqual(x.shape, (2048, 256))
            self.assertEqual(x.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
