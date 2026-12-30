"""Corpus invariants. First use fetches GPT-2 BPE files via tiktoken.

Set LIVE_CORPUS=1 for a real FineWeb-Edu range read and frozen Potion check.
"""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from corpus import BOS, CorpusEncoder, batches, document_split


class MockEncoder:
    """Distinct equal-length inputs get distinct reproducible vectors."""
    def encode(self, texts, **kwargs):
        return np.array([list(hashlib.sha256(t.encode()).digest()) * 8 for t in texts],
                        dtype=np.float32)


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = CorpusEncoder(model=MockEncoder())

    def test_plain_no_encoder(self):
        docs = ["Thé 🌤! Wait... 🦖?", "x=3.14. More? 😁", "tail", "", "a<|endoftext|>b"]
        expected = self.encoder.encode_docs(docs)
        with patch("corpus._load_potion", side_effect=AssertionError("Potion accessed")), \
                patch.object(self.encoder.codec, "decode_single_token_bytes",
                             side_effect=AssertionError("Token decoding")):
            plain = CorpusEncoder(plain=True)
            self.assertIsNone(plain.model)
            np.testing.assert_array_equal(plain.is_boundary, self.encoder.is_boundary)
            for b in (plain.encode_docs(docs), plain.encode_tokens(expected.tokens)):
                for name in ("tokens", "boundaries", "doc_starts", "sentence_starts", "next_starts"):
                    np.testing.assert_array_equal(getattr(b, name), getattr(expected, name))
                self.assertEqual(b.embeddings.shape, (0, 256))
                self.assertTrue((b.sentence_ids == -1).all())
                self.assertEqual([x.shape for x in b.pairs()], [(0, 256), (0, 256)])

    def test_plain_same_split_order_and_targets(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "plain.parquet"
            docs = [f"Record {i}. More? Yes!" for i in range(500)]
            pq.write_table(pa.table({"text": docs}), src, row_group_size=17)
            opts = dict(paths=[src], target_tokens=100)
            plain = CorpusEncoder(plain=True)
            for split in ("train", "test", "memory"):
                normal = list(batches(split, encoder=self.encoder, **opts))
                baseline = list(batches(split, encoder=plain, workers=2, **opts))
                self.assertEqual(len(normal), len(baseline))
                for x, y in zip(normal, baseline):
                    np.testing.assert_array_equal(x.tokens[:-1], y.tokens[:-1])
                    np.testing.assert_array_equal(x.tokens[1:], y.tokens[1:])
                    np.testing.assert_array_equal(x.next_starts, y.next_starts)

    def test_exact_alignment(self):
        b = self.encoder.encode_docs(["A. B! C? tail", "no end", "D. E."])
        self.assertEqual(self.encoder.decode(b.tokens), "A. B! C? tailno endD. E.")
        self.assertEqual(b.sentence_ids.tolist(),
                         [-1, -1, 0, 0, 1, 1, 2, 2, -1, -1, -1, -1, -1, 3, 3, 4])
        self.assertEqual(np.flatnonzero(b.next_starts).tolist(), [2, 4, 6, 13])
        self.assertEqual(np.flatnonzero(b.boundaries).tolist(), [2, 4, 6, 13, 15])
        self.assertEqual(b.sentence_starts.tolist(), [True, False, False, True, False])
        exp = MockEncoder().encode(["A.", " B!", " C?", "D.", " E."])
        np.testing.assert_array_equal(b.embeddings, exp)
        q, v = b.pairs()
        np.testing.assert_array_equal(q, exp[[0, 1, 3]])
        np.testing.assert_array_equal(v, exp[[1, 2, 4]])

    def test_unicode_prefix_and_generation(self):
        b = self.encoder.encode_docs(["Thé 🌤! Wait... 🦖?", "x=3.14. More? 😁"])
        for i in range(1, len(b.tokens) + 1):
            prefix = self.encoder.encode_tokens(b.tokens[:i])
            np.testing.assert_array_equal(prefix.embeddings, b.embeddings[:b.boundaries[:i].sum()])
            np.testing.assert_array_equal(prefix.sentence_ids, b.sentence_ids[:i])
            np.testing.assert_array_equal(prefix.boundaries, b.boundaries[:i])
        np.testing.assert_array_equal(b.embeddings[0], MockEncoder().encode(["Thé 🌤!"])[0])
        b = self.encoder.encode_prompt("a<|endoftext|>b")
        self.assertEqual(b.doc_starts.sum(), 1)
        self.assertEqual(b.embeddings.shape, (0, 256))
        self.assertTrue(np.all(b.sentence_ids == -1))
        self.assertEqual(self.encoder.encode_tokens([BOS]).sentence_ids.tolist(), [-1])

    def test_documents_and_splits(self):
        docs = [f"Record {i}. More." for i in range(2000)]
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "data.parquet"
            pq.write_table(pa.table({"text": docs}), src, row_group_size=21)
            opts = dict(encoder=self.encoder, paths=[src], target_tokens=100)

            def collect(it):
                result = []
                for b in it:
                    offsets = np.flatnonzero(b.doc_starts)
                    result.extend(self.encoder.decode(seq) for seq in np.split(b.tokens, offsets[1:]))
                return result

            groups = {name: set(collect(batches(name, **opts))) for name in ("train", "memory", "test")}
            self.assertTrue(all(groups.values()))
            self.assertEqual(set.union(*groups.values()), set(docs))
            self.assertEqual(sum(map(len, groups.values())), len(docs))
            for doc in docs:
                self.assertIn(doc, groups[document_split(doc)[0]])
            parts = [set(collect(batches(shards=2, shard=i, **opts))) for i in range(2)]
            self.assertFalse(parts[0] & parts[1])
            self.assertEqual(parts[0] | parts[1], groups["train"])
            serial = list(batches(**opts))
            parallel = list(batches(workers=3, start_batch=2, **opts))
            self.assertEqual(len(parallel), len(serial) - 2)
            for x, y in zip(serial[2:], parallel):
                for field in vars(x):
                    np.testing.assert_array_equal(getattr(x, field), getattr(y, field))

    def test_background_exception(self):
        with self.assertRaises((FileNotFoundError, OSError)):
            next(batches(paths=["/nonexistent/split.parquet"], encoder=self.encoder, workers=2))

    @unittest.skipUnless(os.getenv("LIVE_CORPUS") == "1", "requires model and corpus access")
    def test_integration(self):
        enc = CorpusEncoder()
        stream = batches("memory", target_tokens=8000, encoder=enc, prefetch=False)
        b = next(stream)
        stream.close()
        self.assertGreater(len(b.embeddings), 5)
        np.testing.assert_allclose(np.linalg.norm(b.embeddings[:5], axis=1), 1.0, atol=1e-5)
        prefix = enc.encode_tokens(b.tokens[:np.flatnonzero(b.boundaries)[4] + 1])
        np.testing.assert_allclose(prefix.embeddings, b.embeddings[:5], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
