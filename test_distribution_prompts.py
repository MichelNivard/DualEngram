"""Offline sampling tests. Uses synthetic text and the same pinned pySBD run."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

# isort: split
import distribution_prompts as panel


class ByteCodec:
    def encode_to_numpy(self, text, disallowed_special):
        assert disallowed_special == ()
        return np.frombuffer(text.encode(), dtype=np.uint8)

    def decode(self, tokens):
        return tokens.astype(np.uint8).tobytes().decode()


class Splitter:
    """Supply exact artificial pySBD spans, including omitted chunks."""

    def __init__(self, chunks):
        self.chunks = chunks

    def segment(self, text):
        start = 0
        spans = []
        for chunk in self.chunks:
            pos = text.index(chunk, start)
            start = pos + len(chunk)
            spans.append(SimpleNamespace(sent=chunk, start=pos, end=start))
        return spans


class DistributionPromptTests(unittest.TestCase):
    def setUp(self):
        self.codec = ByteCodec()

    def test_pinned_design(self):
        keys = panel.group_ids()
        self.assertEqual(keys[:4], [(1, 10), (1, 583), (1, 125), (1, 194)])
        self.assertEqual(len(set(keys)), 205)
        self.assertEqual({i for i, _ in keys}, {1, 2, 3, 4, 5})
        for i in panel.SHARDS:
            self.assertEqual(sum(f == i for f, _ in keys), 41)

    def test_pysbd_natural_order(self):
        doc = "Dr. Smith visited Bristol. A train arrived! Was it late? No, it was early. Then he went home."
        actual = panel.first_passage(doc, panel.segmenter(), self.codec)
        self.assertEqual(
            [self.codec.decode(t) for t in actual],
            [
                "Dr. Smith visited Bristol.",
                "A train arrived!",
                "Was it late?",
                "No, it was early.",
            ],
        )

    def test_invalid_span_or_missing_text_breaks_adjacency(self):
        first = ["One sentence.", "Next sentence."]
        good = ["A new beginning.", "Second.", "Third!", "Fourth?"]
        for invalid in [
            "A heading",
            "250.",
            "a" * 201 + ".",
            "<|endoftext|>.",
            "ignored text",
        ]:
            text = " ".join(first + [invalid] + good)
            pieces = first + ([] if invalid == "ignored text" else [invalid]) + good
            actual = panel.first_passage(text, Splitter(pieces), self.codec)
            self.assertEqual([self.codec.decode(x) for x in actual], good)

    def test_boundaries_and_lengths(self):
        for size in [4, 99]:
            pieces = ["a" * (size - 1) + ".", "b" * 199 + ".", "Hi!", "c."]
            passage = panel.first_passage(
                " ".join(pieces), Splitter(pieces), self.codec
            )
            self.assertEqual(len(passage[0]), size)
            self.assertEqual(len(passage[1]), 200)
        for size in [3, 100]:
            pieces = ["a" * (size - 1) + ".", "Second.", "Third.", "Fourth."]
            self.assertIsNone(
                panel.first_passage(" ".join(pieces), Splitter(pieces), self.codec)
            )

    def test_deduplication_determinism_padding_and_hash(self):
        docs = [
            f"Document number {i} begins. A second sentence. Then the third. The fourth sentence."
            for i in range(10)
        ]
        docs.append(docs[1])
        values, eligible, unique = panel.select(
            docs, self.codec, panel.segmenter(), n=8
        )
        self.assertEqual((eligible, unique), (11, 10))
        self.assertEqual(values["prompts"].shape, (8, 100))
        self.assertEqual(values["natural"].shape, (8, 3, 200))
        with patch.object(panel, "N", 8):
            fingerprint = panel.digest(values)
            other = panel.select(docs, self.codec, panel.segmenter(), n=8)[0]
            self.assertEqual(panel.digest(other), fingerprint)
            with (
                tempfile.TemporaryDirectory() as d,
                patch.object(panel, "EXPECTED", fingerprint),
            ):
                file = Path(d) / "panel.npz"
                np.savez(file, **values)
                self.assertEqual(panel.verify(file), fingerprint)
                values["natural"][2, 0, 1] += 1
                np.savez(file, **values)
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    panel.verify(file)
            values["prompts"][3, -1] = 55
            with self.assertRaisesRegex(ValueError, "padding"):
                panel.digest(values)
        with self.assertRaisesRegex(ValueError, "Too few"):
            panel.select(docs, self.codec, panel.segmenter(), n=11)

    def test_range_limits(self):
        ranges = panel.Ranges()
        with patch.object(
            panel, "urlopen", side_effect=AssertionError("network access")
        ):
            with self.assertRaises(ValueError):
                ranges.read(2, 0, panel.SHARDS[2][0])
            ranges.budget = 1
            with self.assertRaises(RuntimeError):
                ranges.read(2, 4, 2)


if __name__ == "__main__":
    unittest.main()
