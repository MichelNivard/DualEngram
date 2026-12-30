"""Offline unit tests. No web data or credentials required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# isort: split
import topic_prompts as panel


class FakeCodec:
    """Encode the document number and offset separately in each fake token."""

    def encode_to_numpy(self, text, disallowed_special):
        assert disallowed_special == ()
        if text == "short":
            return np.arange(382)
        if text == "contains eot":
            a = np.arange(383)
            a[382] = panel.BOS
            return a
        return int(text) * 400 + np.arange(383)


class TopicPromptTests(unittest.TestCase):
    def data(self):
        docs = [str(x) for x in range(60)]
        return panel.select(
            docs + ["short", "contains eot", "<|endoftext|>", "7"], FakeCodec()
        )

    def test_group_sample_fixed(self):
        picks = panel.group_ids()
        self.assertEqual(picks[:6], [175, 39, 25, 99, 11, 172])
        self.assertEqual(len(set(picks)), 48)
        self.assertTrue(all(0 <= i < 183 for i in picks))
        self.assertEqual(panel.SOURCE, "sample/10BT/013_00000.parquet")

    def test_shapes_alignment_and_determinism(self):
        p, r, stats = self.data()
        self.assertEqual(
            (stats["heldout_documents"], stats["eligible_documents"]), (64, 60)
        )
        self.assertEqual((p.shape, r.shape), ((48, 128), (48, 256)))
        self.assertEqual((p.dtype, r.dtype), (np.dtype("int64"), np.dtype("int64")))
        self.assertTrue(np.all(p[:, 0] == panel.BOS))
        self.assertEqual(len(np.unique(p[:, 1])), 48)
        self.assertFalse(np.all(np.diff(p[:, 1]) >= 0))
        whole = np.concatenate((p[:, 1:], r), axis=1)
        np.testing.assert_array_equal(whole, whole[:, :1] + np.arange(383))
        p2, r2, _ = self.data()
        self.assertEqual(panel.digest(p, r), panel.digest(p2, r2))
        self.assertEqual(panel.digest(p, r), panel.digest(np.asfortranarray(p), r))

    def test_no_padding_or_silent_replacement(self):
        with self.assertRaises(ValueError):
            panel.select(["0"] * 48, FakeCodec())
        p, r, _ = self.data()
        r[17, 100] = panel.BOS
        with self.assertRaises(ValueError):
            panel.digest(p, r)

    def test_digest_detects_tampering(self):
        p, r, _ = self.data()
        expected = panel.digest(p, r)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(panel, "EXPECTED", expected),
        ):
            path = Path(d) / "fixture.npz"
            np.savez(path, prompts=p, reference=r)
            self.assertEqual(panel.verify(path), expected)
            r[1, 5] += 1
            np.savez(path, prompts=p, reference=r)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                panel.verify(path)

    def test_reject_full_read_or_excess(self):
        ranges = panel.Ranges()
        with patch.object(
            panel, "urlopen", side_effect=AssertionError("network access")
        ):
            with self.assertRaises(ValueError):
                ranges.read(0, panel.FILE_BYTES)
            ranges.budget = 1
            with self.assertRaises(RuntimeError):
                ranges.read(4, 2)


if __name__ == "__main__":
    unittest.main()
