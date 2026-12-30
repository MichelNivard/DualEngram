"""Small deterministic tests. No network, tokenizer, corpus or external bank required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import corpus
import probe
from bank import SentenceBank


class ProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_fixture_with_mmap(self):
        output = self.root / "probe.json"
        with (
            patch.object(probe, "resolve", side_effect=AssertionError),
            patch.object(corpus, "batches", side_effect=AssertionError),
            patch("torch.load", wraps=torch.load) as read,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            report = probe.main(["--fixture", "--output", str(output), "--threads", "1"])
        self.assertEqual(read.call_count, 2)
        for call in read.call_args_list:
            self.assertEqual(
                call.kwargs, {"map_location": "cpu", "weights_only": True, "mmap": True}
            )
        self.assertEqual(json.loads(output.read_text()), report)
        self.assertEqual(report["pairs"], 256)
        self.assertEqual(report["source"], "synthetic fixture")
        self.assertGreater(report["mean_minus_sampled"]["raw_cosine"], 0.1)
        for name in ("mean", "sampled"):
            scores = report[name]["raw_cosine"]
            for control in ("global_mean", "repeat_address", "shuffled"):
                self.assertGreater(scores["retrieved"], scores[control])

    def test_reconstruct_raw_successor(self):
        # Exhaustive retrieval via a single page. Predictions are dominated by
        # a nonzero common component, so forgetting to undo centering is obvious.
        q = torch.eye(12)
        y = F.normalize(0.7 * torch.ones_like(q) + q.roll(1, dims=1), dim=1)
        bank = SentenceBank.build([(q, y)], slots=12, page_size=16, device="cpu")
        report, raw, centered, mu = probe.score(bank, q, y, batch=3)
        scores, rows = (q @ bank.keys.float().T).topk(8)
        weights = (scores / 0.07).softmax(1)
        expected = (bank.values[rows].float() * weights[:, :, None]).sum(1)
        torch.testing.assert_close(raw.float(), F.cosine_similarity(expected, y))
        torch.testing.assert_close(centered.float(), F.cosine_similarity(expected - mu, y - mu))
        self.assertAlmostEqual(
            report["raw_cosine"]["global_mean"],
            F.cosine_similarity(mu[None], y).mean().item(),
            places=6,
        )
        self.assertAlmostEqual(
            report["raw_cosine"]["repeat_address"],
            F.cosine_similarity(q, y).mean().item(),
            places=6,
        )
        self.assertNotEqual(mu.data_ptr(), bank.value_mean.data_ptr())

    def test_pairs_inside_documents_before_filtering(self):
        # Doc A = (1, 2), doc B = (3, 0, 4), doc C = (5, 6, 7).
        # Neither 2 -> 3 nor 3 -> 4 should ever become a query/target pair.
        emb = np.array([1, 2, 3, 0, 4, 5, 6, 7], dtype=np.float32)[:, None]
        starts = np.array([True, False, True, False, False, True, False, False])
        part = corpus.CorpusBatch(None, None, emb, None, None, starts)
        with patch.object(corpus, "batches", return_value=(p for p in (part,))) as stream:
            q, y = probe.held_out(2)
        self.assertEqual(stream.call_args.kwargs["split"], "test")
        self.assertEqual(stream.call_args.kwargs["seed"], 91)
        self.assertFalse(stream.call_args.kwargs["prefetch"])
        self.assertEqual(q.flatten().tolist(), [1.0, 5.0])
        self.assertEqual(y.flatten().tolist(), [2.0, 6.0])
        with self.assertRaises(ValueError):
            probe.valid_pairs([part], 20001)
        with self.assertRaises(ValueError):
            probe.valid_pairs([], 1)

    def test_local_paths_and_matched_support(self):
        x = torch.eye(5)
        left = self.root / "bank.pt"
        right = self.root / "other.pt"
        SentenceBank.build([(x, x)], slots=5, device="cpu").save(left)
        SentenceBank.build([(x, x)], slots=4, device="cpu").save(right)
        self.assertEqual(probe.resolve(self.root)[0], left)
        self.assertEqual(probe.resolve(right)[0], right)
        with self.assertRaisesRegex(ValueError, "Bank rows differ"):
            probe.compare({"mean": left, "sampled": right}, x, x)

    def test_public_download_uses_resolved_snapshot(self):
        with patch("huggingface_hub.HfApi") as api, patch("huggingface_hub.hf_hub_download") as get:
            api.return_value.model_info.return_value.sha = "ab" * 20
            get.return_value = str(self.root / "bank.pt")
            _, record = probe.resolve("owner/fixture", "tag")
        api.assert_called_once_with(token=False)
        api.return_value.model_info.assert_called_once_with("owner/fixture", revision="tag")
        get.assert_called_once_with("owner/fixture", "bank.pt", revision="ab" * 20, token=False)
        self.assertEqual(record["revision"], "ab" * 20)


if __name__ == "__main__":
    unittest.main()
