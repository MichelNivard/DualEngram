"""An exhaustive single-page cross-check of the eight-neighbor probe."""

import unittest
import torch
import torch.nn.functional as F

from bank import SentenceBank
from neighbors import analyze, within


class NeighborsTests(unittest.TestCase):
    def test_within(self):
        x = torch.randn(4, 8, 11)
        pairs = torch.stack(
            [
                F.cosine_similarity(x[:, i], x[:, j], dim=1)
                for i in range(8)
                for j in range(i)
            ]
        )
        self.assertEqual(pairs.shape[0], 28)
        torch.testing.assert_close(within(x), pairs.mean(0))

    def test_metrics(self):
        torch.manual_seed(7)
        keys, values = (F.normalize(t, dim=1) for t in torch.randn(2, 30, 16))
        bank = SentenceBank.build(
            [(keys, values)], slots=30, device="cpu", page_size=64
        )
        q = keys[:5]
        y = values[:5]
        res = analyze(bank, q, y, batch=2)
        self.assertEqual(res["pairs"], 5)
        self.assertEqual(res["near_exact"], 5)
        metrics = res["metrics"]
        sims, ids = (q @ bank.keys.float().T).topk(8)
        prediction = (
            bank.values[ids].float() * (sims / 0.07).softmax(1)[:, :, None]
        ).sum(1)
        self.assertAlmostEqual(
            metrics["next_to_weighted_successors"]["mean"],
            F.cosine_similarity(prediction, y).mean().item(),
            places=5,
        )
        for i in range(8):
            self.assertAlmostEqual(
                metrics[f"query_to_rank_{i + 1}"]["mean"],
                F.cosine_similarity(q, bank.keys[ids[:, i]].float()).mean().item(),
                places=5,
            )
        self.assertIsNone(metrics["query_to_eight"]["excluding_near_exact"])


if __name__ == "__main__":
    unittest.main()
