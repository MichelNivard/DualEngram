import math
import unittest

import torch

from balance_probe import replay
from expert_memory import _Reader
from network import Config, Model
from reliance_e import MODES, measure, summarize


class RelianceTests(unittest.TestCase):
    def test_bias_replay_is_disjoint_and_leaves_reader_unchanged(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        reader = _Reader(16, 24, 16, 8).eval()
        q = torch.randn(1, 128) + torch.randn(576, 128) * 0.09
        rows = reader.route(q)[0].numpy()
        before = {k: v.clone() for k, v in reader.state_dict().items()}
        rng = torch.get_rng_state()
        probe = replay(
            reader, q, rows, train_end=256, test_begin=320, chunk=2, rate=0.08
        )
        self.assertEqual(probe["updates"], 128)
        self.assertEqual(probe["test_positions"], 256)
        self.assertGreater(probe["balanced"]["distinct"], probe["original"]["distinct"])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for k, v in reader.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))
        with self.assertRaises(ValueError):
            replay(reader, q, rows, train_end=200, test_begin=100, chunk=2)

    def test_change_directly_from_mean_loss(self):
        items = {m: [2, 3] for m in MODES}
        items["no_fast"] = [1, 4]
        items["no_expert"] = [2, 4]
        r = summarize(items)
        self.assertAlmostEqual(r["no_fast"]["delta_ppl_pct"], 0)
        self.assertEqual(r["no_fast"]["windows_hurt"], 1)
        self.assertAlmostEqual(r["no_expert"]["delta_ppl_pct"], 100 * math.expm1(0.5))
        items["off"] = [1]
        with self.assertRaises(ValueError):
            summarize(items)

    def test_inference_hooks(self):
        torch.manual_seed(97)
        torch.set_num_threads(1)
        cfg = Config(
            token=True,
            sentence=False,
            token_layer=2,
            layer_e=True,
            width=32,
            heads=4,
            depth=8,
            context=16,
            buckets=256,
            token_dim=8,
            expert_dim=16,
            expert_side=16,
            fast_dim=16,
            fast_side=8,
            fast_chunk=4,
        )
        net = Model(cfg).eval()
        tokens = torch.randint(100, 300, (33,))
        result, routes = measure(net, tokens)
        fast, trace = measure(net, tokens, ablate=False)
        self.assertEqual(fast["scores"], {})
        self.assertEqual(fast["mean_gate"], result["mean_gate"])
        for a, b in zip(routes, trace, strict=True):
            self.assertTrue((a == b).all())
        self.assertEqual(result["windows"], 2)
        self.assertEqual(len(routes), 2)
        for ids in routes:
            self.assertEqual(ids.shape, (32, 8))
            self.assertTrue(ids.min() >= 0 and ids.max() < 256)
        self.assertEqual(set(result["scores"]), set(MODES))
        with torch.no_grad():
            for mode in MODES:
                scores = net(tokens[:-1].reshape(2, 16), mode=mode)
                loss = torch.nn.functional.cross_entropy(
                    scores.flatten(0, 1), tokens[1:]
                )
                self.assertAlmostEqual(
                    result["scores"][mode]["nll"], loss.item(), places=5
                )
        with self.assertRaises(ValueError):
            measure(net, tokens[:32])


if __name__ == "__main__":
    unittest.main()
