"""Cross-module checks for the matched two-hour experiments."""

import dataclasses
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cached_generation import CachedDecoder
from generate import load_model
from network import Config, Model, build_optimizers
from publish import Publisher
from train import fraction, regroup, stream


class MatchedScheduleTests(unittest.TestCase):
    def test_schedule(self):
        steps = 19200
        start = 12480
        for i in (0, 179, 180, start, start + 1, steps - 1):
            self.assertEqual(
                fraction(i, 0, 6800, steps), fraction(i, 6710, 6720, steps)
            )
        self.assertAlmostEqual(fraction(0, 0, 6800, steps), 1 / 180)
        self.assertEqual(fraction(179, 20, 6800, steps), 1.0)
        self.assertEqual(fraction(start, 0, 6800, steps), 1.0)
        self.assertLess(fraction(start + 1, 0, 6800, steps), 1.0)
        self.assertAlmostEqual(fraction(steps - 1, 0, 6800, steps), 0.1)

    def test_regroup_preserves_ids_and_targets_across_blocks(self):
        args = SimpleNamespace(batch=2, context=3, read="next", learned=False)
        parts = [
            SimpleNamespace(tokens=np.arange(lo, lo + n), next_starts=np.zeros(n))
            for lo, n in [(0, 23), (36, 34)]
        ]
        ref = list(stream(lambda split: iter(parts), None, args))
        self.assertEqual(len(ref), 8)
        for factor in (1, 2, 4, 8):
            digest = hashlib.sha256()
            raw = stream(lambda split: iter(parts), None, args, digest=digest)
            batches = list(regroup(raw, factor))
            self.assertEqual(len(batches), 8 // factor)
            for i in (0, 1):
                torch.testing.assert_close(
                    torch.cat([b[i] for b in batches]), torch.cat([b[i] for b in ref])
                )
            expected = hashlib.sha256()
            for x, y, *_ in ref:
                expected.update(x.numpy().astype("<u2").tobytes())
                expected.update(y.numpy().astype("<u2").ravel()[-1:].tobytes())
            self.assertEqual(expected.digest(), digest.digest())


class LayerTwoTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = Config(
            sentence=False,
            token=True,
            token_layer=2,
            width=32,
            depth=8,
            heads=4,
            buckets=128,
            token_dim=8,
            context=24,
            expert_dim=16,
            expert_side=16,
            fast_dim=16,
            fast_side=8,
            fast_chunk=4,
        )
        torch.manual_seed(17)
        self.control = Model(self.cfg)
        torch.manual_seed(17)
        self.e = Model(dataclasses.replace(self.cfg, layer_e=True))
        self.ids = torch.tensor(
            [
                [50256, 3, 7, 9, 10, 9, 16, 5, 14, 7, 0, 9, 8, 2, 13, 16, 12],
                [50256, 6, 9, 14, 15, 12, 17, 5, 3, 9, 9, 5, 2, 2, 7, 12, 19],
            ]
        )

    def test_matched_initialization_and_position(self):
        for name, val in self.control.state_dict().items():
            torch.testing.assert_close(val, self.e.state_dict()[name], atol=0, rtol=0)
        stages = []
        for name, mod in [
            ("attn1", self.e.blocks[0].qkv),
            ("gate", self.e.token_gate),
            ("attn2", self.e.blocks[1].qkv),
            ("experts", self.e.expert),
            ("attn4", self.e.blocks[3].qkv),
            ("fast", self.e.fast),
            ("attn7", self.e.blocks[6].qkv),
            ("attn8", self.e.blocks[7].qkv),
        ]:
            mod.register_forward_hook(lambda m, i, o, n=name: stages.append(n))
        self.e(self.ids)
        self.assertEqual(
            stages,
            [
                "attn1",
                "gate",
                "attn2",
                "experts",
                "attn4",
                "fast",
                "attn7",
                "experts",
                "attn8",
            ],
        )
        torch.testing.assert_close(
            self.e(self.ids, mode="off"), self.control(self.ids), atol=0, rtol=0
        )

    def test_causal(self):
        with torch.no_grad():
            full = self.e(self.ids)
            modified = self.ids.clone()
            modified[:, 9:] = 41
            modified[:, 11] = 50256
            torch.testing.assert_close(full[:, :9], self.e(modified)[:, :9])
            self.assertTrue(
                (full[:, 8:] != self.e(self.ids, mode="no_fast")[:, 8:]).any()
            )
            self.assertTrue((full != self.e(self.ids, mode="no_expert")).any())

    def test_optimizer_coverage(self):
        opts = build_optimizers(self.e)
        trained = [id(p) for o in opts for g in o.param_groups for p in g["params"]]
        self.assertCountEqual(trained, [id(p) for p in self.e.parameters()])
        self.e(self.ids, targets=self.ids.roll(-1, 1)).backward()
        for name, p in self.e.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertEqual(
                p.grad.is_sparse, name in ("slots.weight", "expert.slots.weight")
            )
            if not p.grad.is_sparse:
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        for o in opts:
            o.step()

    def test_publish_reload_and_generation(self):
        for net in [self.control, self.e]:
            with tempfile.TemporaryDirectory() as out:
                p = Publisher(None, Path(out), "token", net.cfg, None, "local")
                p.checkpoint(net, {}, final=True)
                loaded, bank = load_model(out)
                dec = CachedDecoder(loaded, bank)
                self.assertIsNone(bank)
                with torch.no_grad():
                    actual = net(self.ids)
                    pred = dec.prefill(self.ids[:, :8])
                    torch.testing.assert_close(pred, actual[:, 7], rtol=3e-4, atol=2e-6)
                    for i in range(8, 12):
                        pred = dec.step(self.ids[:, i])
                        torch.testing.assert_close(
                            pred, actual[:, i], rtol=3e-4, atol=2e-6
                        )


if __name__ == "__main__":
    unittest.main()
