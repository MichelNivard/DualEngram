"""Offline checks for lagged load balancing of Model E's product-key router."""

import copy
import math
import unittest

import torch
from torch.nn import functional as F

from expert_memory import ExpertMemory


def _memory(rate=0.01):
    return ExpertMemory(16, slots_side=8, dim=8, topk=3, balance_rate=rate)


def _counts(rows, side=8):
    """Count marginal use of the final joint addresses, including repeated halves."""
    return torch.stack(
        [
            torch.bincount(index.flatten(), minlength=side)
            for index in (rows // side, rows % side)
        ]
    ).int()


def _ordered(rows, weights):
    index, permutation = rows.sort(dim=-1)
    return index, weights.gather(-1, permutation)


class BalancedExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1019)
        self.net = _memory()
        self.q = torch.randn(23, 128)

    def test_exact_biased_choices_and_unbiased_weights(self):
        reader = self.net.readers[0]
        self.assertEqual(reader.bias.dtype, torch.float32)
        self.assertEqual(reader.counts.dtype, torch.int32)
        self.assertEqual(reader.bias.shape, (2, 8))
        self.assertEqual(reader.counts.shape, (2, 8))
        self.assertFalse(reader.bias.requires_grad)
        reader.bias.copy_(torch.randn_like(reader.bias) * 1.4)
        q = self.q.requires_grad_()
        rows, mixing = reader.route(q)

        # Enumerate all 64 possible addresses independently of the two top-k steps.
        a, b = F.rms_norm(reader.keys, (64,), eps=1e-6).unbind()
        q1, q2 = F.rms_norm(q.view(-1, 2, 64), (64,), eps=1e-6).unbind(1)
        raw = ((q1 @ a.T).unsqueeze(-1) + (q2 @ b.T).unsqueeze(-2)).flatten(1)
        bias = (reader.bias[0, :, None] + reader.bias[1, None, :]).flatten()
        ranked = raw + 8.0 * bias
        expected = ranked.topk(3).indices.sort().values
        self.assertFalse(torch.equal(expected, raw.topk(3).indices.sort().values))
        torch.testing.assert_close(rows.sort().values, expected)
        weights = (raw.gather(1, rows) / math.sqrt(128)).softmax(-1)
        torch.testing.assert_close(mixing, weights, rtol=2e-5, atol=1e-6)
        self.assertFalse(
            torch.allclose(
                mixing, (ranked.gather(1, rows) / math.sqrt(128)).softmax(-1)
            )
        )
        torch.testing.assert_close(reader.counts, _counts(rows))

        # Differentiable routing weights must also depend on raw selected logits.
        values = torch.randn_like(mixing)
        inputs = (q, reader.keys)
        actual_grads = torch.autograd.grad((mixing * values).sum(), inputs)
        reference_grads = torch.autograd.grad((weights * values).sum(), inputs)
        for actual, ref in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual, ref, rtol=2e-5, atol=1e-6)

    def test_microbatch_lag_and_causal_order(self):
        r = self.net.readers[0]
        other = self.net.readers[1]
        baseline = copy.deepcopy(r)
        initial = r.bias.clone()
        ids, probs = baseline.route(self.q)
        early = r.route(self.q[:8])
        torch.testing.assert_close(_ordered(*early), _ordered(ids[:8], probs[:8]))
        torch.testing.assert_close(r.counts, _counts(ids[:8]))
        late = r.route(self.q[8:])
        torch.testing.assert_close(_ordered(*late), _ordered(ids[8:], probs[8:]))
        torch.testing.assert_close(r.counts, _counts(ids))
        torch.testing.assert_close(r.bias, initial)
        self.assertEqual(int(other.counts.count_nonzero()), 0)

        baseline.update_balance()
        r.update_balance()
        torch.testing.assert_close(r.bias, baseline.bias)
        self.assertEqual(int(r.counts.count_nonzero()), 0)
        self.assertGreater(int(r.bias.count_nonzero()), 0)
        torch.testing.assert_close(other.bias, initial)

        # The next step uses the updated routing, independently of other tokens.
        trial = self.q.clone()
        trial[8:] = torch.randn_like(trial[8:]) * 10
        a, b = r.route(trial)
        c, d = r.route(self.q)
        torch.testing.assert_close(_ordered(a[:8], b[:8]), _ordered(c[:8], d[:8]))

    def test_permutation_and_frozen_eval(self):
        duplicate = copy.deepcopy(self.net)
        order = torch.randperm(len(self.q))
        for a, b in zip(self.net.readers, duplicate.readers, strict=True):
            ids, p = a.route(self.q)
            ids2, p2 = b.route(self.q[order])
            torch.testing.assert_close(
                _ordered(ids[order], p[order]), _ordered(ids2, p2)
            )
            torch.testing.assert_close(a.counts, b.counts)
        self.net.update_balance()
        duplicate.update_balance()
        self.net.eval()
        for a, b in zip(self.net.readers, duplicate.readers, strict=True):
            torch.testing.assert_close(a.bias, b.bias)
            self.assertGreater(int(a.bias.count_nonzero()), 0)
            self.assertEqual(int(a.counts.count_nonzero()), 0)
            frozen = a.bias.clone()
            expected = _ordered(*b.route(self.q))
            with torch.inference_mode():
                torch.testing.assert_close(_ordered(*a.route(self.q)), expected)
                a.route(self.q.repeat(2, 1))
            a.route(self.q[:4])  # Eval also freezes counts with autograd enabled.
            torch.testing.assert_close(a.bias, frozen)
            self.assertEqual(int(a.counts.count_nonzero()), 0)

    def test_checkpoint_retains_bias_only_and_legacy_compatibility(self):
        for r in self.net.readers:
            r.route(self.q)
        self.net.update_balance()
        x = torch.randn(2, 5, 16)
        self.net(x, 0)
        self.assertEqual(int(self.net.readers[0].counts.sum()), 2 * 5 * 3 * 2)
        state = self.net.state_dict()
        clone = _memory()
        clone.load_state_dict(state, strict=True)
        for i, reader in enumerate(clone.readers):
            self.assertIn(f"readers.{i}.bias", state)
            self.assertNotIn(f"readers.{i}.counts", state)
            self.assertNotIn(f"readers.{i}.joint", state)
            self.assertEqual(int(reader.counts.count_nonzero()), 0)
            torch.testing.assert_close(reader.bias, self.net.readers[i].bias)
        self.net.eval()
        clone.eval()
        for i in range(2):
            torch.testing.assert_close(self.net(x, i), clone(x, i))
        original = ExpertMemory(16, slots_side=8, dim=8, topk=3)
        disabled = _memory(0.0)
        disabled.load_state_dict(original.state_dict(), strict=True)
        for reader in disabled.readers:
            self.assertFalse(hasattr(reader, "bias"))
            self.assertFalse(hasattr(reader, "counts"))
        torch.testing.assert_close(original(x, 0), disabled(x, 0))

    def test_per_reader_joint_diagnostics(self):
        histogram = {}
        for layer, reader in zip((4, 8), self.net.readers, strict=True):
            ids, _ = reader.route(self.q[:layer])
            count = torch.bincount(ids.flatten(), minlength=64)
            torch.testing.assert_close(reader.joint, count.int())
            histogram[layer] = count
        stats = self.net.update_balance(report=True)
        for layer, reader in zip((4, 8), self.net.readers, strict=True):
            count = histogram[layer]
            p = count[count > 0].double() / count.sum()
            name = f"expert{layer}_"
            self.assertEqual(stats[name + "rows"], len(p))
            self.assertAlmostEqual(stats[name + "peak_share"], float(p.max()), places=6)
            effective = (-(p * p.log()).sum()).exp()
            self.assertAlmostEqual(
                stats[name + "effective"], float(effective), delta=0.0051
            )
            self.assertEqual(int(reader.joint.count_nonzero()), 0)
            self.assertEqual(int(reader.counts.count_nonzero()), 0)
            torch.testing.assert_close(
                reader.bias.sum(1), torch.zeros(2), atol=1e-7, rtol=0
            )

    def test_mixed_precision_sparse_gradients(self):
        x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
        self.net.readers[0].route(self.q)
        self.net.update_balance()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = self.net(x, 0)
            loss = y.float().square().mean()
        loss.backward()
        self.assertEqual(y.dtype, x.dtype)
        self.assertTrue(self.net.slots.weight.grad.is_sparse)
        self.assertTrue(self.net.slots.weight.grad.coalesce().values().isfinite().all())
        self.assertTrue(self.net.readers[0].keys.grad.isfinite().all())
        self.assertGreater(float(self.net.readers[0].keys.grad.norm()), 0)

    def test_fixed_repeated_query_redistributes_load(self):
        # Nearly equal, distinct initial scores so a small adjustment suffices.
        # Every query is identical and the underlying keys remain frozen.
        reader = self.net.readers[0]
        with torch.no_grad():
            first = torch.tensor([0.00073, 0.001])[:, None] * torch.arange(8)[None, :]
            reader.keys.zero_()
            reader.keys[:, :, 0] = -first
            reader.keys[:, :, 1] = (1 - first.square()).sqrt()
        q = torch.zeros(16, 128)
        q[:, ::64] = 1.0
        ids, _ = reader.route(q)
        initial = reader.counts.clone()
        self.assertEqual(len(ids.unique()), 3)
        reader.update_balance()
        for counts, bias in zip(initial, reader.bias, strict=True):
            self.assertLess(float(bias[counts.argmax()]), float(bias[counts.argmin()]))
        total = initial.clone()
        for _ in range(31):
            current, _ = reader.route(q)
            torch.testing.assert_close(_counts(current), reader.counts)
            total += reader.counts
            reader.update_balance()
        self.assertTrue(bool((total.amax(1) < initial.amax(1) * 32).all()))
        self.assertTrue(bool(((total > 0).sum(1) > (initial > 0).sum(1)).all()))
        torch.testing.assert_close(total.sum(1), torch.full((2,), 32 * 16 * 3))


if __name__ == "__main__":
    unittest.main()
