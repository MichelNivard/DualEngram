"""Tests for causal, shared sparse expert retrieval."""

import math
import unittest

import torch
from torch.nn import functional as F

from expert_memory import ExpertMemory
from network import RowRMS


class ExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(218)
        torch.set_num_threads(1)
        self.net = ExpertMemory(32, slots_side=16, dim=16, topk=8)
        self.x = torch.randn(2, 7, 32)

    def test_exact_grid_and_dtype(self):
        with torch.device("meta"):
            net = ExpertMemory(704)
        self.assertEqual(net.slots.weight.shape, (2_433_600, 512))
        self.assertEqual(net.slots.weight.nbytes, 2_492_006_400)
        self.assertEqual(net.slots.weight.dtype, torch.bfloat16)
        self.assertEqual(len(net.readers), 2)
        self.assertIsNone(net.slots.padding_idx)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 1_247_305_090)

    def test_routing_against_exhaustive_search(self):
        q = torch.randn(19, 128)
        for reader in self.net.readers:
            ids, weights = reader.route(q)
            a, b = F.rms_norm(reader.keys, (64,), eps=1e-6).unbind()
            keys = torch.cat((a.repeat_interleave(16, 0), b.repeat(16, 1)), 1)
            query = F.rms_norm(q.view(-1, 2, 64), (64,), eps=1e-6).flatten(1)
            logits = (query @ keys.T) / math.sqrt(128)
            best, indices = logits.topk(8)
            self.assertTrue(torch.equal(ids.sort().values, indices.sort().values))
            torch.testing.assert_close(
                weights, logits.gather(1, ids).softmax(-1), rtol=2e-5, atol=1e-6
            )
            torch.testing.assert_close(weights.sum(1), torch.ones(len(best)))

    def test_one_neuron_experts(self):
        reader = self.net.readers[0]
        h = F.rms_norm(self.x.flatten(0, 1), (32,), eps=1e-6)
        q, z = reader.project(h).split((128, 16), -1)
        rows, mixing = reader.route(q)
        u, v = self.net.slots.weight[rows].float().chunk(2, -1)
        coeff = mixing * F.silu((z[:, None, :] * u).sum(-1))
        y = F.rms_norm((coeff[..., None] * v).sum(1), (16,), eps=1e-6)
        delta = reader.output(y) * reader.gate(h).sigmoid()
        torch.testing.assert_close(
            self.net(self.x, 0), self.x + delta.reshape_as(self.x)
        )

    def test_read_only_and_causal(self):
        self.net.eval()
        table = self.net.slots.weight.detach().clone()
        with torch.inference_mode():
            a = self.net(self.x, 0)
            b = self.net(self.x, 1)
            self.assertFalse(torch.equal(a, b))
            changed = self.x.clone()
            changed[:, 4:] = 0
            changed[1] = torch.randn_like(changed[1])
            torch.testing.assert_close(self.net(changed, 0)[0, :4], a[0, :4])
            torch.testing.assert_close(self.net(self.x[:, :4], 1), b[:, :4])
            self.assertTrue(torch.equal(table, self.net.slots.weight))
            self.net.slots.weight.zero_()
            for idx in (0, 1):
                torch.testing.assert_close(self.net(self.x, idx), self.x)

    def test_shared_sparse_updates_and_inactive_rows(self):
        x = self.x.requires_grad_(True)
        weight = self.net.slots.weight
        initial = weight.detach().clone()
        opt = RowRMS(weight, lr=0.0015)
        for _ in range(2):
            output = self.net(self.net(x, 0), 1)
            output.square().mean().backward()
        self.assertTrue(weight.grad.is_sparse)
        self.assertTrue(x.grad.isfinite().all())
        grad = weight.grad.float().coalesce()
        self.assertTrue(grad.values().isfinite().all())
        for part in grad.values().chunk(2, -1):
            self.assertGreater(part.norm(), 0)
        for p in self.net.readers.parameters():
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.norm(), 0)
        touched = torch.zeros(weight.size(0), dtype=torch.bool)
        touched[grad.indices()[0]] = True
        self.assertFalse(touched.all())
        opt.step()
        self.assertTrue(torch.equal(weight[~touched], initial[~touched]))
        self.assertFalse(torch.equal(weight[touched], initial[touched]))

    def test_row_zero_is_used(self):
        reader = self.net.readers[0]
        q = reader.keys[:, 0].flatten().detach()[None, :]
        ids, _ = reader.route(q)
        self.assertTrue(ids.eq(0).any())
        self.net.slots(ids).sum().backward()
        self.assertTrue(self.net.slots.weight.grad.coalesce().indices().eq(0).any())

    def test_autocast_bfloat16(self):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = self.net(self.net(self.x.bfloat16(), 0), 1)
            self.assertEqual(out.dtype, torch.bfloat16)
            loss = out.float().square().mean()
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertTrue(self.net.slots.weight.grad.is_sparse)
        self.assertTrue(self.net.slots.weight.grad.coalesce().values().isfinite().all())

    def test_configuration(self):
        for args in [(32, 3, 0, 2), (32, 2, 16, 3), (32, 4, 16, 1)]:
            with self.assertRaises(ValueError):
                ExpertMemory(*args)
        with self.assertRaises(ValueError):
            self.net(self.x, -1)


if __name__ == "__main__":
    unittest.main()
