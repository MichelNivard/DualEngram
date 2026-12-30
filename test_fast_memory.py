"""Numerical checks for the local memory optimizer, replay and boundaries."""

import unittest

import torch

from fast_memory import FastMemory, _distance, _select, _step_keys, _step_values


class LocalSteps(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(826)
        self.q = torch.randn(2, 2, 6, 3, dtype=torch.float64)
        self.keys = torch.randn(2, 2, 5, 3, dtype=torch.float64, requires_grad=True)
        self.d = _distance(self.q, self.keys)
        self.rows, self.prob, self.s, self.i = _select(self.d, 3)
        self.keep = torch.tensor([[False] * 2 + [True] * 4, [True] * 6])

    def test_exact_product_lookup(self):
        direct = ((self.q.unsqueeze(3) - self.keys.unsqueeze(2)) ** 2).sum(-1)
        torch.testing.assert_close(self.d, direct + 1e-3)
        left, right = (-self.d.log()).unbind(1)
        scores = (left[..., None] + right[..., None, :]).flatten(-2)
        best, index = scores.topk(3, dim=-1)
        prob, order = self.prob.sort(dim=-1, descending=True)
        torch.testing.assert_close(self.rows.gather(-1, order), index)
        torch.testing.assert_close(prob, best.softmax(-1))

    def test_key_step_matches_autograd(self):
        # Direct differentiation of the negative entropy, including masking.
        loss = 0.0
        for b in range(2):
            used = torch.zeros_like(self.d[b]).scatter(
                -1, self.i[b], self.s[b].softmax(-1)
            )
            p = used[:, self.keep[b]].mean(1)
            loss += (p * p.clamp_min(1e-12).log()).sum()
        grad = torch.autograd.grad(loss, self.keys)[0]
        self.assertGreater(float(grad.norm()), 0)
        with torch.no_grad():
            updated = _step_keys(self.keys, self.q, self.s, self.i, self.keep)
        torch.testing.assert_close(updated, self.keys - grad, rtol=1e-10, atol=1e-10)

    def test_value_step_matches_lookahead_and_collision_averaging(self):
        # Different queries deliberately collide with the first query.
        rows = self.rows.clone()
        rows[:, 3:5] = rows[:, :1]
        table = torch.randn(2, 25, 4, dtype=torch.float64)
        table[0].zero_()
        table.requires_grad_(True)
        pred = (
            table[torch.arange(2)[:, None, None], rows] * self.prob.unsqueeze(-1)
        ).sum(-2)
        targets = torch.randn_like(pred)
        gate = torch.rand(2, 6, 1, dtype=pred.dtype)
        err = ((pred[:, :-1] - targets[:, 1:]) ** 2).sum(-1)
        loss = (0.5 * err * gate[:, :-1, 0] * self.keep[:, :-1]).sum()
        grad = torch.autograd.grad(loss, table)[0]
        counts = torch.stack(
            [
                torch.bincount(rows[b, :-1][self.keep[b, :-1]].flatten(), minlength=25)
                for b in range(2)
            ]
        )
        self.assertGreater(int(counts.max()), 1)
        with torch.no_grad():
            old = table.clone()
            old[0].fill_(3.0)  # stale state from a previous document
            updated = _step_values(
                old,
                rows,
                self.prob,
                pred,
                targets,
                gate,
                self.keep,
                torch.tensor([False, True]),
            )
        torch.testing.assert_close(
            updated, table - grad / counts.clamp_min(1).unsqueeze(-1)
        )


class Causality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(109)
        self.layer = FastMemory(16, 5, 8, 3, 5)
        self.x = torch.randn(2, 23, 16)
        self.ids = torch.randint(0, 100, self.x.shape[:2])
        self.ids[0, [0, 6, 8, 17]] = 50256

    def test_replay_and_reset(self):
        x, ids = self.x, self.ids
        with torch.inference_mode():
            y = self.layer(x, ids)
            self.assertTrue(torch.equal(y[:, :5], x[:, :5]))
            self.assertTrue(torch.equal(y[0, 6:10], x[0, 6:10]))
            self.assertTrue(torch.equal(y[0, 17:20], x[0, 17:20]))
            self.assertFalse(torch.equal(y[1, 5:], x[1, 5:]))
            for stop in (1, 5, 6, 9, 10, 11, 20, 22):
                replay = self.layer(x[:, :stop], ids[:, :stop])
                torch.testing.assert_close(replay, y[:, :stop])
            # Perturb an earlier document and all tokens of the other sequence.
            z = x.clone()
            z[0, :8] = torch.randn_like(z[0, :8])
            z[1].mul_(-1)
            changed = self.layer(z, ids)
            torch.testing.assert_close(changed[0, 8:], y[0, 8:])
            # Repeated use with identical inputs never inherits previous writes.
            torch.testing.assert_close(self.layer(x, ids), y)
        with torch.no_grad():
            torch.testing.assert_close(self.layer(x, ids), y)

    def test_document_ending_at_chunk_boundary(self):
        x = self.x.clone().requires_grad_()
        ids = self.ids.clone()
        ids[1, 10] = 50256
        y = self.layer(x, ids)
        self.assertTrue(torch.equal(x[1, 10:15], y[1, 10:15]))
        y[1, 15:].sum().backward()
        self.assertEqual(float(x.grad[1, :10].abs().sum()), 0)
        self.assertGreater(float(x.grad[1, 10:15].abs().sum()), 0)
        self.assertEqual(float(x.grad[0].abs().sum()), 0)

    def test_gradients_and_mixed_precision(self):
        for dtype in (torch.float32, torch.bfloat16):
            self.layer.zero_grad(set_to_none=True)
            x = self.x.detach().to(dtype).requires_grad_()
            with torch.autocast(
                "cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
            ):
                y = self.layer(x, self.ids)
            self.assertEqual(y.dtype, dtype)
            y.float().square().sum().backward()
            self.assertTrue(bool(torch.isfinite(x.grad).all()))
            for name, p in self.layer.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(bool(torch.isfinite(p.grad).all()), name)
                self.assertGreater(float(p.grad.norm()), 0, name)

    def test_no_future_gradients(self):
        x = self.x.clone().requires_grad_()
        y = self.layer(x, self.ids)
        y[1, 11].sum().backward()
        self.assertEqual(float(x.grad[1, 12:].abs().sum()), 0)
        self.assertEqual(float(x.grad[1, 10].abs().sum()), 0)
        self.assertGreater(float(x.grad[1, :10].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
