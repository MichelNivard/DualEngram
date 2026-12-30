"""Partial fast memory graph integration checks."""

import copy
import unittest

import torch

from fast_memory import FastMemory
from graph_fast import graph_fast


class TestGraphFast(unittest.TestCase):
    def test_cpu_unchanged(self):
        m = FastMemory(16, 8, 8, 2, 8)
        f = m.forward
        self.assertFalse(graph_fast(m, 2, 32, 16))
        self.assertEqual(f, m.forward)
        self.assertNotIn("forward", m.__dict__)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "Requires CUDA with BF16",
    )
    def test_cuda_gradients_and_training_state(self):
        m = FastMemory(128, 32, 32, 8, 64).cuda()
        ref = copy.deepcopy(m)
        for p in m.parameters():
            p.grad = torch.ones_like(p)
        rng = torch.cuda.get_rng_state()
        self.assertTrue(graph_fast(m, 4, 256, 128))
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng))
        self.assertEqual(list(m.state_dict()), list(ref.state_dict()))
        for p in m.parameters():
            torch.testing.assert_close(p.grad, torch.ones_like(p))
        m.zero_grad(set_to_none=True)
        for _ in range(3):
            x = torch.randn(
                4, 256, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True
            )
            ids = torch.zeros(4, 256, dtype=torch.int32, device="cuda")
            ids[:, 103] = 50256
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, b = m(x, ids), ref(x, ids)
            a.float().sum().backward()
            b.float().sum().backward()
        for p, q in zip(m.parameters(), ref.parameters()):
            self.assertLess(
                float((p.grad - q.grad).norm() / q.grad.norm().clamp_min(1e-8)), 0.05
            )
        with torch.no_grad():
            m.eval()
            x = x.float()[:1, :104]
            ids = ids[:1, :104]
            torch.testing.assert_close(m(x, ids), ref(x, ids), atol=0.003, rtol=0.003)


if __name__ == "__main__":
    unittest.main()
