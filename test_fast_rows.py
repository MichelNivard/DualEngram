"""Offline and CUDA validation for sparse RowRMS.

Set TRITON_INTERPRET=1 to run the Triton kernels on a CPU.
"""

import os
import unittest
from unittest.mock import patch

import torch

import fast_rows as fr
from network import RowRMS

_KERNELS = fr.triton is not None and (
    os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()
)


class FastRowsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cpu_falls_back_unchanged(self):
        emb = torch.nn.Embedding(8, 128, sparse=True, dtype=torch.bfloat16)
        emb(torch.tensor([0, 3, 5, 5, 5])).sum().backward()
        before = emb.weight.detach().clone()
        state = {}
        with patch.object(fr, "_ready", side_effect=AssertionError("not CUDA")):
            self.assertFalse(fr.step_fast(emb.weight, state, {}))
        self.assertEqual(state, {})
        self.assertTrue(torch.equal(before, emb.weight))

    def test_check_failure_cached(self):
        with (
            patch.object(fr, "_CHECKED", {}),
            patch.object(fr, "_check", side_effect=RuntimeError) as check,
        ):
            with self.assertWarnsRegex(UserWarning, "Using PyTorch"):
                self.assertFalse(fr._ready(torch.device("cpu"), 512))
            self.assertFalse(fr._ready(torch.device("cpu"), 512))
            self.assertEqual(check.call_count, 1)

    @unittest.skipUnless(_KERNELS, "Requires CUDA or TRITON_INTERPRET=1")
    def test_kernels_against_coalesced_reference(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for width in (128, 256, 512):
            fr._check(device, width)

    @unittest.skipUnless(_KERNELS, "Requires CUDA or TRITON_INTERPRET=1")
    def test_reuse_across_shapes_and_zero_sum(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scratch = (
            torch.zeros(4096, device=device),
            torch.empty(32, dtype=torch.int32, device=device),
        )
        for width, n in [(128, 32), (512, 8), (128, 32)]:
            p = torch.zeros(n, width, dtype=torch.bfloat16, device=device)
            v = torch.full((n,), 0.25, device=device)
            ids = torch.tensor([n - 1, 0, 0, n - 1, 2, n - 1], device=device)
            vals = torch.ones(len(ids), width, dtype=p.dtype, device=device)
            vals[2].neg_()
            vals[4].zero_()
            fr._run(p, v, ids, vals, scratch, 0.01, 0.9, 1e-8)
            ref_v = torch.full_like(v, 0.25)
            ref_v[0] = ref_v[2] = 0.225
            ref_v[-1] = 1.125
            torch.testing.assert_close(v, ref_v)
            self.assertEqual(int(p[:-1].count_nonzero()), 0)
            self.assertEqual(int(scratch[0].count_nonzero()), 0)
            torch.testing.assert_close(
                p[-1].float(),
                torch.full((width,), -0.03 / 1.125**0.5, device=device),
                rtol=0.008,
                atol=1e-8,
            )

    @unittest.skipUnless(
        fr.triton is not None
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(),
        "Requires a BF16 GPU",
    )
    def test_full_steps(self):
        for width in (128, 512):
            p = torch.nn.Embedding(
                203, width, device="cuda", sparse=True, dtype=torch.bfloat16
            )
            q = torch.nn.Embedding(
                203, width, device="cuda", sparse=True, dtype=torch.bfloat16
            )
            with torch.no_grad():
                p.weight.zero_()
                q.weight.zero_()
            ref = RowRMS(q.weight, lr=0.002)
            state = {}
            with patch.object(fr, "_ENABLED", True):
                for _ in range(3):
                    ix = torch.randint(0, 173, (10000,), device="cuda")
                    ix[5:7000] = 0
                    g = torch.randint(-4, 5, (len(ix), width), device="cuda").bfloat16()
                    for m in (p, q):
                        m.zero_grad(set_to_none=True)
                        m(ix).backward(g)
                    with patch.object(fr, "_ENABLED", False):
                        ref.step()
                    self.assertTrue(fr.step_fast(p.weight, state, ref.param_groups[0]))
                    torch.testing.assert_close(state["v"], ref.state[q.weight]["v"])
                    torch.testing.assert_close(
                        p.weight.float(), q.weight.float(), atol=0.00005, rtol=0.01
                    )
                    self.assertEqual(set(state), {"v"})


if __name__ == "__main__":
    unittest.main()
