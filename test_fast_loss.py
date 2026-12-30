"""Run python test_fast_loss.py. TRITON_INTERPRET=1 exercises kernels on CPU.

On a GPU with enough free memory, set BENCHMARK_FAST_LOSS=1 to measure
the production shape, including backward and excluding the final projection.
"""

import os
import unittest
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F

import fast_loss as fl


class FastLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cpu_and_noncontiguous_fallback(self):
        for dtype in (torch.float32, torch.float64):
            x = torch.randn(101, 9, dtype=dtype).T.requires_grad_()
            y = torch.tensor([2, -100, 0, 100, 8, 24, 98, 1, 33])
            with patch.object(fl, "_ready", side_effect=AssertionError("not CUDA")):
                actual = fl.training_loss(x, y)
            expected = F.cross_entropy(x, y)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, x), torch.autograd.grad(expected, x)
            )

    def test_reject_bad_labels(self):
        with self.assertRaises((IndexError, RuntimeError)):
            fl.training_loss(torch.zeros(3, 10), torch.tensor([0, 1, 10]))

    def test_check_failure_cached(self):
        with (
            patch.object(fl, "_CHECKED", {}),
            patch.object(fl, "_check", side_effect=RuntimeError) as check,
        ):
            with self.assertWarnsRegex(UserWarning, "Using PyTorch"):
                self.assertFalse(fl._ready(torch.device("cpu"), 9))
            self.assertFalse(fl._ready(torch.device("cpu"), 9))
            self.assertEqual(check.call_count, 1)

    @unittest.skipUnless(
        fl.triton is not None
        and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
        "Requires a GPU or TRITON_INTERPRET=1",
    )
    def test_kernels_against_torch(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for vocab in [2, 4096, 4097, 50304]:
            fl._check(device, vocab)

        # Entirely masked vocabulary tile, very large shift, and ignored targets.
        x = torch.full((4, 5000), 8192.0, device=device, dtype=torch.bfloat16)
        x[0, :4096] = -torch.inf
        x[1, 3002] = 8256
        x.requires_grad_()
        for labels in ([4999, 3002, -100, 4], [-100] * 4):
            y = torch.tensor(labels, device=device)
            actual = fl._TiledCE.apply(x, y)
            expected = F.cross_entropy(x.float(), y)
            torch.testing.assert_close(actual, expected, equal_nan=True)
            (got,) = torch.autograd.grad(-0.25 * actual, x)
            (ref,) = torch.autograd.grad(-0.25 * expected, x)
            torch.testing.assert_close(got.float(), ref.float(), rtol=0.01, atol=1e-9)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and fl.triton is not None
        and torch.cuda.is_bf16_supported(),
        "Requires a GPU supporting BF16 and Triton",
    )
    def test_public_cuda_autocast(self):
        x = torch.randn(
            33, 50304, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        y = torch.arange(len(x), device="cuda")
        y[::3] = -100
        with (
            patch.object(fl, "_ENABLED", True),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            actual = fl.training_loss(x, y)
            self.assertTrue(fl._CHECKED[(x.device, x.shape[-1])])
            expected = F.cross_entropy(x, y)
        torch.testing.assert_close(actual, expected)
        (got,) = torch.autograd.grad(actual / 8, x)
        (ref,) = torch.autograd.grad(expected / 8, x)
        torch.testing.assert_close(got.float(), ref.float(), rtol=0.01, atol=1e-9)

    @unittest.skipUnless(
        os.getenv("BENCHMARK_FAST_LOSS") == "1"
        and torch.cuda.is_available()
        and fl.triton is not None
        and torch.cuda.is_bf16_supported(),
        "Optional large CUDA benchmark",
    )
    def test_benchmark_cuda(self):
        rows, vocab = 16384, 50304
        x = torch.randn(
            rows, vocab, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        y = torch.randint(vocab, (rows,), device="cuda")
        self.assertTrue(fl._ready(x.device, vocab))

        def step(fn):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(x, y)
            torch.autograd.grad(loss / 8, x)

        with patch.object(fl, "_ENABLED", True):
            for fn in (F.cross_entropy, fl.training_loss):
                for _ in range(3):
                    step(fn)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
                pairs = [
                    (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    for _ in range(10)
                ]
                for start, end in pairs:
                    start.record()
                    step(fn)
                    end.record()
                torch.cuda.synchronize()
                ms = median(start.elapsed_time(end) for start, end in pairs)
                peak = torch.cuda.max_memory_allocated() - baseline
                print(f"{fn.__name__} {ms:.2f} ms, {peak / 1e9:.2f} GB extra peak")


if __name__ == "__main__":
    unittest.main()
