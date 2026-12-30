"""Run python test_bank.py, optionally with TRITON_INTERPRET=1 on CPU."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bank as module
import torch
import torch.nn.functional as F
from bank import SentenceBank


class BankTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7853)
        self.x, self.y = torch.randn(2, 173, 21)
        self.bank = SentenceBank.build(
            zip(self.x.split(32), self.y.split(32)), slots=173, device="cpu", page_size=16
        )

    def test_exact_paired_storage(self):
        b = self.bank
        self.assertEqual(len(b), len(self.x))
        self.assertTrue(b.lengths.gt(0).all() and b.lengths.le(16).all())
        self.assertEqual(int(b.lengths.sum()), len(self.x))
        self.assertTrue(torch.equal(b.starts, b.lengths.cumsum(0) - b.lengths))
        self.assertEqual(b.keys.dtype, torch.float16)
        self.assertEqual(b.values.dtype, torch.float16)
        # Reordering must preserve each aligned pair.
        reorder = (b.keys.float() @ F.normalize(self.x).T).argmax(1)
        self.assertEqual(len(torch.unique(reorder)), len(self.x))
        torch.testing.assert_close(b.keys, F.normalize(self.x).half()[reorder])
        torch.testing.assert_close(b.values, F.normalize(self.y).half()[reorder])
        torch.testing.assert_close(b.value_mean, b.values.float().mean(0))

    def test_all_pages_match_exhaustive(self):
        b = self.bank
        q = torch.randn(13, self.x.shape[1])
        for k in (1, 8, 217):
            sims, ids = (F.normalize(q) @ b.keys.float().T).topk(min(k, len(b)), dim=1)
            for mode, values, mean in (
                ("next", b.values, b.value_mean),
                ("key", b.keys, b.key_mean),
            ):
                weights = (sims / 0.13).softmax(1)
                exact = (weights[:, :, None] * values[ids].float()).sum(1) - mean
                got = b.lookup(q, k=k, temperature=0.13, probes=b.stats()["pages"], mode=mode)
                torch.testing.assert_close(got, exact, atol=1e-6, rtol=1e-5)

    def test_sparse_probe_masks_and_control(self):
        b = self.bank
        q = torch.cat((self.x[:3], torch.zeros_like(self.x[:1]))).requires_grad_()
        # One page only, with k larger than the number of valid candidates.
        got = b.lookup(q, k=64, probes=1)
        selected = (F.normalize(q) @ b.centers.float().T).argmax(1)
        for vec, page, read in zip(q[:3], selected[:3], got[:3]):
            start = b.starts[page].item()
            idx = slice(start, start + b.lengths[page].item())
            weights = ((b.keys[idx].float() @ F.normalize(vec, dim=0)) / 0.07).softmax(0)
            torch.testing.assert_close(read, weights @ b.values[idx].float() - b.value_mean)
        self.assertFalse(got.requires_grad)
        self.assertFalse(torch.equal(got, b.lookup(q, k=64, probes=1, mode="shuffled")))
        self.assertEqual(b.lookup(q[:0]).shape, (0, 21))
        self.assertTrue((b.lookup(q, mode="off") == 0).all())
        for mode in ("next", "off", "shuffled", "key"):
            self.assertTrue((b.lookup(q, mode=mode)[-1] == 0).all())

    def test_row_limit_and_repeated_keys(self):
        # Even with identical addresses no input row is overwritten or lost.
        q = self.x[:1].repeat(173, 1)
        q[3].zero_()
        self.y[7].zero_()
        b = SentenceBank.build([(q, self.y)], slots=128, device="cpu", page_size=31)
        self.assertEqual(len(b), 128)
        self.assertEqual(b.stats()["pages"], 5)
        self.assertTrue((b.lengths <= 31).all())
        valid = [i for i in range(130) if i not in (3, 7)]
        torch.testing.assert_close(b.value_mean, F.normalize(self.y[valid]).half().float().mean(0))
        single = SentenceBank.build([(self.x[:1], self.y[:1])], slots=2, device="cpu")
        self.assertTrue(single.lookup(self.x[:1]).eq(0).all())

    def test_fallback_after_kernel_failure(self):
        expected = self.bank.lookup(self.x[:10])
        self.bank._fused = True
        with (
            patch.object(module, "triton", None),
            self.assertWarnsRegex(UserWarning, "using PyTorch"),
        ):
            actual = self.bank.lookup(self.x[:10])
        self.assertFalse(self.bank._fused)
        torch.testing.assert_close(actual, expected)

    def test_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory" / "example.pt"
            self.bank.save(path)
            b = SentenceBank.load(path).to("cpu")
        self.assertEqual(b.stats(), self.bank.stats())
        for mode in ("next", "shuffled", "key", "off"):
            torch.testing.assert_close(
                self.bank.lookup(self.x[:9], mode=mode), b.lookup(self.x[:9], mode=mode)
            )

    def test_errors(self):
        for batches in (
            [],
            [(self.x, self.y[:-1])],
            [(self.x, self.y * 0)],
            [(self.x, self.y * float("inf"))],
        ):
            with self.assertRaises(ValueError):
                SentenceBank.build(batches, slots=32, device="cpu")
        for kwargs in ({"mode": "bad"}, {"k": 0}, {"probes": 0}, {"temperature": -1}):
            with self.assertRaises(ValueError):
                self.bank.lookup(self.x, **kwargs)

    @unittest.skipUnless(
        module.triton is not None
        and (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"),
        "Triton with a GPU or TRITON_INTERPRET=1 needed",
    )
    def test_fused_kernel(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for d in (7, 256):
            q = torch.randn(3, d, device=device).half()
            key = torch.randn(110, d, device=device).half()
            starts = torch.tensor([[0, 15, 54], [15, 54, 0], [54, 15, 0]], device=device)
            lengths = torch.tensor([[15, 20, 19], [20, 19, 15], [19, 20, 15]], device=device)
            scores = torch.empty(3, 60, device=device)
            module._score_pages[(3 * 3 * 2,)](
                q, key, starts, lengths, scores, d, 20, 3, module.triton.next_power_of_2(d), 16
            )
            expected = module._torch_scores(q.float(), key, starts, lengths, 20)
            torch.testing.assert_close(scores, expected, atol=1e-4, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
