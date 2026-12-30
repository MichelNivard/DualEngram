"""Run python test_bank.py, optionally with TRITON_INTERPRET=1 on CPU."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import bank as module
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
        self.assertEqual(b.counts.dtype, torch.int32)
        self.assertTrue(b.counts.eq(1).all())
        self.assertEqual(b.stats()["transitions"], len(b))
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

    def test_precomputed_mean(self):
        b = self.bank
        means = torch.stack(
            [b.values[s : s + n].float().mean(0) for s, n in zip(b.starts, b.lengths)]
        )
        torch.testing.assert_close(b.page_values, means.half(), atol=2e-4, rtol=1e-3)
        vec = self.x[:12]
        page = (F.normalize(vec) @ b.centers.float().T).argmax(1)
        with patch.object(b, "_scores", side_effect=AssertionError("fine scan")):
            out = b.lookup(vec, mode="mean", probes=1)
        torch.testing.assert_close(out, b.page_values[page].float() - b.value_mean)

    def test_route_reconstructs_lookup(self):
        queries = torch.cat([self.x[:9], self.x[:1] * 0]).requires_grad_()
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            b = self.bank.to(device)
            table = F.pad(b.values.float(), (0, 0, 1, 0))
            for mode in ("next", "shuffled", "off"):
                for k, probes in ((1, 1), (8, 8), (64, 1), (500, 500)):
                    opts = {"k": k, "probes": probes, "temperature": 0.13, "mode": mode}
                    expected = b.lookup(queries, **opts)
                    with (
                        patch.object(b, "values", None),
                        patch.object(b, "value_mean", None),
                        patch.object(b, "page_values", None),
                        torch.autocast(device, dtype=torch.bfloat16),
                    ):
                        rows, weights = b.route(queries, **opts)
                    width = min(k, min(probes, len(b.starts)) * b.page_size)
                    self.assertEqual(rows.shape, (len(queries), width))
                    self.assertEqual(rows.shape, weights.shape)
                    self.assertEqual(rows.dtype, torch.long)
                    self.assertEqual(weights.dtype, torch.float32)
                    self.assertEqual(rows.device, b.device)
                    self.assertEqual(weights.device, b.device)
                    self.assertFalse(weights.requires_grad)
                    self.assertTrue(((rows >= 0) & (rows <= len(b))).all())
                    self.assertTrue(weights[rows == 0].eq(0).all())
                    self.assertTrue(rows[-1].eq(0).all())
                    if mode == "off":
                        self.assertTrue(rows.eq(0).all())
                    else:
                        torch.testing.assert_close(weights[:-1].sum(1), weights.new_ones(9))
                        if probes == 500:
                            self.assertTrue((rows[:-1] > 0).sum(1).eq(len(b)).all())
                    mixed = (table[rows] * weights.unsqueeze(-1)).sum(1)
                    active = (rows > 0).any(1, keepdim=True)
                    got = torch.where(active, mixed - b.value_mean, 0.0)
                    torch.testing.assert_close(got, expected)

    def test_route_controls_and_padding(self):
        b = self.bank
        q = self.x[:5].numpy()
        rows, weights = b.route(q, k=64, probes=1)
        shuffled, shuffled_w = b.route(q, k=64, mode="shuffled", probes=1)
        torch.testing.assert_close(weights, shuffled_w)
        permutation = torch.randperm(len(b), generator=torch.Generator().manual_seed(1349 + b.seed))
        expected = torch.where(rows > 0, permutation[rows - 1] + 1, 0)
        torch.testing.assert_close(shuffled, expected)
        embedding = torch.nn.Embedding(len(b) + 1, 4, padding_idx=0, sparse=True)
        (embedding(rows) * weights[..., None]).sum().backward()
        grad_rows = embedding.weight.grad.coalesce().indices()[0]
        torch.testing.assert_close(grad_rows, rows[rows > 0].unique())
        with patch.object(b, "_scores", side_effect=AssertionError("unexpected scan")):
            for mode in ("next", "off", "shuffled"):
                ids, w = b.route(q[:0], mode=mode)
                self.assertEqual(ids.shape, (0, 8))
                self.assertEqual(w.shape, ids.shape)
            off, off_w = b.route(q, mode="off")
            self.assertTrue(off.eq(0).all() and off_w.eq(0).all())
        for kwargs in (
            {"mode": "mean"},
            {"mode": "key"},
            {"mode": "bad"},
            {"temperature": 0},
            {"probes": 0},
            {"k": -1},
        ):
            with self.assertRaises(ValueError):
                b.route(q, **kwargs)
        with self.assertRaises(ValueError):
            b.route(q[:, :-1])

    def test_paired_means(self):
        x = self.x[:7].clone()
        y = F.normalize(self.y[:7]) * torch.arange(7)[:, None] / 8
        x[3].zero_()  # empty input slot
        support = torch.tensor([1, 200, 8, 0, 3, 10, 999_999_778], dtype=torch.int32)
        batches = [
            (k.numpy(), v.numpy(), c.numpy())
            for k, v, c in zip(x.split(4), y.split(4), support.split(4))
        ]
        b = SentenceBank.from_means(batches, slots=7, device="cpu", page_size=3)
        stats = b.stats()
        self.assertEqual(stats["transitions"], 1_000_000_000)
        self.assertEqual(stats["nonempty"], 6)
        self.assertEqual(stats["support_min"], 1)
        self.assertEqual(stats["support_median"], 9)
        self.assertEqual(stats["support_max"], 999_999_778)
        order = (b.keys.float() @ F.normalize(x).T).argmax(1)
        self.assertEqual(set(order.tolist()), {0, 1, 2, 4, 5, 6})
        torch.testing.assert_close(b.keys, F.normalize(x).half()[order])
        torch.testing.assert_close(b.counts, support[order])
        # A zero successor mean is legitimate. Nonzero means keep their norm.
        torch.testing.assert_close(b.values, y.half()[order])
        expected = (y.half().double() * support[:, None]).sum(0) / support.sum()
        torch.testing.assert_close(b.value_mean, expected.float())
        for start, n, page in zip(b.starts, b.lengths, b.page_values):
            ids = order[start : start + n]
            expected = (y.half().double()[ids] * support[ids, None]).sum(0) / support[ids].sum()
            torch.testing.assert_close(page, expected.half(), atol=2e-4, rtol=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "means.pt"
            b.save(path)
            saved = SentenceBank.load(path).to("cpu")
        for name in b._fields:
            torch.testing.assert_close(getattr(b, name), getattr(saved, name))
        self.assertEqual(b.stats(), saved.stats())

    def test_legacy_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            self.bank.save(path)
            old = torch.load(path, weights_only=True)
            del old["tensors"]["counts"]
            for field in ("counts", "page_values"):
                old["tensors"].pop(field, None)
                torch.save(old, path)
                loaded = SentenceBank.load(path)
                self.assertEqual(loaded.stats(), self.bank.stats())
                torch.testing.assert_close(loaded.page_values, self.bank.page_values)

    def test_invalid_support(self):
        for count in (
            torch.tensor([0]),
            torch.tensor([-1]),
            torch.tensor([1.5]),
            torch.tensor([2**31]),
            torch.tensor([[2]]),
        ):
            with self.assertRaises(ValueError):
                SentenceBank.from_means([(self.x[:1], self.y[:1], count)], slots=1, device="cpu")
        with self.assertRaises(ValueError):
            SentenceBank.from_means([(self.x[:1] * 0, self.y[:1], [1])], slots=1, device="cpu")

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
