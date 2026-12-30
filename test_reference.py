"""Small local integration tests for the aggregated training reference."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.numpy import save_file

from bank import SentenceBank
from train import load_reference, make_memory, parse


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "source.safetensors"
        self.summary = {
            "pairs": 1_000_000_000,
            "slots": 7,
            "dim": 256,
            "occupied": 3,
            "samples": True,
            "fingerprint": "cf" * 32,
        }
        self.tensors = {
            name: np.zeros((7, 256), np.float16)
            for name in ("keys", "values", "sample_keys", "sample_values")
        }
        for i, j in enumerate((0, 3, 5)):
            self.tensors["keys"][j, i] = 0.25
            self.tensors["values"][j, 3 + i] = 0.5
            self.tensors["sample_keys"][j, 6 + i] = 1
            self.tensors["sample_values"][j, 9 + i] = 1
        self.tensors["counts"] = np.array([100, 0, 0, 500, 0, 999_999_400, 0], np.int32)
        self.write()

    def write(self):
        save_file(
            self.tensors,
            self.file,
            metadata={
                "format": "sentence-means-v1",
                "fingerprint": self.summary["fingerprint"],
            },
        )

    def test_strategies(self):
        for strategy in ("mean", "sampled"):
            bank = load_reference(self.file, self.summary, 7, strategy, "cpu")
            self.assertEqual(len(bank), 3)
            stats = bank.stats()
            self.assertEqual(stats["transitions"], 1_000_000_000)
            self.assertEqual(stats["strategy"], strategy)
            self.assertEqual(stats["fingerprint"], self.summary["fingerprint"])
            shift = 0 if strategy == "mean" else 6
            idx = bank.keys.argmax(1) - shift
            torch.testing.assert_close(idx.sort().values, torch.arange(3))
            torch.testing.assert_close(bank.values.argmax(1), idx + 3 + shift)
            expected_count = torch.tensor([100, 500, 999_999_400], dtype=torch.int32)
            torch.testing.assert_close(bank.counts, expected_count[idx])
            self.assertTrue(
                bank.values.sum(1).eq(0.5 if strategy == "mean" else 1).all()
            )

    def test_fetch_and_save(self):
        self.summary["sha256"] = hashlib.sha256(self.file.read_bytes()).hexdigest()
        args = parse(
            [
                "--arm",
                "both",
                "--out",
                str(self.root),
                "--slots",
                "7",
                "--reference-bucket",
                "owner/reference",
            ]
        )
        self.assertEqual(args.strategy, "mean")

        def fake(bucket, files, raise_on_missing_files):
            self.assertEqual(bucket, "owner/reference")
            self.assertTrue(raise_on_missing_files)
            data = dict(files)
            self.assertEqual(set(data), {"merged.safetensors", "summary.json"})
            data["merged.safetensors"].write_bytes(self.file.read_bytes())
            data["summary.json"].write_text(json.dumps(self.summary))

        with patch("huggingface_hub.HfApi.download_bucket_files", side_effect=fake):
            bank, saved = make_memory(
                args, lambda _: self.fail("unexpected raw fetch"), "cpu"
            )
        self.assertEqual(saved, self.root / "bank.pt")
        reloaded = SentenceBank.load(saved)
        torch.testing.assert_close(bank.counts, reloaded.counts)
        torch.testing.assert_close(bank.values, reloaded.values)

    def test_matched_banks(self):
        from publish import _metrics

        for strategy in ("mean", "sampled"):
            bank = load_reference(self.file, self.summary, 7, strategy, "cpu")
            bank.save(self.root / "bank.pt")
            metrics = _metrics(dict(stats={"bank": bank.stats()}), "sentence")
            (self.root / "metrics.json").write_text(json.dumps(metrics))
            commit = "b" * 40
            args = parse(
                [
                    "--arm",
                    "both",
                    "--out",
                    str(self.root),
                    "--slots",
                    "7",
                    "--bank-repo",
                    "owner/sentence",
                    "--bank-revision",
                    commit,
                    "--strategy",
                    strategy,
                ]
            )

            def fake(repo, name, revision):
                self.assertEqual(repo, "owner/sentence")
                self.assertEqual(revision, commit)
                return str(self.root / name)

            with patch("huggingface_hub.hf_hub_download", side_effect=fake):
                matched, _ = make_memory(args, None, "cpu")
                self.assertEqual(matched.stats(), bank.stats())
                for key in bank._fields:
                    torch.testing.assert_close(
                        getattr(matched, key), getattr(bank, key)
                    )
                args.strategy = "mean" if strategy == "sampled" else "sampled"
                with self.assertRaises(ValueError):
                    make_memory(args, None, "cpu")

    def test_inconsistent_summary(self):
        for key, bad in [
            ("pairs", 42),
            ("slots", 6),
            ("occupied", 4),
            ("fingerprint", "abc"),
            ("samples", False),
            ("samples", 1),
            ("dim", 2),
            ("sha256", "0" * 64),
            ("split_seed", 11),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_reference(self.file, {**self.summary, key: bad}, 7, "mean", "cpu")
        self.tensors["counts"][0] += 1
        self.write()
        with self.assertRaises(ValueError):
            load_reference(self.file, self.summary, 7, "mean", "cpu")
        del self.tensors["sample_keys"]
        self.write()
        with self.assertRaises(ValueError):
            load_reference(self.file, self.summary, 7, "mean", "cpu")

    def test_raw_and_smoke(self):
        args = parse(["--arm", "sentence", "--out", str(self.root), "--slots", "2"])

        class Part:
            def pairs(self):
                return np.eye(2), np.eye(2)

        with patch(
            "huggingface_hub.HfApi.download_bucket_files", side_effect=AssertionError
        ):
            bank, _ = make_memory(args, lambda _: [Part()], "cpu")
        self.assertEqual(bank.stats()["transitions"], 2)
        smoke = parse(["--arm", "both", "--smoke", "--fixture"])
        self.assertIsNone(smoke.reference_bucket)
        for flag in ("--smoke", "--bank-repo"):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                extra = [flag] if flag == "--smoke" else [flag, "test/existing"]
                parse(
                    ["--arm", "sentence", "--reference-bucket", "test/frozen", *extra]
                )


if __name__ == "__main__":
    unittest.main()
