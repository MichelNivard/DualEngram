"""Offline publication tests. All remote Hub methods are intercepted by fakes."""

import json
import tempfile
import threading
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from bank import SentenceBank
from network import Config, Model
from publish import Publisher
from safetensors.torch import load_file


class PublisherTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9351)
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "source" / "bank.pt"
        self.out = self.root / "published"
        x, y = torch.randn(2, 64, 16)
        self.bank = SentenceBank.build([(x, y)], slots=64, device="cpu")
        self.bank.save(self.path)
        self.cfg = Config(
            width=32,
            heads=4,
            depth=2,
            vocab=64,
            bos=63,
            context=16,
            buckets=71,
            token_dim=8,
            sentence_dim=16,
        )
        self.model = Model(self.cfg)
        self.metrics = {
            "arm": "both",
            "step": 2,
            "tokens": 256,
            "elapsed_s": 1.13,
            "train_nll": 4.12,
            "stats": {
                "bank": self.bank.stats(),
                "seed": 17,
                "accumulation": 2,
                "torch": "2.7.0+cu128",
                "data_revision": "a" * 40,
                "encoder_revision": "b" * 40,
            },
            "evaluations": [{"n": 32, "mode": "next", "accuracy": 0.1, "first_nll": None}],
            "history": [{"step": 1, "tokens": 128, "train_nll": 4.35}],
        }
        self.repo = "TestOwner/Model"
        self.commits = []
        mock_api = patch("huggingface_hub.HfApi")
        self.api_cls = mock_api.start()
        self.addCleanup(mock_api.stop)
        self.api = self.api_cls.return_value
        self.api.model_info.return_value = SimpleNamespace(private=False, id=self.repo)
        self.api.create_commit.side_effect = self.commit

    def commit(self, repo_id, repo_type, operations, revision, commit_message):
        self.assertEqual((repo_id, repo_type, revision), (self.repo, "model", "main"))
        self.commits.append(
            {op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in operations}
        )

    def publisher(self, repo):
        return Publisher(repo, self.out, "both", self.cfg, self.path, "abc1234")

    def test_local_reload(self):
        p = self.publisher(None)
        p.checkpoint(self.model, self.metrics, final=True)
        self.api_cls.assert_not_called()
        self.assertEqual(self.path.read_bytes(), (self.out / "bank.pt").read_bytes())
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertEqual(cfg, asdict(self.cfg))
        restored = Model(Config(**cfg))
        restored.load_state_dict(load_file(self.out / "model.safetensors"), strict=True)
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[k], v)
        self.assertEqual(json.loads((self.out / "metrics.json").read_text()), self.metrics)
        card = (self.out / "README.md").read_text()
        self.assertIn("DualEngram/tree/abc1234", card)
        self.assertIn("generate.py", card)
        self.assertIn("Final", card)

    def test_plain_no_memory_or_upload(self):
        cfg = replace(self.cfg, token=False, sentence=False)
        net = Model(cfg)
        self.metrics["arm"] = "plain"
        del self.metrics["stats"]["bank"]
        self.metrics["stats"]["token_table"] = 0
        self.metrics["evaluations"][0]["mode"] = "plain"
        with patch("publish._validate_bank", side_effect=AssertionError):
            p = Publisher(self.repo, self.out, "plain", cfg, None, "abc1234")
            self.assertIsNone(p._pending)
            self.assertTrue(p.progress(self.metrics))
            self.assertTrue(p.checkpoint(net, self.metrics, final=True))
        files = {"model.safetensors", "config.json", "metrics.json", "README.md"}
        self.assertEqual([set(c) for c in self.commits], [{"metrics.json"}, files])
        self.assertEqual({f.name for f in self.out.iterdir()}, files)
        self.assertEqual(json.loads(self.commits[-1]["config.json"]), asdict(cfg))
        self.assertEqual(json.loads(self.commits[-1]["metrics.json"]), self.metrics)
        card = self.commits[-1]["README.md"].decode()
        self.assertIn("Plain Transformer baseline", card)
        self.assertIn("generate.py", card)
        self.assertNotIn("bank.pt", card)
        self.assertNotIn("retrieval", card)
        restored = Model(cfg)
        restored.load_state_dict(load_file(self.out / "model.safetensors"), strict=True)
        for key, tensor in net.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], tensor)

    def test_token_memory_only(self):
        cfg = replace(self.cfg, token=True, sentence=False)
        net = Model(cfg)
        self.metrics["arm"] = "token"
        del self.metrics["stats"]["bank"]
        self.metrics["stats"]["token_table"] = net.slots.weight.numel()
        self.metrics["evaluations"][0]["mode"] = "off"
        with patch("publish._validate_bank", side_effect=AssertionError):
            p = Publisher(self.repo, self.out, "token", cfg, None, "abc1234")
            self.assertIsNone(p._pending)
            self.assertTrue(p.checkpoint(net, self.metrics, final=True))
        files = {"model.safetensors", "config.json", "metrics.json", "README.md"}
        self.assertEqual([set(c) for c in self.commits], [files])
        self.assertEqual({f.name for f in self.out.iterdir()}, files)
        self.assertEqual(json.loads(self.commits[0]["config.json"]), asdict(cfg))
        self.assertEqual(json.loads(self.commits[0]["metrics.json"]), self.metrics)
        card = self.commits[0]["README.md"].decode()
        self.assertIn("Token memory only", card)
        self.assertIn(f"{net.slots.weight.numel():,} BF16 values", card)
        self.assertIn(f"{net.slots.weight.nbytes:,} bytes", card)
        self.assertIn("--mode off", card)
        self.assertNotIn("bank.pt", card)
        restored = Model(cfg)
        restored.load_state_dict(load_file(self.out / "model.safetensors"), strict=True)
        torch.testing.assert_close(restored.slots.weight, net.slots.weight)

    def test_mismatched_plain_config(self):
        cfg = replace(self.cfg, token=False, sentence=False)
        for arm, config, path in (
            ("plain", self.cfg, None),
            ("plain", cfg, self.path),
            ("both", self.cfg, None),
            ("sentence", cfg, self.path),
            ("token", cfg, None),
            ("token", replace(cfg, token=True), self.path),
            ("token", self.cfg, None),
        ):
            with self.assertRaises(ValueError):
                Publisher(self.repo, self.out, arm, config, path, "abc1234")
        self.api_cls.assert_not_called()

    def test_nonblocking_freeze_and_allowlist(self):
        self.out.mkdir()
        (self.out / "unrelated.txt").write_text("never upload this")
        secret = "unpublished-test-marker"
        self.metrics["private"] = secret
        self.metrics["stats"]["api_key"] = secret
        self.metrics["history"][0]["debug"] = secret
        p = self.publisher(self.repo)
        p._pending.result(timeout=10)
        before = self.model.word.weight.detach().clone()
        release, started = threading.Event(), threading.Event()

        def wait_then_save(*args, **kwargs):
            from safetensors.torch import save_file

            started.set()
            self.assertTrue(release.wait(10))
            save_file(*args, **kwargs)

        with patch("publish.save_file", side_effect=wait_then_save):
            self.assertTrue(p.checkpoint(self.model, self.metrics))
            self.assertTrue(started.wait(10))
            try:
                self.assertFalse(p.progress(self.metrics))
                self.assertFalse(p.checkpoint(self.model, self.metrics))
                self.model.word.weight.detach().add_(10)
                self.metrics["history"][0]["step"] = 5
            finally:
                release.set()
            p._pending.result(timeout=10)
        torch.testing.assert_close(load_file(self.out / "model.safetensors")["word.weight"], before)
        frozen = json.loads(self.commits[1]["metrics.json"])
        self.assertEqual(frozen["history"][0]["step"], 1)
        self.assertTrue(p.progress(self.metrics))
        self.assertTrue(p.checkpoint(self.model, self.metrics, final=True))
        self.assertEqual(len(self.commits), 4)
        allowed = {"model.safetensors", "config.json", "metrics.json", "README.md"}
        self.assertEqual(
            [set(commit) for commit in self.commits],
            [{"bank.pt"}, allowed, {"metrics.json"}, allowed],
        )
        for commit in self.commits:
            for data in commit.values():
                self.assertNotIn(secret.encode(), data)
        self.assertIn(b"Final", self.commits[-1]["README.md"])
        torch.testing.assert_close(
            load_file(self.out / "model.safetensors")["word.weight"],
            self.model.word.weight.detach(),
        )

    @patch("publish.time.sleep")
    def test_final_retries_and_redaction(self, slept):
        p = self.publisher(self.repo)
        p._pending.result(timeout=10)
        self.api.create_commit.side_effect = [OSError("sensitive"), TimeoutError("sensitive"), None]
        self.assertTrue(p.checkpoint(self.model, self.metrics, final=True))
        self.assertEqual(self.api.create_commit.call_count, 4)
        self.assertEqual(slept.call_count, 2)
        self.api.create_commit.side_effect = OSError("sensitive")
        p = self.publisher(self.repo)
        with self.assertWarns(UserWarning) as notice, self.assertRaises(RuntimeError) as failure:
            p.checkpoint(self.model, self.metrics, final=True)
        self.assertNotIn("sensitive", str(failure.exception))
        self.assertNotIn("sensitive", str(notice.warning))
        self.assertTrue((self.out / "model.safetensors").exists())

    @patch("publish.time.sleep")
    def test_private_repo_rejected(self, slept):
        self.api.model_info.return_value.private = True
        p = self.publisher(self.repo)
        with self.assertWarns(UserWarning), self.assertRaises(RuntimeError):
            p.checkpoint(self.model, self.metrics, final=True)
        self.api.create_commit.assert_not_called()

    def test_reject_unexpected_bank(self):
        torch.save({"credentials": "other-data"}, self.path)
        with self.assertRaises(ValueError):
            self.publisher(self.repo)
        self.api.create_commit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
