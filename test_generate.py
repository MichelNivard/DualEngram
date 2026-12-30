"""Small CPU generation checks. GPT-2 BPE files are cached by tiktoken."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from bank import SentenceBank
from corpus import BOS, CorpusEncoder
from generate import History, generate, load_model, sample
from network import Config, Model


class EncoderStub:
    def encode(self, texts, **kwargs):
        return np.array(
            [list(hashlib.sha256(t.encode()).digest()) * 8 for t in texts], dtype=np.float32
        )


class GenerateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.encoder = CorpusEncoder(model=EncoderStub())
        cls.bank = SentenceBank.build(
            [(torch.randn(50, 256), torch.randn(50, 256))], slots=50, device="cpu", page_size=8
        )
        cls.net = Model(Config(width=16, heads=2, depth=2, context=10, token_dim=4, buckets=13))
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name)
        cls.path = path
        (path / "config.json").write_text(json.dumps(asdict(cls.net.cfg)))
        save_file(cls.net.state_dict(), path / "model.safetensors")
        cls.bank.save(path / "bank.pt")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_incremental_history(self):
        for prompt in ("", "Hello! Quite", "Hello!"):
            history = History(self.encoder, self.bank, prompt)
            for s in (" the", " test", "!", " Another", " one.", " More?", " wait"):
                for token in self.encoder.codec.encode_ordinary(s):
                    history.append(token)
                    full = self.encoder.encode_tokens(history.ids)
                    expected = self.bank.lookup(full.embeddings)
                    self.assertEqual(full.sentence_ids.tolist(), history.index)
                    torch.testing.assert_close(history.values, expected)

    def test_checkpoint_output(self):
        net, bank = load_model(self.path)
        x = torch.tensor([[BOS, 12, 21, 17]])
        torch.testing.assert_close(net(x, last_only=True), self.net(x)[:, -1:])
        for mode in ("next", "off", "shuffled", "key"):
            prompt = "It was raining. She put on her coat."
            out = generate(net, bank, prompt, encoder=self.encoder, max_new_tokens=3, mode=mode)
            self.assertTrue(out.startswith(prompt))
        self.assertIsNone(load_model(self.path, mode="off")[1])

    def test_hub_pin(self):
        with patch(
            "huggingface_hub.hf_hub_download",
            side_effect=lambda repo, path, revision: str(self.path / path),
        ) as fetch:
            net, bank = load_model("example/nonexistent", revision="main")
        self.assertEqual(
            [call.args[1] for call in fetch.call_args_list],
            ["config.json", "model.safetensors", "bank.pt"],
        )
        self.assertTrue(
            all(call.kwargs["revision"] == self.path.name for call in fetch.call_args_list[1:])
        )
        self.assertEqual(net.cfg, self.net.cfg)
        self.assertEqual(bank.stats(), self.bank.stats())

    def test_sample_and_stop(self):
        logits = torch.zeros(50304)
        logits[BOS] = 100
        logits[BOS + 1] = 1000
        self.assertEqual(sample(logits, 0, 0, None), BOS)
        with patch("generate.sample", return_value=BOS):
            self.assertEqual(generate(self.net, None, "Stop.", mode="off"), "Stop.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
