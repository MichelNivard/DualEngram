"""Integration checks for fixed routes and live values."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from bank import SentenceBank
from corpus import BOS, CorpusBatch, CorpusEncoder
from generate import History, generate, load_model
from network import Config, Model, build_optimizers
from publish import Publisher
from train import Packed


class LearnedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.bank = SentenceBank.build(
            [(torch.randn(32, 256), torch.randn(32, 256))],
            slots=32,
            page_size=8,
            device="cpu",
        )
        self.cfg = Config(
            width=16,
            heads=2,
            depth=2,
            context=8,
            token_dim=4,
            buckets=11,
            learned_rows=len(self.bank),
        )
        self.model = Model(self.cfg)

    def test_microbatch_reset_and_gradient(self):
        # The second window begins partway through a sentence, then sees a
        # document reset. The last window sees no event in its document.
        ids = np.array(
            [-1, 0, 0, 1, 1, -1, 2, 2, 2, -1, -1, 3, -1, -1, -1, -1, -1], dtype=np.int32
        )
        tokens = np.arange(len(ids), dtype=np.uint16)
        tokens[[0, 5, 9, 12]] = BOS
        ends = np.isin(np.arange(len(ids)), [1, 3, 6, 11])
        queries = torch.randn(4, 256).numpy()
        part = CorpusBatch(
            tokens,
            ids,
            queries,
            ends,
            tokens == BOS,
            np.array([True, False, True, True]),
        )
        packed = Packed(part, self.bank, "next", learned=True)
        chunks = list(packed.chunks(1, 4))
        self.assertEqual(len(chunks), 4)
        self.assertIsNone(chunks[-1][2])
        rows, w = self.bank.route(queries)
        for i, (x, y, plan, loc, first) in enumerate(chunks[:3]):
            actual = torch.as_tensor(ids[4 * i : 4 * i + 4]).view(1, 4)
            self.assertTrue(torch.equal(actual < 0, loc < 0))
            use = actual >= 0
            torch.testing.assert_close(
                plan[0][loc[use].long()], rows[actual[use].long()]
            )
            torch.testing.assert_close(plan[1][loc[use].long()], w[actual[use].long()])
            self.model(x, plan, loc, targets=y).backward()
        table = self.model.sentence_slots.weight
        self.assertTrue(table.grad.is_sparse)
        opts = build_optimizers(self.model)
        for opt in opts:
            opt.step()
        self.assertTrue(table[rows.long()].any())
        self.assertFalse(table[0].any())
        # A cached plan must see current values on each call.
        for i, (x, _, plan, loc, _) in enumerate(chunks):
            check = self.model(
                x, (rows, w), torch.as_tensor(ids[4 * i : 4 * i + 4]).view(1, 4)
            )
            torch.testing.assert_close(self.model(x, plan, loc), check)
        self.assertIsNone(
            next(Packed(part, self.bank, "off", learned=True).chunks(1, 4))[2]
        )

    def test_roundtrip(self):
        class Stub:
            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 256), dtype=np.float32) / 16

        enc = CorpusEncoder(model=Stub())
        with TemporaryDirectory() as temp:
            path = Path(temp)
            self.bank.save(path / "bank.pt")
            with torch.no_grad():
                self.model.sentence_slots.weight[1:].normal_()
            p = Publisher(None, path, "both", self.cfg, path / "bank.pt", "abc1234")
            p.checkpoint(
                self.model,
                dict(stats=dict(learned_rows=32, sentence_table=8448)),
                final=True,
            )
            self.assertIn("Learned values", (path / "README.md").read_text())
            model, bank = load_model(path)
            h = History(enc, bank, "An example", learned=True)
            for tok in enc.codec.encode_ordinary(". More!"):
                h.append(tok)
                batch = enc.encode_tokens(h.ids)
                self.assertEqual(h.index, batch.sentence_ids.tolist())
                torch.testing.assert_close(h.values, bank.route(batch.embeddings))
            for mode in ("next", "shuffled", "off"):
                for prompt in ("Plain", "Two. Sentences!"):
                    result = generate(
                        model, bank, prompt, encoder=enc, max_new_tokens=2, mode=mode
                    )
                    self.assertTrue(result.startswith(prompt))
            torch.testing.assert_close(
                model.sentence_slots.weight, self.model.sentence_slots.weight
            )
            with self.assertRaises(ValueError):
                generate(model, bank, "Hello", encoder=enc, mode="key")


if __name__ == "__main__":
    unittest.main()
