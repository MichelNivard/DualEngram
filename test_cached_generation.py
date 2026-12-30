"""CPU checks against full-context replay, using only the local GPT-2 BPE cache."""

import json
import math
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

import generate
from bank import SentenceBank
from cached_generation import CachedDecoder, _sample, generate_batch
from corpus import BOS, CorpusEncoder
from network import Config, Model
from test_generate import EncoderStub


def tiny(token=False, sentence=False, learned=False):
    model = Model(
        Config(
            token=token,
            sentence=sentence,
            learned_rows=32 if learned else 0,
            width=16,
            heads=2,
            depth=2,
            context=16,
            token_dim=4,
            buckets=13,
        )
    )
    with torch.no_grad():
        if token:
            model.slots.weight[1:].normal_()
        if learned:
            model.sentence_slots.weight[1:].normal_()
    return model.eval()


class CachedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(37)
        torch.set_num_threads(1)
        cls.encoder = CorpusEncoder(model=EncoderStub())
        cls.banks = {}
        for variant in ("sampled", "mean"):
            k, v = torch.randn(32, 256), torch.randn(32, 256)
            opts = {"slots": 32, "device": "cpu", "page_size": 8}
            if variant == "sampled":
                bank = SentenceBank.build([(k, v)], **opts)
            else:
                bank = SentenceBank.from_means([(k, v, torch.arange(1, 33))], **opts)
            cls.banks[variant] = bank

    def arms(self):
        for token in (False, True):
            yield tiny(token), None, "next"
            for name in ("sampled", "mean", "learned"):
                learned = name == "learned"
                model = tiny(token, True, learned)
                yield model, self.banks["mean" if learned else name], "next"
                yield model, None, "off"

    @torch.inference_mode()
    def replay(self, model, bank, ids):
        values, indices = None, None
        if bank is not None:
            batch = self.encoder.encode_tokens(ids.flatten().numpy())
            indices = torch.from_numpy(batch.sentence_ids).view_as(ids)
            if len(batch.embeddings):
                read = bank.route if model.cfg.learned_rows else bank.lookup
                values = read(batch.embeddings)
        return model(ids, values, indices, last_only=True)[:, -1]

    def test_prefill_and_each_cached_logit_match_replay(self):
        piece = self.encoder.codec.encode_single_token
        a, b, dot, bang, end = map(piece, ("A", "B", ".", "!", "?!"))
        prompts = torch.tensor([[BOS, a, dot, b], [BOS, b, a, a], [BOS, dot, bang, end]])
        extra = [[a, b, dot], [dot, end, a], [dot, bang, b], [b, a, bang]]
        for model, bank, mode in self.arms():
            with self.subTest(token=model.cfg.token, learned=model.cfg.learned_rows, mode=mode):
                decoder = CachedDecoder(model, bank, mode=mode, encoder=self.encoder)
                ids = prompts
                logits = decoder.prefill(ids)
                torch.testing.assert_close(logits, self.replay(model, bank, ids))
                for token in extra:
                    ids = torch.cat((ids, torch.tensor(token)[:, None]), dim=1)
                    logits = decoder.step(token)
                    torch.testing.assert_close(logits, self.replay(model, bank, ids))

    def test_incremental_retrieval_only_for_new_spans(self):
        model = tiny(True, True, True)
        bank = self.banks["mean"]
        piece = self.encoder.codec.encode_single_token
        h, i, dot, bang = map(piece, ("H", "i", ".", "!"))
        dec = CachedDecoder(model, bank, encoder=self.encoder)
        with patch.object(self.encoder.model, "encode", wraps=self.encoder.model.encode) as encode:
            dec.prefill([[BOS], [BOS]])
            dec.step([h, h])
            dec.step([i, i])
            encode.assert_not_called()
            dec.step([dot, i])
            self.assertEqual(encode.call_args.args[0], ["Hi."])
            dec.step([h, h])
            self.assertEqual(encode.call_count, 1)
            dec.step([bang, dot])
            self.assertEqual(encode.call_args.args[0], ["H!", "HiiH."])
            self.assertEqual(encode.call_count, 2)
            self.assertEqual(dec.starts.tolist(), [6, 6])

    def test_greedy_equals_reference_generate(self):
        prompts = ["A. B", "The cat."]
        batch = np.array(
            [[BOS, *self.encoder.codec.encode_ordinary(s)] for s in prompts], dtype=np.uint16
        )
        sample = generate.sample
        for model, bank, mode in self.arms():
            opts = {"mode": mode, "encoder": self.encoder, "temperature": 0, "max_new_tokens": 4}
            generated = generate_batch(model, bank, batch, **opts)
            for i, prompt in enumerate(prompts):
                observed = []

                def record(*args, observed=observed):
                    token = sample(*args)
                    observed.append(token)
                    return token

                with patch("generate.sample", side_effect=record):
                    text = generate.generate(model, bank, prompt, **opts)
                expected = observed + [BOS] * (4 - len(observed))
                self.assertEqual(generated[i].tolist(), expected)
                self.assertEqual(text, self.encoder.decode([*batch[i], *expected]))

    def test_fixed_uniforms_and_padding_after_eot(self):
        model = tiny()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.word.weight[BOS].fill_(0.1)
            model.word.weight[1].fill_(0.09)
            model.word.weight[BOS + 1 :].fill_(10)
        u = np.array([[0.01, 0.99, 0.99], [0.99, 0.99, 0.01], [0.99, 0.99, 0.99]])
        args = {"max_new_tokens": 3, "temperature": 0.8, "top_k": 2}
        out = generate_batch(model, None, [[BOS]] * 3, uniforms=u, **args)
        self.assertEqual(out.tolist(), [[BOS] * 3, [1, 1, BOS], [1, 1, 1]])
        for i in range(len(u)):
            solo = generate_batch(model, None, [[BOS]], uniforms=u[i : i + 1], **args)
            torch.testing.assert_close(solo[0], out[i])
        logits = torch.full((3, 50304), -math.inf)
        logits[:, BOS + 1] = 100
        logits[:, 3] = math.log(0.75)
        logits[:, 2] = math.log(0.25)
        draws = torch.tensor([0.0, 0.74, 0.76])
        for k in (0, 2, 40):
            self.assertEqual(_sample(logits, 1, k, draws).tolist(), [3, 3, 2])
        self.assertEqual(_sample(logits, 0, 0, draws).tolist(), [3, 3, 3])

    def test_file_backed_weights_and_bank(self):
        model = tiny(True, True, True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(asdict(model.cfg)))
            save_file(model.state_dict(), root / "model.safetensors")
            self.banks["mean"].save(root / "bank.pt")
            loaded, bank = generate.load_model(root)
            opts = {"encoder": self.encoder, "max_new_tokens": 4, "seed": 33}
            ids = [[BOS, 12, 13]]
            got = generate_batch(loaded, bank, ids, **opts)
            want = generate_batch(model, self.banks["mean"], ids, **opts)
            torch.testing.assert_close(got, want)
            self.assertEqual(bank.centers.dtype, torch.float16)

    def test_context_limit_and_validation(self):
        model = tiny()
        self.assertEqual(generate_batch(model, None, [[BOS]], max_new_tokens=0).shape, (1, 0))
        for prompt in ([[BOS, BOS]], [[1]], [[BOS, BOS + 1]], [[BOS, -1]], [BOS]):
            with self.assertRaises(ValueError):
                generate_batch(model, None, prompt, max_new_tokens=1)
        with self.assertRaisesRegex(ValueError, "context"):
            generate_batch(model, None, [[BOS, 1]], max_new_tokens=15)
        with self.assertRaisesRegex(ValueError, "uniforms"):
            generate_batch(model, None, [[BOS]], max_new_tokens=1, uniforms=[[1.0]])
        with self.assertRaisesRegex(ValueError, "bank"):
            CachedDecoder(tiny(sentence=True), None)
        decoder = CachedDecoder(model, None, capacity=3)
        decoder.prefill([[BOS]])
        decoder.step([BOS])
        with self.assertRaisesRegex(ValueError, "EOT"):
            decoder.step([3])
        decoder.step([BOS])
        with self.assertRaisesRegex(ValueError, "context"):
            decoder.step([BOS])


if __name__ == "__main__":
    unittest.main()
