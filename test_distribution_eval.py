"""Private generation panel tests. No network or paid job is needed."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from bank import SentenceBank
from cached_generation import generate_batch
from corpus import BOS, CorpusEncoder
from distribution_eval import SEED, STEPS, generate, read_input
from distribution_prompts import segmenter
from distribution_score import read_generated, score, sentences
from launch_eval import inputs
from test_cached_generation import tiny
from test_generate import EncoderStub


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(991)
        cls.encoder = CorpusEncoder(model=EncoderStub())
        cls.bank = SentenceBank.build(
            [(torch.randn(32, 256), torch.randn(32, 256))],
            slots=32,
            device="cpu",
            page_size=8,
        )
        prompts = [
            "A cat sat here.",
            "Hello!",
            "One. Two.",
            "The question was a question?",
        ]
        cls.inputs = [cls.encoder.encode_prompt(s).tokens.tolist() for s in prompts]
        cls.lens = np.array([len(row) for row in cls.inputs])
        cls.padded = np.array(
            [r + [BOS] * (cls.lens.max() - len(r)) for r in cls.inputs]
        )

    def test_generation_matches_separate_streams(self):
        draws = torch.rand(
            (len(self.inputs), 6),
            generator=torch.Generator().manual_seed(SEED),
            dtype=torch.float64,
        )
        for sentence, learned in [(False, False), (True, False), (True, True)]:
            model = tiny(True, sentence, learned)
            bank = self.bank if sentence else None
            expected = torch.cat(
                [
                    generate_batch(
                        model,
                        bank,
                        [p],
                        max_new_tokens=6,
                        encoder=self.encoder,
                        uniforms=draws[i : i + 1],
                    )
                    for i, p in enumerate(self.inputs)
                ]
            ).numpy()
            for block in (2, 4):
                result = generate(
                    model,
                    bank,
                    self.padded,
                    self.lens,
                    self.encoder,
                    block=block,
                    steps=6,
                )
                np.testing.assert_array_equal(result, expected)

    def test_eot_during_mixed_length_prefill(self):
        model = tiny()
        with patch(
            "distribution_eval._sample",
            side_effect=lambda *a: torch.full((len(self.lens),), BOS),
        ):
            out = generate(model, None, self.padded, self.lens, None, steps=6)
            self.assertTrue((out == BOS).all())
        with self.assertRaises(ValueError):
            generate(model, None, self.padded, self.lens - 1, None, steps=6)

    def test_never_send_continuations(self):
        with TemporaryDirectory() as d:
            src = Path(d) / "in.npz"
            np.savez(
                src,
                prompts=np.arange(102400).reshape(1024, 100),
                prompt_lengths=np.ones(1024),
                natural=np.zeros(1),
                natural_lengths=np.zeros(1),
            )
            with patch("launch_eval.verify"):
                payload, h = inputs(src)
            read_input(io.BytesIO(payload), h, isolated=True)
            with self.assertRaises(ValueError):
                read_input(src, h, isolated=True)
            with self.assertRaises(ValueError):
                read_input(io.BytesIO(payload), "wrong", isolated=True)

    def test_check_pinned_samples(self):
        with TemporaryDirectory() as d:
            src = Path(d) / "samples.npz"
            ids = np.ones((3, STEPS), dtype=np.uint16)

            def put():
                np.savez(
                    src,
                    ids=ids,
                    model="x",
                    revision="y",
                    digest="z",
                    seed=SEED,
                    temperature=0.8,
                    top_k=40,
                )

            put()
            np.testing.assert_array_equal(ids, read_generated(src, "x", "y", "z", 3))
            with self.assertRaises(ValueError):
                read_generated(src, "x", "w", "z", 3)
            ids[1, 2] = BOS
            put()
            with self.assertRaises(ValueError):
                read_generated(src, "x", "y", "z", 3)

    def test_alignment_and_fragment(self):
        s = sentences(" The dog sleeps. Is this a test? The next part", segmenter())
        self.assertEqual(s, ["The dog sleeps.", "Is this a test?", None])
        self.assertEqual(sentences("", segmenter()), [None] * 3)
        rows = [
            ["A cat.", "A  CAT.", None, "The sentence."],
            ["A cat.", None, "X.", "x."],
        ]
        result = score(rows, self.encoder)
        self.assertEqual(result["exact_repeat"], [[1, None, None], [None, None, 1]])
        self.assertIsNone(result["cosine"][1][1])


if __name__ == "__main__":
    unittest.main()
