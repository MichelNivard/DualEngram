"""Small deterministic tests without an encoder download or access to the corpus."""

import json
import unittest

import numpy as np

from topic_score import EOS, METRICS, TopicScorer, numeric, paired, summarize


def prompts():
    rows = np.repeat(np.array([[10], [20], [30]], dtype=np.uint16), 128, axis=1)
    rows[:, 0] = EOS
    return rows


class Encoder:
    """One-hot features for the three topic words. Other words are ignored."""

    @property
    def model(self):
        return self

    def decode(self, tokens):
        return " ".join(f"w{t}" for t in tokens)

    def encode(self, texts, normalize, max_length):
        return [[t.split().count(w) for w in ("w10", "w20", "w30")] for t in texts]


class TopicTests(unittest.TestCase):
    def setUp(self):
        self.scorer = TopicScorer(prompts(), Encoder())
        self.same = np.repeat(prompts()[:, 1:2], 256, axis=1)

    def test_specificity_and_drift(self):
        ids = self.same.copy()
        ids[:, 192:] = np.roll(ids[:, 192:], 1, axis=0)
        scores = self.scorer.score(ids)
        self.assertEqual(set(scores), set(METRICS))
        for a in scores.values():
            self.assertEqual(a.shape, (3, 4))
        for prefix in ("", "lex_"):
            np.testing.assert_allclose(scores[prefix + "margin"][:, 0], 1)
            np.testing.assert_allclose(scores[prefix + "margin"][:, 3], -0.5)
            np.testing.assert_equal(scores[prefix + "cosine"][:, 3], 0)
            np.testing.assert_equal(scores[prefix + "top1"][:, 0], 1)
            np.testing.assert_equal(scores[prefix + "top1"][:, 3], 0)
        stats = summarize(scores, draws=100)
        self.assertEqual(stats["margin"]["change"]["mean"], -1.5)
        self.assertEqual(stats["margin"]["change"]["n"], 3)
        self.assertEqual(stats["margin"]["change"]["lo"], -1.5)

    def test_copied_and_looped_blocks_do_not_inflate_clean_score(self):
        copy = self.scorer.score(self.same)
        np.testing.assert_equal(copy["copy4"], 1)
        np.testing.assert_equal(copy["clean_margin"], 0)
        np.testing.assert_allclose(copy["repeat4"][:, 0], 60 / 61)
        np.testing.assert_allclose(copy["distinct4"], 1 / 61)
        block = np.tile(np.arange(100, 164), (3, 1))
        block[:, 10] = [10, 20, 30]
        repeated = self.scorer.score(np.tile(block, (1, 4)))
        np.testing.assert_equal(repeated["copy4"], 0)
        np.testing.assert_equal(repeated["repeat4"][:, 0], 0)
        np.testing.assert_equal(repeated["repeat4"][:, 1:], 1)
        np.testing.assert_equal(repeated["distinct4"], 1)
        np.testing.assert_array_less(0, repeated["clean_margin"][:, 0])
        np.testing.assert_array_less(repeated["clean_margin"][:, 0], 1)
        np.testing.assert_equal(repeated["clean_margin"][:, 1:], 0)
        np.testing.assert_allclose(repeated["lex_margin"][:, 0], repeated["lex_margin"][:, 1])

    def test_clean_score_keeps_original_norm(self):
        ids = self.same.copy()
        ids[:, 30:35] = 100
        out = self.scorer.score(ids)
        # Repeated unknown words vanish from the cleaned text while the original
        # prompt words are all copied except for isolated occurrences below.
        ids[:, 2:10] = np.arange(400, 408)
        ids[:, 6] = [10, 20, 30]
        mixed = self.scorer.score(ids)
        np.testing.assert_equal(out["clean_margin"][:, 0], 0)
        np.testing.assert_allclose(mixed["clean_margin"][:, 0], mixed["lex_margin"][:, 0])
        np.testing.assert_array_less(mixed["clean_margin"][:, 0], 1)

    def test_zero_vectors_and_ties(self):
        unrelated = self.scorer.score(np.full_like(self.same, 400))
        for prefix in ("", "lex_"):
            np.testing.assert_equal(unrelated[prefix + "margin"], 0)
            np.testing.assert_allclose(unrelated[prefix + "top1"], 1 / 3)
        duplicate = prompts()
        duplicate[1] = duplicate[0]
        ids = self.same.copy()
        ids[1] = ids[0]
        tied = TopicScorer(duplicate, Encoder()).score(ids)
        np.testing.assert_allclose(tied["top1"][:2], 0.5)
        np.testing.assert_allclose(tied["lex_margin"][:2], 0.5)

    def test_eos_censoring_and_json(self):
        ids = self.same.copy()
        ids[0, 0:] = EOS
        ids[1, 64:] = EOS
        ids[2, 255:] = EOS
        scores = self.scorer.score(ids)
        np.testing.assert_equal(scores["survival"], [[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]])
        # Distractors still include the two prompts whose generations ended.
        self.assertEqual(scores["margin"][2, 2], 1.0)
        numbers = json.loads(json.dumps(numeric(scores), allow_nan=False))
        self.assertIsNone(numbers["margin"][2][3])
        self.assertEqual(numbers["survival"][0][3], 0)
        results = summarize(numbers, draws=100)
        self.assertEqual(results, summarize(scores, draws=100))
        self.assertEqual([x["n"] for x in results["margin"]["blocks"]], [2, 1, 1, 0])
        self.assertIsNone(results["margin"]["blocks"][1]["lo"])
        self.assertIsNone(results["margin"]["change"]["mean"])
        self.assertEqual(results["survival"]["blocks"][3]["n"], 3)
        json.dumps(results, allow_nan=False)
        stopped = self.scorer.score(np.full_like(ids, EOS))
        self.assertTrue(np.isnan(stopped["cosine"]).all())
        self.assertFalse(stopped["survival"].any())

    def test_paired_change_excludes_different_early_stops(self):
        a = np.array([[0, 0, 0, np.nan], [1, 1, 1, 1], [1, 1, 1, 0.5], [0, 0, 0, 0.5]])
        b = np.array([[1, 1, 1, 0], [1, 1, 1, np.nan], [0, 0, 0, -0.25], [0, 0, 0, 0.75]])
        left = dict.fromkeys(METRICS, a)
        right = dict.fromkeys(METRICS, b)
        diff = paired(numeric(left), right, draws=200)
        self.assertEqual(diff, paired(left, right, draws=200))
        margin = diff["margin"]
        self.assertEqual(margin["blocks"][0]["n"], 4)
        self.assertEqual(margin["blocks"][0]["mean"], 0)
        self.assertEqual(margin["early_matched"]["mean"], 0.5)
        self.assertEqual(margin["change"]["n"], 2)
        for key in ("mean", "lo", "hi"):
            self.assertEqual(margin["change"][key], -0.25)
        json.dumps(diff, allow_nan=False)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            TopicScorer(prompts()[:1], Encoder())
        with self.assertRaises(ValueError):
            TopicScorer(self.same[:, :128], Encoder())
        for bad in (self.same[:1], self.same[:, :100], self.same.astype(float), self.same + EOS):
            with self.assertRaises(ValueError):
                self.scorer.score(bad)
        report = self.scorer.score(self.same)
        with self.assertRaises(ValueError):
            paired(report, {key: v[:1] for key, v in report.items()})
        with self.assertRaises(ValueError):
            summarize(report, draws=0)


if __name__ == "__main__":
    unittest.main()
