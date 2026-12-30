"""Sentence boundaries, truncation and the paired distribution statistic."""

import unittest

import pysbd

from adjacent import compare, first_three


class AdjacentTests(unittest.TestCase):
    def setUp(self):
        self.split = pysbd.Segmenter(language="en", clean=False, char_span=True)

    def test_fragment(self):
        self.assertEqual(
            first_three(
                self.split,
                "Left incomplete",
                " until now. Dr. Chen is here! Fine. More? Last.",
            ),
            ["Dr. Chen is here!", "Fine.", "More?"],
        )

    def test_complete_prompt(self):
        self.assertEqual(
            first_three(self.split, "Ready. ", "First. Second! Unfinished"),
            ["First.", "Second!"],
        )

    def test_paired_distance(self):
        g = {"cosine": [[0.4, 0.2], [0.2, None]], "exact_repeat": [[0, 0], [0, None]]}
        h = {"cosine": [[0.3, 0.5], [0.3, 0.7]]}
        both = compare(g, h, draws=25)
        self.assertEqual(both["n_by_pair"], [2, 1])
        self.assertAlmostEqual(both["wasserstein"], 0.1)
        self.assertAlmostEqual(both["bias"], -0.1)
        self.assertEqual(both["prompts"], 2)

    def test_spread_not_just_mean(self):
        g = {"cosine": [[0.3, 0.3]], "exact_repeat": [[0, 0]]}
        h = {"cosine": [[0.1, 0.5]]}
        both = compare(g, h, draws=10)
        self.assertAlmostEqual(both["bias"], 0)
        self.assertAlmostEqual(both["wasserstein"], 0.2)
        self.assertEqual(compare(g, g, draws=10)["wasserstein"], 0)
        self.assertEqual(compare(g, {"cosine": [[None, None]]})["pairs"], 0)


if __name__ == "__main__":
    unittest.main()
