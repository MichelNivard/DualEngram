"""Test same-position comparisons and matching on the original passage."""

import unittest

import numpy as np
from alignment import direct, numeric
from alignment_report import average_effect, paired, summarize
from eight import NAMES


class DirectTests(unittest.TestCase):
    def test_equal_weights_and_available_fourth(self):
        data = {n: {"cosine": np.zeros((48, 3))} for n in NAMES}
        data["mean-both"]["cosine"][:24] = [np.nan, 0, 0.6]
        data["mean-both"]["cosine"][24:] = [0.12, 0, 0.24]
        data["token"]["cosine"][:, 2] = 0.1
        result = average_effect(data, 64)
        np.testing.assert_allclose(result[:, 0], [0.02, 0, -0.01, -0.03, 0.02])
        np.testing.assert_allclose(result[3], -0.03)

    def test_shared_prompt_resampling(self):
        data = {n: {"cosine": np.zeros((50, 3))} for n in NAMES}
        data["plain"]["cosine"][:, 2] = np.linspace(0, 1, 50)
        data["token"]["cosine"][:, 2] = 1 - data["plain"]["cosine"][:, 2]
        np.testing.assert_allclose(average_effect(data, 64)[2:], -0.5)

    def test_self_and_unrelated(self):
        h = np.array([[[1.0, 0.0]] * 4, [[0.0, 1.0]] * 4])
        g = h.copy()
        g[0, 2] = [0.0, 1.0]
        g[1, 3] = np.nan
        scores = direct(g, h)
        self.assertEqual(numeric(scores["cosine"]), [[1, 0, 1], [1, 1, None]])
        self.assertEqual(numeric(scores["other"]), [[0, 1, 0], [0, 0, None]])
        with self.assertRaises(ValueError):
            direct(g, h[::-1])

    def test_change_is_not_final_difference(self):
        a = np.array([[0.2, 0.1, 0.1], [0.3, 0.3, 0.2], [0.0, np.nan, 0.8]])
        b = np.array([[0.4, 0.1, 0.1], [0.5, 0.3, 0.2], [0.4, 0.1, 0.1]])
        stats = paired(a, b, 32)
        self.assertEqual(stats["paired_n"], 2)
        self.assertAlmostEqual(stats["delta_change"], 0.2)
        self.assertAlmostEqual(stats["delta_fourth"], 0)
        self.assertAlmostEqual(stats["change_lo"], 0.2)

    def test_control_and_intersection(self):
        data = {
            name: {
                k: [[0.5, 0.3, 0.2], [0.1, 0.2, 0.3], [0.6, 0.6, 0.5]]
                for k in ("cosine", "other", "prompt", "human_prompt")
            }
            for name in NAMES
        }
        data["mean-both"]["cosine"][1][1] = None
        data["token"]["cosine"][2][1] = None
        rows = {r["model"]: r for r in summarize(data, 32)}
        self.assertEqual(rows["mean-both"]["paired_n"], 1)
        self.assertEqual(rows["mean-sentence"]["paired_n"], 3)
        self.assertEqual(rows["mean-both"]["control"], "token")
        self.assertEqual(rows["plain"]["all_model_n"], 1)
        self.assertEqual(rows["mean-both"]["second_n"], 3)
        self.assertEqual(rows["mean-both"]["n"], 2)


if __name__ == "__main__":
    unittest.main()
