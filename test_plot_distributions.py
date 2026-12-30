"""Offline checks for paired distributions and their plotting scales."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import eight

if find_spec("matplotlib"):
    import plot_distributions as plots


def fixture():
    def row(scores):
        return {
            "cosine": scores,
            "exact_repeat": [[None if x is None else int(x == 1) for x in s] for s in scores],
        }

    ref = [[0.6, 0.2, 0.3], [None, 0.5, None], [0.8, 0.8, 0.9], [0.1, None, 0.2]]
    data = {name: row([s.copy() for s in ref]) for name in ("human", *eight.NAMES)}
    data["token"] = row([[-0.09, 0.7, None], [0.2, None, 0.1], [None, 0.2, 0.9], [1, 0.5, 0.4]])
    data["learned-both"] = row([[None] * 3 for _ in ref])
    return data


@unittest.skipUnless(find_spec("matplotlib"), "Plot tests require Matplotlib")
class DistributionTests(unittest.TestCase):
    def test_primary_across_matched_prompts(self):
        rows = plots.prepare(fixture())
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows["token"].possible, 4)
        self.assertEqual(rows["token"].corpus.tolist(), [0.6, 0.1])
        self.assertEqual(rows["token"].model.tolist(), [-0.09, 1])
        self.assertEqual(rows["plain"].corpus.tolist(), [0.6, 0.8, 0.1])
        self.assertEqual(rows["learned-both"].corpus.size, 0)

    def test_later_pairs_preserve_ordinal_position(self):
        data = fixture()
        for pair, corpus, model in (
            ("1", [0.2, 0.8], [0.7, 0.2]),
            ("2", [0.9, 0.2], [0.9, 0.4]),
            ("successors", [0.2, 0.8, 0.9, 0.2], [0.7, 0.2, 0.9, 0.4]),
        ):
            row = plots.prepare(data, pair)["token"]
            self.assertEqual(row.possible, 8 if pair == "successors" else 4)
            self.assertEqual(row.corpus.tolist(), corpus)
            self.assertEqual(row.model.tolist(), model)

    def test_common_bins_include_minimum_and_maximum(self):
        rows = plots.prepare(fixture())
        edges = plots.bins(rows)
        np.testing.assert_allclose(np.diff(edges), 0.05)
        counts = plots.percentages(rows["token"].model, edges)
        self.assertEqual(counts[0], 50)
        self.assertEqual(counts[-1], 50)
        self.assertEqual(counts.sum(), 100)
        x, y = plots.qq(rows["token"])
        self.assertEqual(x.tolist(), [0.1, 0.6])
        self.assertEqual(y.tolist(), [-0.09, 1.0])

    def test_shared_scales_and_missing_arm(self):
        rows = plots.prepare(fixture())
        for qq in (False, True):
            fig = plots.draw(rows, quantiles=qq)
            self.assertEqual(len(fig.axes), 8)
            self.assertEqual(len({ax.get_xlim() for ax in fig.axes}), 1)
            self.assertEqual(len({ax.get_ylim() for ax in fig.axes}), 1)
            self.assertIn("No matched pairs", [s.get_text() for s in fig.axes[-1].texts])
            if qq:
                ax = fig.axes[0]
                self.assertEqual(ax.get_xlim(), ax.get_ylim())
                np.testing.assert_allclose(ax.lines[0].get_xdata(), ax.lines[0].get_ydata())

    def test_invalid_alignment(self):
        data = fixture()
        data["token"]["cosine"].pop()
        with self.assertRaisesRegex(ValueError, "prompt counts"):
            plots.prepare(data)
        data["token"]["cosine"] = [[0.4, 0.6]]
        with self.assertRaisesRegex(ValueError, "cosine"):
            plots.prepare(data)

    def test_scatter_preserves_pairs_and_both_axis_scales(self):
        rows = plots.prepare(fixture())
        fig = plots.draw(rows, scatter=True)
        for ax, (name, _) in zip(fig.axes, plots.PANELS, strict=True):
            row = rows[name]
            self.assertEqual(ax.get_xlim(), ax.get_ylim())
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), ax.lines[0].get_ydata())
            if len(row.model):
                points = ax.collections[0]
                self.assertTrue(0 < points.get_alpha() < 1)
                np.testing.assert_array_equal(
                    points.get_offsets(), np.column_stack((row.corpus, row.model))
                )
        self.assertIn("r = −1.000", [s.get_text() for s in fig.axes[4].texts])
        self.assertIn("r undefined", [s.get_text() for s in fig.axes[-1].texts])

    def test_correlation_and_distribution_match_are_distinct(self):
        x = np.array([0.1, 0.3, 0.5])
        reverse = plots.Matched(x, x[::-1], 3)
        a, b = plots.qq(reverse)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(plots.pearson(reverse), -1)
        self.assertAlmostEqual(plots.pearson(plots.Matched(x, x + 0.2, 3)), 1)
        flat = np.full(3, 0.1)
        for a, b in ((flat, x), (x, flat), (x[:1], x[:1]), (x[:0], x[:0])):
            self.assertIsNone(plots.pearson(plots.Matched(a, b, 3)))

    def test_cli_writes_all_three_figures(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "distributions.json"
            src.write_text(json.dumps(fixture()), encoding="utf-8")
            out = Path(tmp) / "figures"
            plots.main(["--data", str(src), "--out", str(out), "--pair", "successors"])
            for name in ("histograms.png", "quantiles.png", "scatter.png"):
                self.assertTrue((out / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
