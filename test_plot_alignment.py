"""Offline checks for the direct same-position comparison."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import eight

if find_spec("matplotlib"):
    import plot_alignment as plot


def fixture():
    rows = {
        name: {"cosine": [[0.6, 0.5, 0.4], [0.2, 0.3, 0.2], [0.3, 0.3, 0.3], [0.5, 0.5, 0.5]]}
        for name in eight.NAMES
    }
    rows["plain"]["cosine"][2][1] = None
    rows["learned-both"]["cosine"][3][2] = None
    rows["token"]["cosine"][1][2] = 0.1
    rows["mean-sentence"]["cosine"][0][2] = 0.5
    return rows


@unittest.skipUnless(find_spec("matplotlib"), "Plot tests require Matplotlib")
class AlignmentTests(unittest.TestCase):
    def test_one_complete_subset_and_signed_changes(self):
        n, total, means = plot.prepare(fixture())
        self.assertEqual((n, total), (2, 4))
        for values in means.values():
            np.testing.assert_allclose(values[:2], [0.4, 0.4])
        left, right = [list(plot.changes(means, names)) for names in plot.COLUMNS]
        self.assertAlmostEqual(left[0][0], -0.1)
        self.assertIsNone(left[0][1])
        self.assertAlmostEqual(left[1][1], 0.05)
        self.assertAlmostEqual(right[0][0], -0.15)
        self.assertAlmostEqual(right[1][1], 0.05)

    def test_equal_axes_and_unsmoothed_lines(self):
        data = fixture()
        _, _, means = plot.prepare(data)
        fig = plot.draw(data)
        self.assertEqual(fig.axes[0].get_ylim(), fig.axes[1].get_ylim())
        for ax in fig.axes:
            self.assertEqual(len(ax.lines), 4)
            for line in ax.lines:
                np.testing.assert_array_equal(line.get_xdata(), [2, 3, 4])
                np.testing.assert_allclose(line.get_ydata(), means[line.get_label()])

    def test_reject_incomplete_or_unaligned_inputs(self):
        data = fixture()
        data["mean-both"]["cosine"] = [[None] * 3] * 4
        with self.assertRaisesRegex(ValueError, "complete"):
            plot.prepare(data)
        data["mean-both"]["cosine"].pop()
        with self.assertRaisesRegex(ValueError, "counts"):
            plot.prepare(data)

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "alignment.json"
            src.write_text(json.dumps(fixture()), encoding="utf-8")
            dest = Path(tmp) / "figures" / "alignment.png"
            plot.main(["--data", str(src), "--out", str(dest)])
            self.assertTrue(dest.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
