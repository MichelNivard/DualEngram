"""Offline plot checks against the same eight synthetic runs as the tabular report."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from test_eight import runs

if find_spec("matplotlib"):
    import plot_eight


@unittest.skipUnless(find_spec("matplotlib"), "Plot tests require Matplotlib")
class PlotTests(unittest.TestCase):
    def test_curves_pairwise_and_all_eight_are_distinct(self):
        data = plot_eight.prepare(runs())
        self.assertEqual(data.n, 2048)
        self.assertEqual(len(data.matched), 8)
        self.assertEqual({row["tokens"] for row in data.matched.values()}, {200_000})
        self.assertEqual(data.latest["mean-both"]["tokens"], 300_000)
        # The eighth arm has another point, but on a different evaluation size.
        self.assertEqual(data.latest["learned-both"]["tokens"], 200_000)
        self.assertNotIn(300_000, data.changes["learned-both"])
        self.assertAlmostEqual(data.changes["mean-both"][300_000], 100 * (17 / 19 - 1))
        self.assertAlmostEqual(data.changes["mean-sentence"][300_000], 100 * (18 / 20 - 1))
        self.assertNotIn(1_007_000, data.curves["learned-both"])

    def test_single_interim_and_warmup(self):
        reports = runs()
        for r in reports.values():
            r["evaluations"] = r["evaluations"][:1]
            r["tokens"] = 100_000
        fig = plot_eight.draw(reports)
        fig.canvas.draw()
        self.assertEqual(len(fig.axes[0].lines), 4)
        self.assertEqual(len(fig.axes[2].lines), 4)
        self.assertIn("Latest interim evaluation", [t.get_text() for t in fig.axes[-1].texts])
        for r in reports.values():
            r["tokens"] = 101_000_000
            r["evaluations"].append(dict(r["evaluations"][0], tokens=r["tokens"]))
        self.assertEqual(list(plot_eight.prepare(reports).curves["plain"]), [101_000_000])
        self.assertEqual(len(plot_eight.prepare(reports, minimum=0).curves["plain"]), 2)

    def test_ablation_is_relative_to_own_final_read(self):
        fig = plot_eight.draw(runs())
        table = [t.get_text() for t in fig.axes[-1].texts]
        self.assertIn("Final checkpoint", table)
        self.assertIn("1.0M", table)
        self.assertIn("−31.58%", table)  # 13 vs Token at 19
        self.assertIn("+7.69%", table)  # 14 vs 13 with the sentence read off
        self.assertIn("+15.38%", table)  # 15 vs 13 with shuffled reads

    def test_missing_control_or_interim(self):
        reports = runs()
        reports["token"] = None
        data = plot_eight.prepare(reports)
        self.assertFalse(data.matched)
        self.assertFalse(data.changes["learned-both"])
        self.assertTrue(data.changes["learned-sentence"])
        self.assertTrue(data.finals["learned-both"])
        with self.assertRaisesRegex(ValueError, "interim"):
            plot_eight.prepare({})
        with self.assertRaisesRegex(ValueError, "min-tokens"):
            plot_eight.prepare(reports, minimum=2_000_000)

    def test_reject_incompatible_boundaries(self):
        reports = runs()
        reports["token"]["evaluations"][0]["starts"] += 1
        with self.assertRaisesRegex(ValueError, "boundary"):
            plot_eight.prepare(reports)

    @patch("compare.urlopen", side_effect=AssertionError("unexpected network request"))
    def test_local_cli(self, fetch):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, report in runs().items():
                (root / name).mkdir()
                (root / name / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
            out = root / "results" / "plot.png"
            plot_eight.main(["--local", str(root), "--out", str(out), "--min-tokens", "0"])
            self.assertTrue(out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
