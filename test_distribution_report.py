"""Offline checks for ordinal matching, paired resampling and the generated report."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import distribution_report as report


def source(first, second=None, third=None):
    scores = [list(row) for row in zip(first, second or first, third or first)]
    flags = [[None if x is None else int(x == 1) for x in row] for row in scores]
    return {"cosine": scores, "exact_repeat": flags}


def panel(first):
    return {name: source(first) for name in report.LABELS}


def summarize(data, draws=72):
    return {(r["transition"], r["model"]): r for r in report.summarize(data, draws=draws)}


class DistributionReportTests(unittest.TestCase):
    def test_matched_ordinal_scores_and_tail_metrics(self):
        data = panel([0.6, None, 0.8, 0.1])
        data["token"] = source(
            [-0.1, 0.2, None, 1.0], [0.95, 0.2, 0.3, 0.4], [None, None, None, 0.9]
        )
        rows = summarize(data)
        self.assertEqual(len(rows), 27)
        self.assertEqual(rows["1→2", "human"]["n"], 3)
        row = rows["1→2", "token"]
        self.assertEqual((row["n"], row["possible"]), (2, 4))
        self.assertAlmostEqual(row["matched_human_mean"], 0.35)
        self.assertAlmostEqual(row["mean"], 0.45)
        self.assertAlmostEqual(row["mean_gap"], 0.1)
        self.assertAlmostEqual(row["w1"], 0.3)
        self.assertEqual(row["fraction_ge_095"], 0.5)
        self.assertEqual(row["exact_repeats"], 1)
        self.assertEqual(row["exact_repeat_rate"], 0.5)
        np.testing.assert_allclose(
            [row[k] for k in ("p10", "p50", "p90")], np.quantile([-0.1, 1], [0.1, 0.5, 0.9])
        )
        self.assertAlmostEqual(rows["2→3", "token"]["fraction_ge_095"], 1 / 3)
        self.assertEqual(rows["2→3", "token"]["exact_repeats"], 0)
        self.assertEqual(rows["3→4", "token"]["n"], 1)
        self.assertNotIn("w1_lo", rows["3→4", "token"])

    def test_pairing_preserved_for_common_control_contrasts(self):
        data = panel([0.1, 0.2, 0.6, 0.7])
        data["token"] = source([0.3, 0.4, None, 0.9])
        data["learned-both"] = source([0.2, 0.3, -1.0, None])
        rows = summarize(data)
        self.assertEqual(rows["1→2", "mean-sentence"]["control"], "plain")
        self.assertEqual(rows["1→2", "token"]["control"], "plain")
        row = rows["1→2", "learned-both"]
        self.assertEqual(row["control"], "token")
        self.assertEqual(row["n"], 3)
        self.assertEqual(row["common_n"], 2)
        self.assertAlmostEqual(row["common_model_w1"], 0.1)
        self.assertAlmostEqual(row["common_control_w1"], 0.2)
        self.assertGreater(row["w1"], row["common_model_w1"])
        for key in ("w1_delta", "w1_delta_lo", "w1_delta_hi"):
            self.assertAlmostEqual(row[key], -0.1)

    def test_empirical_distance_uses_sorted_scores(self):
        data = panel([-0.5, 0.1, 0.4, 0.6])
        data["plain"] = source([0.6, 0.4, 0.1, -0.5])
        row = summarize(data)["1→2", "plain"]
        self.assertEqual(row["w1"], 0)
        self.assertGreater(row["w1_hi"], 0)

    def test_swaps_and_bootstrap_are_deterministic(self):
        data = panel([0.0] * 64)
        data["plain"] = source([1.0] * 64)
        rows = summarize(data)
        self.assertEqual(rows, summarize(data))
        row = rows["1→2", "plain"]
        self.assertEqual(row["w1_lo"], 1)
        self.assertEqual(row["w1_hi"], 1)
        self.assertLess(row["swap_w1_median"], 0.25)
        self.assertGreaterEqual(row["swap_w1_p95"], row["swap_w1_median"])
        self.assertEqual(rows["1→2", "token"]["swap_w1_median"], 0)

    def test_missing_and_invalid_records(self):
        data = panel([0.5, 0.7])
        data["plain"] = source([None, None])
        data["token"]["exact_repeat"][0][0] = None
        rows = summarize(data)
        self.assertEqual(rows["1→2", "plain"]["n"], 0)
        self.assertNotIn("w1", rows["1→2", "plain"])
        self.assertEqual(rows["1→2", "token"]["repeat_n"], 1)
        self.assertNotIn("exact_repeat_rate_hi", rows["1→2", "token"])
        self.assertNotIn("w1_delta", rows["1→2", "token"])
        for broken in (
            source([0.1]),
            source([0.1, 1.1]),
            source([np.inf, 0.4]),
            source([0.1, 0.4]) | {"exact_repeat": [[2] * 3] * 2},
        ):
            with self.assertRaises(ValueError):
                summarize(data | {"token": broken})

    def test_cli_writes_all_transitions_and_figure_links(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "distributions.json"
            out = Path(tmp) / "results"
            data = panel([0.3, 0.4, 0.5])
            data["metadata"] = "excluded"
            path.write_text(json.dumps(data), encoding="utf-8")
            report.main(["--data", str(path), "--out", str(out), "--draws", "16"])
            md = (out / "DISTRIBUTIONS.md").read_text(encoding="utf-8")
            self.assertNotIn("excluded", md)
            for suffix in ("", "-23", "-34"):
                for kind in ("histograms", "quantiles", "scatter"):
                    self.assertIn(f"]({kind}{suffix}.png)", md)
            with (out / "distribution-summary.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 27)
            self.assertEqual(rows[0]["model"], "human")
            self.assertEqual(rows[-1]["transition"], "3→4")
            self.assertEqual(rows[-1]["control"], "token")
            self.assertEqual(float(rows[-1]["w1_delta_lo"]), 0)


if __name__ == "__main__":
    unittest.main()
