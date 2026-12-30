"""Offline regression tests for the 48-prompt aggregate report."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import topic_report as report


def scores(last, stop=None):
    rows = [[0.3, 0.3, 0.3, last] for _ in range(48)]
    survival = [[1, 1, 1, 1] for _ in rows]
    if stop is not None:
        rows[stop][-1] = None
        survival[stop][-1] = 0
    return {**dict.fromkeys(report.METRICS, rows), "survival": survival}


def write(path, run, last, stop=None, **extra):
    name = run.removesuffix("-off")
    data = {
        "name": name,
        "repo": report.REPOS[name],
        "mode": "next" if run == name else "off",
        "seed": 7,
        "temperature": 0.8,
        "top_k": 40,
        "revision": name,
        "panel_sha256": "panel",
        "reference": scores(0.1),
        "generated": scores(last, stop),
        "adjacent": "omit me",
        **extra,
    }
    (path / f"{run}.json").write_text(json.dumps(data), encoding="utf-8")


class TopicReportTests(unittest.TestCase):
    def test_matched_contrasts_and_offline_reproduction(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            write(path, "plain", 0.2, 0)
            write(path, "token", 0.1, 1)
            write(path, "mean-both", 0.25, 2)
            write(path, "mean-both-off", 0.35, 3)
            out = path / "out"
            report.main(["--local", str(path), "--out", str(out)])
            text = (out / "TOPIC.md").read_text(encoding="utf-8")
            self.assertIn("Human reference", text)
            self.assertIn("| Mean both | Token only | 46 |", text)
            self.assertIn("| Mean both | Same model off | 46 |", text)
            self.assertIn("47/48", text)
            bundle = out / "topic-data.json"
            self.assertNotIn("omit me", bundle.read_text(encoding="utf-8"))
            with (out / "topic-summary.csv").open(encoding="utf-8") as file:
                rows = {
                    (r["comparison"], r["window"]): r
                    for r in csv.DictReader(file)
                    if r["metric"] == "clean_margin" and r["model"] == "mean-both"
                }
            self.assertEqual(rows["control", "change"]["n"], "46")
            self.assertAlmostEqual(float(rows["control", "change"]["mean"]), 0.15)
            self.assertAlmostEqual(float(rows["on_off", "193-256"]["mean"]), -0.10)
            self.assertEqual(rows["human", "early_matched"]["n"], "47")
            self.assertEqual(rows["level", "1-64"]["n"], "48")
            restored = path / "restored"
            report.main(["--data", str(bundle), "--out", str(restored)])
            for f in out.iterdir():
                self.assertEqual(f.read_bytes(), (restored / f.name).read_bytes())

    def test_missing_off_and_incompatible_records(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            write(path, "mean-sentence", 0.1)
            self.assertEqual(set(report.read(path)["scores"]), {"human", "mean-sentence"})
            for mismatch in (
                {"panel_sha256": "other"},
                {"seed": 0},
                {"revision": "other"},
                {"mode": "next"},
                {"reference": scores(0.2)},
                {"generated": scores(0.2) | {"survival": [[0] * 4] * 48}},
            ):
                write(path, "mean-sentence-off", 0.05, **mismatch)
                with self.assertRaises(ValueError):
                    report.read(path)


if __name__ == "__main__":
    unittest.main()
