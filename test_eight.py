"""Offline checks for exposure matching, terminal read modes and report generation."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eight


def runs():
    """Two common interim points, one uneven point, eight distinct terminal exposures."""
    reports = {}
    for i, name in enumerate(eight.NAMES):
        strategy, _, arm = name.rpartition("-")
        stats = {"data_revision": "a", "context": 1024, "max_seconds": 7200}
        modes = ("off",)
        if strategy:
            stats["bank"] = {
                "strategy": "sampled" if strategy == "sampled" else "mean",
                "fingerprint": "ref",
            }
            modes = ("next", "off", "shuffled", "key", "mean")
            if strategy == "learned":
                stats.update(learned_rows=10, sentence_table=2816)
                modes = modes[:3]
        end = 1_000_000 + i * 1000

        def row(tokens, n=2048, mode=modes[0], ppl=20 - i):
            return {
                "tokens": tokens,
                "n": n,
                "mode": mode,
                "starts": n // 32,
                "ppl": ppl,
                "nll": math.log(ppl),
                "first_nll": math.log(ppl + 2),
                "accuracy": 0.3,
                "step": tokens // 1000,
                "elapsed_s": 200.5,
            }

        reports[name] = {
            "arm": arm,
            "stats": stats,
            "tokens": end,
            "evaluations": [
                row(100_000),
                row(200_000),
                row(300_000, 4096 if i == 7 else 2048),
                *(row(end, 1_048_576, mode, 20 - i + j) for j, mode in enumerate(modes)),
            ],
        }
    return reports


class EightTests(unittest.TestCase):
    def test_exact_alignment_and_baselines(self):
        reports = runs()
        matched, finals = eight.prepare(reports)
        self.assertEqual(list(matched), [(100_000, 2048), (200_000, 2048)])
        self.assertEqual(set(finals["token"]), {"off"})
        self.assertEqual(set(finals["learned-both"]), {"next", "off", "shuffled"})
        self.assertEqual(len(finals["mean-both"]), 5)
        series, end = eight.index(reports["learned-both"], "learned-both")
        self.assertEqual(series[300_000, 4096]["elapsed_s"], 200.5)
        self.assertEqual(end["next"]["step"], 1007)
        data = {(r["phase"], r["model"], r["mode"]): r for r in eight.records(matched, finals)}
        learned = data["matched", "learned-both", "next"]
        self.assertEqual(learned["reference"], "token")
        self.assertAlmostEqual(learned["ppl_pct"], (13 / 19 - 1) * 100)
        self.assertEqual(learned["frozen_mean"], "mean-both")
        self.assertAlmostEqual(learned["ppl_pct_vs_mean"], (13 / 17 - 1) * 100)
        self.assertAlmostEqual(learned["first_nll_delta_vs_mean"], math.log(15 / 19))
        self.assertEqual(data["matched", "token", "off"]["reference"], "plain")
        self.assertEqual(data["matched", "learned-sentence", "next"]["reference"], "plain")
        self.assertNotIn("reference", data["matched", "plain", "off"])
        final = data["final", "learned-both", "next"]
        self.assertEqual(final["tokens"], 1_007_000)
        self.assertEqual(final["mean_tokens"], 1_003_000)
        self.assertEqual(final["reference_tokens"], 1_001_000)
        shuffle = data["final", "learned-both", "shuffled"]
        self.assertEqual(shuffle["reference"], "learned-both")
        self.assertAlmostEqual(shuffle["ppl_pct"], (15 / 13 - 1) * 100)
        self.assertNotIn("frozen_mean", shuffle)

    def test_unequal_terminal_eval_sizes_do_not_produce_contrasts(self):
        reports = runs()
        for row in reports["learned-sentence"]["evaluations"][3:]:
            row.update(n=8192, starts=256)
        matched, finals = eight.prepare(reports)
        data = {r["mode"]: r for r in eight.records({}, finals) if r["model"] == "learned-sentence"}
        self.assertNotIn("ppl_pct", data["next"])
        self.assertNotIn("ppl_pct_vs_mean", data["next"])
        self.assertIn("ppl_pct", data["off"])
        self.assertTrue(matched)

    def test_startup_progress_and_missing_runs(self):
        reports = runs()
        for r in reports.values():
            r["evaluations"] = r["evaluations"][:2]
            r["tokens"] = 200_000
        matched, finals = eight.prepare(reports)
        self.assertEqual(len(matched), 2)
        self.assertFalse(any(finals.values()))
        reports["token"].update(tokens=0, evaluations=[])
        reports["learned-sentence"] = None
        matched, finals = eight.prepare(reports)
        self.assertFalse(matched)
        text = eight.markdown(reports, matched, finals)
        self.assertIn("Unavailable", text)
        self.assertIn("No shared interim", text)
        self.assertIn("No terminal", text)

    def test_explicit_control_final_flag(self):
        r = runs()["plain"]
        r.update(final=False)
        self.assertFalse(eight.index(r, "plain")[1])
        r.update(final=True, tokens=300_000)
        r["evaluations"].pop()
        self.assertEqual(eight.index(r, "plain")[1]["off"]["n"], 2048)

    def test_first_assessment_can_precede_next_training_log(self):
        r = runs()["learned-sentence"]
        r.update(step=20, tokens=20_000, evaluations=r["evaluations"][:1])
        r["evaluations"][0].update(step=25, tokens=25_000)
        interim, final = eight.index(r, "learned-sentence")
        self.assertIn((25_000, 2048), interim)
        self.assertFalse(final)
        self.assertEqual(r["tokens"], 20_000)
        r["evaluations"][0].update(tokens=80_000)
        with self.assertRaises(ValueError):
            eight.index(r, "learned-sentence")

    def test_reject_incompatible_inputs(self):
        for mutate in (
            lambda r: r["learned-sentence"]["stats"].pop("learned_rows"),
            lambda r: r["learned-sentence"]["stats"].update(sentence_table=0),
            lambda r: r["learned-both"]["stats"]["bank"].update(strategy="sampled"),
            lambda r: r["learned-sentence"]["evaluations"][-1].update(mode="key"),
            lambda r: r["mean-both"]["stats"].update(learned_rows=10),
            lambda r: r["sampled-both"]["stats"]["bank"].update(fingerprint="other"),
            lambda r: r["plain"]["stats"].update(data_revision="other"),
            lambda r: r["token"]["evaluations"][0].update(starts=1),
            lambda r: r["plain"]["evaluations"][0].update(mode="next"),
            lambda r: r["learned-both"]["evaluations"][-1].update(starts=100),
            lambda r: r["learned-both"]["evaluations"][-1].update(n=1024),
            lambda r: r["mean-both"]["evaluations"][0].update(ppl=float("nan")),
        ):
            reports = runs()
            mutate(reports)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                eight.prepare(reports)

    @patch("compare.read_public", return_value=None)
    def test_public_repo_names(self, fetch):
        self.assertEqual(eight.load_reports(), dict.fromkeys(eight.NAMES))
        self.assertEqual(fetch.call_count, 8)
        fetch.assert_any_call("MichelNivard/DualEngram-100M-Sentence-Learned")
        fetch.assert_any_call("MichelNivard/DualEngram-100M-Both-Learned")

    @patch("compare.urlopen", side_effect=AssertionError("unexpected network request"))
    def test_local_cli(self, fetch):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(any(eight.load_reports(root).values()))
            for name, report in runs().items():
                (root / name).mkdir()
                (root / name / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
            out = root / "results"
            eight.main(["--local", str(root), "--out", str(out)])
            text = (out / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("200,000", text)
            self.assertNotIn("300,000", text)
            self.assertIn("1,007,000", text)
            self.assertIn("First NLL", text)
            self.assertIn("-23.53%", text)
            self.assertIn("shuffled", text)
            with (out / "comparison.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2 * 8 + 2 + 4 * 5 + 2 * 3)
            self.assertEqual(rows[0]["tokens"], "100000")
            self.assertEqual(rows[-1]["phase"], "final")
            self.assertEqual(rows[-1]["mode"], "shuffled")
            self.assertTrue(rows[-1]["first_nll"])
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
