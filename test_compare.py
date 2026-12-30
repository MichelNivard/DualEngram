"""Offline checks for four-way checkpoint alignment and signed contrasts."""

import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import compare


def runs():
    reports = []
    for i, (strategy, arm) in enumerate(compare.CELLS):
        loss = [4.1, 3.8, 3.9, 3.5][i]
        end = 655_360 + i * 16_384

        def row(tokens, n, mode="next", nll=loss):
            return {
                "mode": mode,
                "tokens": tokens,
                "n": n,
                "nll": nll,
                "ppl": math.exp(nll),
                "first_nll": nll + 0.25,
                "accuracy": 0.25,
                "starts": n // 20,
            }

        evaluations = [
            row(131_072, 1024),
            row(262_144, 1024),
            row(262_144, 2048),
            # Later but not comparable because the last arm used a different n.
            row(393_216, 2048 if i < 3 else 4096),
            row(524_288 + i * 16_384, 2048),
        ]
        for j, mode in enumerate(compare.MODES):
            evaluations.append(row(end, 8192, mode, loss - 0.2 + j * 0.03))
        reports.append(
            {
                "arm": arm,
                "tokens": end,
                "evaluations": evaluations,
                "stats": {"bank": {"strategy": strategy, "fingerprint": "abc"}},
            }
        )
    return reports


class ComparisonTests(unittest.TestCase):
    def test_alignment_and_effects(self):
        groups = compare.compare(runs())
        self.assertEqual(len(groups), 6)
        phase, mode, rows = groups[0]
        self.assertEqual((phase, mode), ("matched", "next"))
        self.assertEqual({(r["tokens"], r["n"]) for r in rows}, {(262_144, 2048)})
        fx = compare._effects(rows)
        self.assertAlmostEqual(fx["token"]["nll"], -0.35)
        self.assertAlmostEqual(fx["aggregation"]["nll"], -0.25)
        self.assertAlmostEqual(fx["interaction"]["nll"], -0.1)
        self.assertAlmostEqual(
            fx["interaction"]["ppl"], math.exp(3.5) - math.exp(3.9) - math.exp(3.8) + math.exp(4.1)
        )
        self.assertIsNone(compare._effects(groups[1][2])["token"]["tokens"])
        text = compare.markdown(groups)
        self.assertIn("262,144 training tokens", text)
        self.assertIn("Final training totals differ", text)
        self.assertIn("final mean", text)
        self.assertIn("-0.35000", text)

    def test_progress_at_eval_step_is_not_final(self):
        reports = runs()
        for r in reports:
            r["evaluations"] = r["evaluations"][:3]
            r["tokens"] = 262_144
        groups = compare.compare(reports)
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0][2])
        self.assertIn("No terminal", compare.markdown(groups))
        reports[-1] = None
        groups = compare.compare(reports)
        self.assertFalse(groups[0][2])
        self.assertNotIn("Factorial", compare.markdown(groups))

    def test_no_interim_but_final_scores(self):
        reports = runs()
        for r in reports:
            r["evaluations"] = r["evaluations"][-5:]
        for row in reports[-1]["evaluations"]:
            row["n"] = 16384
        groups = compare.compare(reports)
        self.assertFalse(groups[0][2])
        self.assertFalse(compare._effects(groups[-1][2]))
        text = compare.markdown(groups)
        self.assertIn("No common interim", text)
        self.assertIn("16,384", text)
        self.assertNotIn("Factorial differences", text)

    def test_reject_swapped_or_incompatible_inputs(self):
        reports = runs()
        with self.assertRaises(ValueError):
            compare.compare(reports[::-1])
        with self.assertRaises(ValueError):
            compare.compare(reports[2:] + reports[:2])
        reports[-1]["stats"]["bank"]["fingerprint"] = "different"
        with self.assertRaises(ValueError):
            compare.compare(reports)
        reports = runs()
        reports[1]["evaluations"][0]["nll"] = float("nan")
        with self.assertRaises(ValueError):
            compare.compare(reports)

    @patch("compare.urlopen", side_effect=AssertionError("unexpected network request"))
    def test_local_cli_and_csv(self, fetch):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, report in enumerate(runs()):
                path = Path(d) / str(i)
                path.mkdir()
                metrics = path / "metrics.json"
                metrics.write_text(json.dumps(report), encoding="utf-8")
                paths.append(str(path if i % 2 else metrics))
            output = Path(d) / "scores.csv"
            with redirect_stdout(io.StringIO()) as text:
                compare.main([*paths, "--csv", str(output)])
            self.assertIn("Factorial differences", text.getvalue())
            with output.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6 * (4 + 3))
            self.assertEqual(rows[0]["strategy"], "sampled")
            self.assertEqual(rows[0]["n"], "2048")
            self.assertEqual(rows[-1]["contrast"], "interaction")
            self.assertEqual(rows[-1]["tokens"], "")
            fetch.assert_not_called()

    @patch("compare.urlopen")
    def test_anonymous_cli_and_missing_metrics(self, fetch):
        reports = runs()
        fetch.side_effect = [io.BytesIO(json.dumps(r).encode()) for r in reports[:3]] + [
            HTTPError("https://huggingface.co", 404, "Pending", {}, None)
        ]
        with redirect_stdout(io.StringIO()) as text:
            compare.main([])
        self.assertEqual(fetch.call_count, 4)
        requests = [call.args[0] for call in fetch.call_args_list]
        self.assertTrue(
            requests[0].full_url.endswith("-Sentence-Sampled/resolve/main/metrics.json")
        )
        self.assertTrue(requests[3].full_url.endswith("-Both/resolve/main/metrics.json"))
        self.assertFalse(any(request.has_header("Authorization") for request in requests))
        self.assertIn("Awaiting public metrics for Mean both", text.getvalue())


if __name__ == "__main__":
    unittest.main()
