"""Offline checks for four- to six-model alignment, controls and signed contrasts."""

import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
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


def control(arm, shared=262_144, n=2048):
    nll = 4.2 if arm == "plain" else 4.0
    return {
        "arm": arm,
        "tokens": 1_000_000,
        "stats": {},
        "evaluations": [
            {"mode": "off", "tokens": shared, "n": n, "nll": nll, "starts": n // 20},
            {"mode": "off", "tokens": 1_000_000, "n": 1_048_576, "nll": nll - 0.25},
        ],
    }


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


class ControlTests(unittest.TestCase):
    def test_control_interim_vs_terminal(self):
        for arm in ("plain", "token"):
            r = control(arm, shared=100_663_296, n=131_072)
            r["tokens"] = 222_222_222
            r["evaluations"][1]["tokens"] = r["tokens"]
            interim, end = compare._index(r, ("", arm))
            self.assertEqual(list(interim), [(100_663_296, 131_072)])
            self.assertEqual(end["off"]["n"], 1_048_576)
            r["evaluations"][-1]["n"] = 131_072
            interim, end = compare._index(r, ("", arm))
            self.assertEqual(len(interim), 2)
            self.assertFalse(end)
            r["final"] = True
            self.assertEqual(compare._index(r, ("", arm))[1]["off"]["n"], 131_072)
            r["final"] = False
            r["evaluations"][1]["n"] = 1_048_576
            self.assertFalse(compare._index(r, ("", arm))[1])

    def test_five_way_match_can_be_earlier(self):
        original = runs()
        groups = compare.compare(original + [control("plain", shared=131_072, n=1024)])
        self.assertEqual(groups[:6], compare.compare(original))
        self.assertEqual(groups[0][2][0]["tokens"], 262_144)
        phase, arms, rows = groups[6]
        self.assertEqual((phase, arms), ("controlled", ("plain",)))
        self.assertEqual({(r["tokens"], r["n"]) for r in rows}, {(131_072, 1024)})
        values = compare._deltas(arms, rows)
        self.assertEqual(len(values), 4)
        self.assertAlmostEqual(values[0, "plain"]["nll"], -0.1)
        self.assertAlmostEqual(values[0, "plain"]["ppl_pct"], 100 * math.expm1(-0.1))
        self.assertIn("Final control", compare.markdown(groups))

    def test_six_way_both_vs_token(self):
        reports = runs() + [control("plain"), control("token")]
        groups = compare.compare(reports)
        phase, arms, rows = groups[6]
        self.assertEqual((phase, arms), ("controlled", ("plain", "token")))
        self.assertEqual(len(rows), 6)
        diffs = compare._deltas(arms, rows)
        self.assertEqual(len(diffs), 7)
        self.assertAlmostEqual(diffs[1, "token"]["nll"], -0.2)
        self.assertAlmostEqual(diffs[3, "token"]["nll"], -0.5)
        self.assertAlmostEqual(diffs[5, "plain"]["nll"], -0.2)
        self.assertAlmostEqual(diffs[1, "token"]["ppl"], math.exp(3.8) - math.exp(4.0))
        self.assertNotIn((0, "token"), diffs)
        self.assertFalse(compare._effects(rows))
        text = compare.markdown(groups)
        self.assertIn("vs Token only", text)
        self.assertIn("All 6 models saw 262,144", text)
        self.assertIn("Factorial differences", text)
        with self.assertRaises(ValueError):
            compare.compare(runs() + [control("token"), control("plain")])

    def test_missing_common_sample_excludes_deltas(self):
        groups = compare.compare(runs() + [control("plain"), control("token", n=4096)])
        self.assertFalse(groups[6][2])
        text = compare.markdown(groups)
        self.assertIn("No shared interim evaluation", text)
        self.assertIn("Factorial differences", text)
        reports = runs() + [control("token")]
        reports[-1]["evaluations"][0]["mode"] = "next"
        with self.assertRaises(ValueError):
            compare.compare(reports)

    @patch("compare.urlopen", side_effect=AssertionError("unexpected network request"))
    def test_local_six_csv(self, fetch):
        reports = runs() + [control("plain"), control("token")]
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, report in enumerate(reports):
                path = Path(d) / f"{i}.json"
                path.write_text(json.dumps(report), encoding="utf-8")
                paths.append(str(path))
            csv_path = Path(d) / "all.csv"
            with redirect_stdout(io.StringIO()):
                compare.main([*paths, "--csv", str(csv_path)])
            with csv_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            paired = [r for r in rows if r["contrast"] == "minus_token"]
            self.assertEqual(len(paired), 2)
            self.assertEqual({r["strategy"] for r in paired}, {"mean", "sampled"})
            self.assertEqual({r["arm"] for r in paired}, {"both"})
            self.assertAlmostEqual(float(paired[1]["ppl_pct"]), 100 * math.expm1(-0.5))
            controls = [r for r in rows if r["arm"] in ("plain", "token")]
            self.assertEqual({r["mode"] for r in controls}, {"off"})
            self.assertEqual(sum(r["phase"] == "final" for r in controls), 2)
            fetch.assert_not_called()

    @patch("compare.urlopen")
    def test_anonymous_control_flags(self, fetch):
        for arms in (("plain",), ("token",), ("plain", "token")):
            fetch.reset_mock()
            reports = runs() + [control(a) for a in arms]
            fetch.side_effect = [io.BytesIO(json.dumps(r).encode()) for r in reports]
            with redirect_stdout(io.StringIO()) as out:
                compare.main(["--" + a for a in arms])
            self.assertIn("Controls trained without sentence memory", out.getvalue())
            self.assertEqual(fetch.call_count, 4 + len(arms))
            for arm, call in zip(arms, fetch.call_args_list[4:]):
                req = call.args[0]
                self.assertEqual(
                    req.full_url,
                    f"https://huggingface.co/MichelNivard/DualEngram-100M-{arm.title()}/resolve/main/metrics.json",
                )
                self.assertFalse(req.has_header("Authorization"))

    @unittest.skipUnless(find_spec("matplotlib"), "Optional plotting dependency")
    def test_plot_matching(self):
        import plot

        reports = runs() + [control("plain"), control("token")]
        for n in (4, 5, 6):
            tokens, size, nll, relative, normal, deltas = plot.prepare(reports[:n], 0)
            self.assertEqual(nll.shape[1], n)
            self.assertEqual(relative.shape[1], 4)
            # With four runs the 1024-token prefix covers more checkpoints.
            # Both controls were evaluated only on the 2048-token prefix.
            self.assertEqual((tokens[-1], size), (262_144, 1024 if n == 4 else 2048))
            self.assertEqual(len(normal), 4)
            self.assertEqual(deltas.shape, (4, 4))
            reference = 4.2 if n > 4 else 4.1
            self.assertAlmostEqual(relative[-1, 0], 100 * math.expm1(4.1 - reference))
            reference = 4.0 if n == 6 else reference
            self.assertAlmostEqual(relative[-1, 3], 100 * math.expm1(3.5 - reference))
        fig = plot.draw(reports, 0)
        self.assertEqual(len(fig.axes[0].lines), 6)
        self.assertEqual(len(fig.legends[0].texts), 6)


if __name__ == "__main__":
    unittest.main()
