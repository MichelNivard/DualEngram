"""Offline fixtures for layer-2 matching, interventions, progress and figures."""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare_e as c


def reports():
    def score(step, ppl, n=131072, mode="next"):
        return {
            "tokens": 131072 * step,
            "n": n,
            "starts": n // 20,
            "nll": math.log(ppl),
            "ppl": ppl,
            "accuracy": 0.36,
            "first_nll": math.log(ppl) + 0.25,
            "step": step,
            "mode": mode,
            "elapsed_s": step / 4,
        }

    return {
        c.BASE: {
            "arm": "token",
            "stats": {
                "token_layer": 2,
                "layer_e": 0,
                "context": 1024,
                "data_revision": "x",
            },
            "tokens": 131072 * 3000,
            "final": True,
            "elapsed_s": 750,
            "evaluations": [
                score(25, 6000),
                score(768, 48),
                score(1536, 32),
                score(2304, 27),
                score(3000, 25, 1048576),
            ],
        },
        c.EXTRA: {
            "arm": "token",
            "stats": {
                "token_layer": 2,
                "layer_e": True,
                "context": 1024,
                "data_revision": "x",
            },
            "tokens": 131072 * 2100,
            "final": True,
            "elapsed_s": 746,
            "evaluations": [
                score(25, 6100),
                score(768, 46),
                score(1536, 30),
                *(
                    score(2100, p, 1048576, m)
                    for p, m in zip((26, 27, 28, 30), c.MODES)
                ),
            ],
        },
    }


class ComparisonTests(unittest.TestCase):
    def test_interim_final_and_ablations(self):
        panel = c.prepare(reports())
        self.assertEqual(len(panel.matched), 3)
        rows = list(c.records(panel))
        matched = rows[5]
        self.assertAlmostEqual(matched["ppl_pct"], -6.25)
        self.assertAlmostEqual(matched["nll_delta"], math.log(30 / 32))
        self.assertNotIn("ppl_pct", rows[6])
        full = rows[8]
        self.assertEqual(full["phase"], "final")
        self.assertEqual(full["reference"], c.BASE)
        self.assertNotEqual(full["tokens"], full["reference_tokens"])
        self.assertAlmostEqual(full["ppl_pct"], 4.0)
        for i, row in enumerate(rows[9:]):
            self.assertEqual(row["reference"], c.EXTRA)
            self.assertEqual(row["tokens"], full["tokens"])
            self.assertAlmostEqual(row["ppl_pct"], 100 * ((27, 28, 30)[i] / 26 - 1))
        self.assertIn("Both additions disabled", c.markdown(panel))

    def test_mismatch_and_progress(self):
        data = reports()
        control = data[c.BASE]
        control["evaluations"][-1].update(n=4096, starts=204)
        control["evaluations"][2].update(n=16384, starts=819)
        panel = c.prepare(data)
        self.assertEqual(len(panel.matched), 2)
        normal = [
            r for r in c.records(panel) if r["mode"] == "next" and r["model"] == c.EXTRA
        ]
        self.assertNotIn("ppl_pct", normal[-1])
        self.assertNotIn("ppl_pct", normal[-2])
        control.update(
            final=False,
            step=20,
            tokens=20 * 131072,
            evaluations=control["evaluations"][:1],
        )
        panel = c.prepare({c.BASE: control})
        self.assertFalse(any(panel.finals.values()))
        self.assertEqual(panel.reports[c.BASE]["step"], 25)
        self.assertIn("Awaiting metrics", c.markdown(panel))
        self.assertFalse(panel.matched)

    def test_reject_incompatible_metadata_or_repeats(self):
        for mutate in (
            lambda r: r["stats"].update(token_layer=1),
            lambda r: r["stats"].update(layer_e=False),
            lambda r: r["stats"].update(context=512),
            lambda r: r["stats"].update(data_revision="y"),
            lambda r: r["evaluations"][1].update(starts=1),
            lambda r: r["evaluations"][0].update(nll=math.nan),
            lambda r: r["evaluations"][1].update(mode="off"),
            lambda r: r["evaluations"][-1].update(n=4096),
            lambda r: r["evaluations"].append(dict(r["evaluations"][0], ppl=4)),
            lambda r: r.update(final=False),
        ):
            data = reports()
            mutate(data[c.EXTRA])
            with self.assertRaises(ValueError):
                c.prepare(data)

    def test_plot_limits_and_time(self):
        panel = c.prepare(reports())
        fig = c.draw(panel)
        fig.canvas.draw()
        self.assertEqual(len(fig.axes), 3)
        x, y, d = fig.axes
        self.assertEqual(len(x.lines[0].get_ydata()), 3)
        self.assertEqual(len(x.lines[1].get_ydata()), 2)
        self.assertEqual(len(d.lines[1].get_ydata()), 2)
        self.assertAlmostEqual(y.lines[0].get_xdata()[0], 768 / 4 / 60)
        self.assertAlmostEqual(d.lines[1].get_ydata()[-1], -6.25)
        self.assertIsNone(c.draw(c.prepare({})))
        self.assertIsNone(c.draw(panel, 1_000_000_000))
        fig = c.draw(c.prepare({c.EXTRA: reports()[c.EXTRA]}), 0)
        self.assertEqual(len(fig.axes[0].lines), 1)
        self.assertEqual(len(fig.axes[2].lines), 1)

    def test_local_cli(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(c.compare, "read_public") as hf,
        ):
            root = Path(tmp)
            for name, report in reports().items():
                (root / name).mkdir()
                (root / name / "metrics.json").write_text(
                    json.dumps(report), encoding="utf-8"
                )
            out = root / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                c.main(
                    [
                        "--status",
                        "--files",
                        str(root / c.BASE),
                        str(root / c.EXTRA / "metrics.json"),
                        "--out",
                        str(out),
                    ]
                )
                self.assertFalse(out.exists())
                c.main(["--local", str(root), "--out", str(out)])
            hf.assert_not_called()
            self.assertTrue(
                (out / "comparison-e.png").read_bytes().startswith(b"\x89PNG")
            )
            self.assertIn("comparison-e.png", (out / "RESULTS-E.md").read_text())
            with (out / "comparison-e.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 12)


if __name__ == "__main__":
    unittest.main()
