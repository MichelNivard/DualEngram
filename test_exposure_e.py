"""Offline checks for token matching and shared schedule shading."""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from compare_e import BASE
from exposure_e import PREFIX, describe, draw, main, report, rows_for
from test_compare_e import fixed

SIZE = 131_072
TARGET = 3000


def fixture(stop=None):
    """Include a checkpoint at exactly 65% and one paired prefix during decay."""
    pair = fixed()
    for name, run in pair.items():
        run["stats"].update(
            first_batch_sha256="a" * 64,
            validation_sha256="b" * 64,
            source_sha256="c" * 64,
            batch=128,
            accumulation=1,
            pack_batch=16,
            seed=17,
            tokens_per_step=SIZE,
        )
        baseline = name == BASE
        evaluations = run["evaluations"]
        extra = [(1950, 29 if baseline else 28)]
        if not baseline:
            extra.append((2304, 26))
        for step, ppl in extra:
            evaluations.append(
                dict(
                    evaluations[1],
                    step=step,
                    tokens=step * SIZE,
                    nll=math.log(ppl),
                    ppl=ppl,
                )
            )
        # Deliberately include an additional, smaller interim evaluation.
        evaluations.append(dict(evaluations[1], n=8192, starts=125))
        evaluations.sort(key=lambda r: r["step"])
        run["history"] = []
        for step in (768, 1536, 1950, 2304):
            progress = (step - 1) / TARGET
            rate = 0.55 + 0.45 * math.cos(math.pi * max(0, (progress - 0.65) / 0.35))
            run["history"].append(
                {"step": step, "tokens": step * SIZE, "lr_fraction": round(rate, 6)}
            )
        if stop:
            run.update(
                final=False,
                step=stop,
                tokens=stop * SIZE,
                evaluations=[r for r in evaluations if r["step"] <= stop],
                history=[r for r in run["history"] if r["step"] <= stop],
            )
    return pair


class TestExposure(unittest.TestCase):
    def test_exact_matching(self):
        rows = rows_for(fixture())
        self.assertEqual(
            [r["phase"] for r in rows],
            ["warmup", "plateau", "plateau", "plateau", "cooldown"],
        )
        self.assertEqual([r["step"] for r in rows], [25, 768, 1536, 1950, 2304])
        self.assertTrue(all(r["validation_tokens"] == PREFIX for r in rows))
        self.assertTrue(all(r["target_tokens"] == TARGET * SIZE for r in rows))
        self.assertAlmostEqual(rows[0]["lr_fraction"], 25 / 180)
        self.assertAlmostEqual(rows[2]["delta_nll"], math.log(30 / 32))
        self.assertAlmostEqual(rows[2]["ppl_pct"], -6.25)
        self.assertIn(f"{rows[-1]['ppl_pct']:+.2f}%", describe(rows))
        self.assertTrue(math.isfinite(rows[-1]["accuracy_pp"]))
        self.assertIn("180-step warmup", report(rows))
        self.assertNotIn("elapsed time", report(rows))

    def test_reject_mismatch(self):
        for mutate in (
            lambda r: r["stats"].update(validation_sha256="d" * 64),
            lambda r: r["stats"].update(batch=16, accumulation=8),
            lambda r: r["stats"].update(target_steps=4000),
            lambda r: r["stats"].update(pack_batch=8),
            lambda r: r["stats"].update(tokens_per_step=32768),
            lambda r: r["history"][1].update(tokens=1),
            lambda r: r["history"][1].update(lr_fraction=0.83),
            lambda r: r["history"].pop(),
        ):
            pair = fixture()
            mutate(pair[BASE])
            with self.assertRaises(ValueError):
                rows_for(pair)
        pair = fixture()
        for run in pair.values():
            run["stats"].pop("target_steps")
        with self.assertRaises(ValueError):
            rows_for(pair)

    def test_interim_axis_is_planned_and_points_are_real(self):
        self.assertEqual(rows_for({}), [])
        self.assertIsNone(draw(rows_for(fixture(25))))
        for stop in (1536, 2304, None):
            rows = rows_for(fixture(stop))
            fig = draw(rows)
            fig.canvas.draw()
            for ax in fig.axes:
                extent = (
                    ax.patches[0]
                    .get_window_extent()
                    .transformed(ax.transData.inverted())
                )
                self.assertAlmostEqual(extent.x0, 0.65 * TARGET * SIZE / 1e6)
                self.assertAlmostEqual(extent.x1, TARGET * SIZE / 1e6)
                self.assertEqual(len(ax.patches), 1)
            for line in (*fig.axes[0].lines, fig.axes[1].lines[-1]):
                self.assertEqual(
                    list(line.get_xdata()), [r["tokens"] / 1e6 for r in rows[1:]]
                )

    def test_local_cli(self):
        with tempfile.TemporaryDirectory() as tmp, patch("compare.read_public") as hf:
            root = Path(tmp)
            for name, run in fixture().items():
                (root / name).mkdir()
                (root / name / "metrics.json").write_text(json.dumps(run))
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--local", str(root), "--out", str(root)])
            hf.assert_not_called()
            self.assertTrue(
                (root / "equal-tokens.png").read_bytes().startswith(b"\x89PNG")
            )
            self.assertIn(
                "Final scores and ablations", (root / "EQUAL-TOKENS.md").read_text()
            )
            with (root / "equal-tokens.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5)


if __name__ == "__main__":
    unittest.main()
