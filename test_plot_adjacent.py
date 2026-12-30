"""Small offline fixtures for the paired sentence-similarity figure."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import eight

READY = all(find_spec(pkg) for pkg in ("matplotlib", "pysbd"))
if READY:
    import plot_adjacent


def fixture():
    def row(scores):
        return {
            "cosine": scores,
            "exact_repeat": [[0 if x is not None else None for x in pair] for pair in scores],
        }

    data = {name: row([[0.2, 0.6], [0.4, None]]) for name in ("human", *eight.NAMES)}
    data["token"] = row([[None, 0.8], [0.5, 0.8]])
    data["learned-both"] = row([[None, None], [None, None]])
    return data


@unittest.skipUnless(READY, "Requires Matplotlib and pySBD")
class PlotTests(unittest.TestCase):
    def test_matched_reference_for_each_arm(self):
        n, available, scores = plot_adjacent.prepare(fixture())
        self.assertEqual((n, available), (2, 3))
        self.assertEqual(scores["plain"]["wasserstein"], 0)
        self.assertEqual(scores["token"]["pairs"], 2)
        self.assertAlmostEqual(scores["token"]["human_mean"], 0.5)
        self.assertAlmostEqual(scores["token"]["wasserstein"], 0.15)
        self.assertEqual(scores["learned-both"]["pairs"], 0)

    def test_missing_data_and_invalid_input(self):
        data = fixture()
        fig = plot_adjacent.draw(data)
        labels = [t.get_text() for t in fig.texts]
        self.assertIn("0 / 4", labels)
        self.assertIn("No matched transitions", labels)
        self.assertIn("0.1500", labels)
        data["human"] = data["learned-both"]
        with self.assertRaisesRegex(ValueError, "No matched"):
            plot_adjacent.draw(data)
        data["token"]["cosine"] = [[2.0, 0.0], [0.3, 0.5]]
        with self.assertRaises(ValueError):
            plot_adjacent.prepare(data)

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "adjacent-data.json"
            src.write_text(json.dumps(fixture()), encoding="utf-8")
            out = Path(tmp) / "fig" / "adjacent.png"
            plot_adjacent.main(["--data", str(src), "--out", str(out)])
            self.assertTrue(out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
