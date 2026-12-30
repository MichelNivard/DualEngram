"""Small exact checks for the CPU-only expert routing diagnostic."""

import json
import unittest

import numpy as np
from route_reuse import BOS, ROWS, TOP, _overlap, analyze


def fixture(docs):
    tokens = np.array([token for doc in docs for token in [BOS, *doc]], dtype=np.uint16)
    routes = np.arange(len(tokens) * TOP, dtype=np.int32).reshape(-1, TOP)
    return tokens, routes


class ReuseTests(unittest.TestCase):
    def test_exact_overlap_counts(self):
        rng = np.random.default_rng(42)
        reads = np.array([rng.choice(19, TOP, replace=False) for _ in range(13)])
        doc = np.array([0] * 3 + [1] * 5 + [2] * 5)
        overlaps = _overlap(reads, doc, 3)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            expected = sum(
                len(set(a) & set(b)) for a in reads[doc == i] for b in reads[doc == j]
            )
            self.assertEqual(overlaps[i, j], expected)
            self.assertEqual(overlaps[j, i], expected)

    def test_within_token_all_pairs(self):
        # A and B share a term beyond the matching token. C has unrelated terms.
        # Two occurrences in A produce 2 pairs vs B and 2 vs C.
        x, r = fixture([[5, 5, 11, 12], [5, 11, 13], [5, 14, 15]])
        a1, a2, b, c = np.flatnonzero(x == 5)
        r[b] = r[a1, ::-1]
        r[c, :4] = r[a2, :4]
        score = analyze(x, r)["token"]
        self.assertEqual(score["types"], 1)
        self.assertEqual((score["high_pairs"], score["low_pairs"]), (2, 3))
        self.assertEqual(score["low_cosine"], 0)
        self.assertGreater(score["high_cosine"], 0)
        self.assertAlmostEqual(score["high_share"], 8 / (8 * 2))
        self.assertAlmostEqual(score["low_share"], 4 / (8 * 3))
        self.assertAlmostEqual(score["difference_pp"], 100 / 3)

    def test_same_phrase_and_duplicate_filter(self):
        docs = [[5, 6, 7, 10, 11], [5, 6, 7, 10, 12], [5, 6, 7, 13, 14]]
        x, r = fixture([*docs, docs[0]])
        a, b, _c, _ = np.flatnonzero(x == 7)
        r[b] = r[a]
        data = analyze(x, r)
        self.assertEqual(data["unique_documents"], 3)
        self.assertEqual(data["eligible_doc_pairs"], 3)
        t = data["trigram"]
        self.assertEqual((t["types"], t["high_pairs"], t["low_pairs"]), (1, 1, 2))
        self.assertAlmostEqual(t["high_share"], 1.0)
        self.assertEqual(t["low_cosine"], 0)
        self.assertAlmostEqual(t["difference_pp"], 100.0)
        self.assertTrue(json.dumps(data, allow_nan=False))

    def test_equal_lexical_weights(self):
        x, r = fixture(
            [
                [1, 1, 1, 8, 11],
                [1, 8, 12],
                [1, 13, 14],
                [2, 18, 21],
                [2, 18, 22],
                [2, 23, 24],
            ]
        )
        r[x == 1] = np.arange(TOP)
        score = analyze(x, r)["token"]
        # Type 1 has three times as many high-tail pairs as type 2.
        self.assertEqual(score["types"], 2)
        self.assertEqual(score["high_pairs"], 4)
        self.assertAlmostEqual(score["high_share"], 0.5)
        self.assertAlmostEqual(score["low_share"], 0.5)
        self.assertAlmostEqual(score["difference_pp"], 0.0)

    def test_no_contrast_for_tied_similarity(self):
        x, r = fixture([[1, 10], [1, 11], [1, 12]])
        r[:] = np.arange(TOP)
        data = analyze(x, r)
        self.assertEqual(data["token"]["types"], 0)
        self.assertIsNone(data["token"]["high_share"])
        self.assertEqual(data["distinct_rows"], 8)
        self.assertEqual(data["selections"], len(x) * 8)
        self.assertAlmostEqual(data["effective_rows"], 8.0)
        self.assertAlmostEqual(data["top_1pct_share"], 1.0)
        self.assertAlmostEqual(data["coverage"], 8 / ROWS)

    def test_invalid_ids_and_shape(self):
        x, r = fixture([[1, 2]])
        for broken in (r[:, 1:], r.astype(float), r * 0, r - 1, r + ROWS, r[:-1]):
            with self.assertRaises(ValueError):
                analyze(x, broken)
        with self.assertRaises(ValueError):
            analyze(np.array([1, -3, 5]), r)

    def test_packed_window_resets_phrase(self):
        x, r = fixture(
            [[5, 6, 7, 10, 11], [5, 6, 7, 10, 12], [13] * 1009 + [5, 6, 7, 13, 14]]
        )
        self.assertEqual(x[1024], 7)
        self.assertEqual(analyze(x, r)["trigram"]["types"], 0)

    def test_near_duplicate_pairs_and_full_grid_share(self):
        x, r = fixture([[3] * 100 + [4], [3] * 100 + [5], [42] * 3000])
        report = analyze(x, r)
        self.assertEqual(report["unique_documents"], 3)
        self.assertEqual(report["eligible_doc_pairs"], 2)
        self.assertAlmostEqual(report["top_1pct_share"], (ROWS // 100) / r.size)


if __name__ == "__main__":
    unittest.main()
