import json
import math
import unittest
from statistics import NormalDist

import numpy as np

from atraf.metrics import evaluate, kqp


def reference_kqp(scores, q):
    """Gaussian-smoothed quantile normalized by its total mass."""
    n = len(scores)
    p = 1 - q
    h = math.sqrt(p * q / (n + 1))
    cdf = NormalDist().cdf
    return sum(
        (cdf((i / n - p) / h) - cdf(((i - 1) / n - p) / h)) * score
        for i, score in enumerate(sorted(scores), 1)
    ) / (cdf((1 - p) / h) - cdf(-p / h))


class MetricsTest(unittest.TestCase):
    def test_kqp_matches_scalar_formula(self):
        self.assertEqual(kqp(np.full(10, 7.0), 0.05), 7.0)
        rng = np.random.default_rng(42)
        for scores in ([2.5], [2, 2, 0, 3], rng.random(1023)):
            for q in (0.01, 0.1, 0.5, 0.9, 0.99):
                with self.subTest(n=len(scores), q=q):
                    self.assertAlmostEqual(
                        kqp(scores, q), reference_kqp(scores, q), places=13
                    )

    def test_raw_metrics_with_threshold_tie(self):
        result = evaluate([0.3, 0.5, 0.5, 0.7, 0.8], [0, 0, 1, 1, 0], 0.5)
        self.assertEqual(
            result,
            {
                "tp": 1,
                "fp": 1,
                "fn": 1,
                "tn": 2,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "roc_auc": 3.5 / 6,
            },
        )
        json.dumps(result, allow_nan=False)

    def test_no_alarms_or_only_one_class(self):
        result = evaluate([1, 1], [True, False], 1)
        for key in ("precision", "recall", "f1"):
            self.assertEqual(result[key], 0.0)
        self.assertEqual(result["roc_auc"], 0.5)
        for label in (0, 1):
            result = evaluate([1], [label], 0)
            self.assertIsNone(result["roc_auc"])
            self.assertEqual(result["f1"], label)
            json.dumps(result, allow_nan=False)

    def test_invalid_inputs(self):
        for scores in ([], [[0, 1]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                kqp(scores, 0.1)
            with self.assertRaises(ValueError):
                evaluate(scores, [0], 0)
        for q in (0, 1, -0.5, np.nan, np.inf, "bad"):
            with self.assertRaises(ValueError):
                kqp([1], q)
        for labels in ([0], [1, 2], [1, np.nan], [[0], [1]]):
            with self.assertRaises(ValueError):
                evaluate([0, 1], labels, 0)
        for threshold in (np.nan, np.inf, 1j):
            with self.assertRaises(ValueError):
                evaluate([0], [1], threshold)
