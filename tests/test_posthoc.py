"""CPU-only tests for E8 calibration on retrained headless predictions."""

import json
import unittest

from cop_mamba.metrics import eval_regression
from cop_mamba.training.posthoc import fit_and_score


def rows(prefix, pairs):
    return [
        dict(id=f"{prefix}_{i}", prediction=p, label=y)
        for i, (p, y) in enumerate(pairs)
    ]


class PosthocTests(unittest.TestCase):
    def setUp(self):
        # The ratio 0.75 has weight four. The other two ratios have weight one.
        self.valid = rows("v", [(1, 2), (-4, -3), (0, 3), (1, 0)])
        self.test = rows("t", [(-2, -1.5), (0, 0), (6, 3)])

    def test_weighted_median_and_unclipped_outputs(self):
        report, predictions = fit_and_score(self.valid, self.test)
        self.assertEqual(report["gain"], 0.75)
        self.assertEqual(report["valid_count"], 4)
        self.assertEqual(report["valid_nonzero_scores"], 3)
        self.assertEqual(report["test_count"], 3)
        self.assertEqual(report["metrics"], eval_regression([-1.5, 0, 4.5], [-1.5, 0, 3]))
        self.assertEqual(report["metrics"]["MAE"], 0.5)
        self.assertEqual([r["raw_prediction"] for r in predictions], [-2, 0, 6])
        self.assertEqual([r["prediction"] for r in predictions], [-1.5, 0, 4.5])
        self.assertEqual(self.test[2], dict(id="t_2", prediction=6, label=3))
        json.dumps((report, predictions), allow_nan=False)

    def test_test_split_cannot_influence_gain(self):
        for test in [self.test, rows("z", [(0, 0), (1, -3), (-1, 3)])]:
            self.assertEqual(fit_and_score(self.valid, test)[0]["gain"], 0.75)

    def test_median_ties(self):
        for left, right, expected in [(1, 2, 1), (-1, 2, 2), (0, 2, 2)]:
            valid = rows("v", [(1, right), (1, left)])
            self.assertEqual(fit_and_score(valid, self.test)[0]["gain"], expected)

    def test_invalid_fit(self):
        for pairs in [[(0, 1)], [(1, 0)], [(1, -2), (-1, 1)]]:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                fit_and_score(rows("v", pairs), self.test)

    def test_invalid_splits(self):
        for valid, test in [
            (self.valid, []),
            ([], self.test),
            (self.valid, self.test + self.valid[:1]),
            (self.valid * 2, self.test),
            (self.valid, self.test * 2),
            (rows("v", [(float("nan"), 1)]), self.test),
            (self.valid, rows("t", [(1, float("inf"))])),
        ]:
            with self.subTest(valid=valid, test=test), self.assertRaises(ValueError):
                fit_and_score(valid, test)


if __name__ == "__main__":
    unittest.main()
