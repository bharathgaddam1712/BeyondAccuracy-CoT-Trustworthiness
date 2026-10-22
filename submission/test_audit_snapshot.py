"""Regression tests for the independent audit's bin endpoints and validity checks."""
import unittest
from audit_snapshot import compute_metrics


class MetricAuditTests(unittest.TestCase):
    def test_endpoints_remain_in_denominator(self):
        values = compute_metrics([(0.0, 0), (1.0, 1), (1.0, 0)])
        self.assertEqual(values["n_valid"], 3)
        self.assertAlmostEqual(values["brier"], 1 / 3)
        self.assertAlmostEqual(values["ece"], 1 / 3)

    def test_zero_ece_can_coexist_with_positive_brier(self):
        values = compute_metrics([(0.5, 0), (0.5, 1)])
        self.assertEqual(values["ece"], 0)
        self.assertEqual(values["brier"], 0.25)

    def test_invalid_inputs_are_rejected(self):
        for pairs in [[], [(1.1, 0)], [(float("nan"), 1)], [(0.5, 2)]]:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                compute_metrics(pairs)


if __name__ == "__main__":
    unittest.main()
