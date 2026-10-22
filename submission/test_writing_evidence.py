"""Check independent nonlinear uncertainty against a scalar reference."""
import unittest
import numpy as np
from build_writing_evidence import ece, vector_ece, paired_recompute, holm


class WritingEvidenceTests(unittest.TestCase):
    def test_batched_endpoint_calibration(self):
        p = np.array([[0., 1., 1., .3], [.5, .5, .5, .5]])
        y = np.array([[0., 1., 0., 1.], [0., 1., 0., 1.]])
        np.testing.assert_allclose(vector_ece(p, y), [ece(a, b) for a, b in zip(p, y)])
        self.assertAlmostEqual(ece(p[0], y[0]), .425)
        self.assertEqual(ece(p[1], y[1]), 0.)

    def test_nonlinear_bootstrap_recomputes_metric(self):
        a = np.array([[.2, 0], [.5, 0], [.5, 1], [1., 0]], float)
        b = np.array([[.3, 1], [.3, 1], [.8, 0], [.9, 1]], float)
        result = paired_recompute(a, b, "ece", draws=30, seed=7)
        rng = np.random.default_rng(7)
        draws = []
        for _ in range(30):
            idx = rng.choice(len(a), len(a), replace=True)
            draws.append(ece(b[idx, 0], b[idx, 1])-ece(a[idx, 0], a[idx, 1]))
        np.testing.assert_allclose([result["ci_low"], result["ci_high"]], np.quantile(draws, [.025, .975]))
        self.assertEqual(result["n"], 4)

    def test_holm_known_family(self):
        np.testing.assert_allclose(holm(np.array([.01, .04, .03])), [.03, .06, .06])


if __name__ == "__main__":
    unittest.main()
