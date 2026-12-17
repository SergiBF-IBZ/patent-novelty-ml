"""Small regression fixtures for helpers moved out of experiment scripts."""
import sys
from pathlib import Path
import unittest
import numpy as np
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from patent_novelty.features.claim_text import first_independent_claim
from patent_novelty.evaluation.common import tune_macro_f1_threshold

class SharedTests(unittest.TestCase):
    def test_claim_parser(self):
        self.assertIsNone(first_independent_claim(None))
        self.assertIsNone(first_independent_claim("Unnumbered claim"))
        self.assertEqual(first_independent_claim("1. A device comprising a sensor.\n2. The device of claim 1."), "A device comprising a sensor.")
        self.assertEqual(first_independent_claim("1. (canceled)\n2. A novel device."), "A novel device.")
        self.assertIsNone(first_independent_claim("2. A device."))

    def test_decile_rates_and_tied_risk_scores(self):
        import pandas as pd
        from patent_novelty.evaluation.deciles import decile_rates
        labels = pd.Series([0, 0, 1, 1] * 5, index=range(50, 70))
        increasing_risk = pd.Series(range(20), index=labels.index)
        expected = [0., 1.] * 5
        np.testing.assert_array_equal(decile_rates(labels, increasing_risk), expected)
        # Equal scores retain application order, as in the original analysis.
        tied_risk = pd.Series(0., index=labels.index)
        np.testing.assert_array_equal(decile_rates(labels, tied_risk), expected)

    def test_threshold_matches_exhaustive_validation(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, 100)
        p = rng.random(100)
        thresholds = np.arange(101) / 100
        scores = np.array([f1_score(y, p >= t, labels=[0, 1], average="macro", zero_division=0) for t in thresholds])
        tied = np.flatnonzero(scores == scores.max())
        best = tied[np.argmin(abs(thresholds[tied] - .5))]
        actual = tune_macro_f1_threshold(y, p)
        np.testing.assert_allclose(actual, (thresholds[best], scores[best]))

if __name__ == "__main__":
    unittest.main()
