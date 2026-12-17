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

    def test_threshold_edge_cases(self):
        from patent_novelty.models.qwen3.evaluate_predictions import threshold
        for y, p in [([], []), ([0], [0.5]), ([1], [0.5]),
                     ([0, 1] * 5, [0.5] * 10), ([0, 1], [0., 1.])]:
            y, p = np.asarray(y), np.asarray(p)
            cuts = np.arange(101) / 100
            scores = [f1_score(y, p >= cut, labels=[0, 1], average="macro", zero_division=0)
                      for cut in cuts]
            best = max(range(len(cuts)), key=lambda i: (scores[i], -abs(cuts[i] - .5)))
            with self.subTest(y=y, p=p):
                self.assertEqual(threshold(y, p), cuts[best])

    def test_ipc_parsing_deduplicates_in_order(self):
        from patent_novelty.features.familiarity import _subclasses_from_ipcr
        from patent_novelty.features.foster import parse_ipcr_labels
        for parser in (_subclasses_from_ipcr, parse_ipcr_labels):
            for value in (" G06F123 | a61k9, G06F000, bad, H01L999",
                          [" G06F123", "a61k9", "G06F000", None, 42, "H01L999"]):
                self.assertEqual(parser(value), ["G06F", "A61K", "H01L"])
            self.assertEqual(parser(None), [])

    def test_claim_counts_and_cancelled_ranges(self):
        from patent_novelty.features.claims import claim_features, word_count
        self.assertEqual(word_count("LiFePO4 123 sensor-based patent's β2"), 4)
        self.assertEqual(claim_features("1-3. (canceled)\n4. A sensor with 3 parts."), (1, None, 4))
        self.assertEqual(claim_features("1. A sensor.\n3. A device."), (None, None, 4))

if __name__ == "__main__":
    unittest.main()
