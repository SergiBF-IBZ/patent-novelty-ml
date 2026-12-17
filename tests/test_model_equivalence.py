"""Regression against CPU outputs captured before the course-style refactor.

Fixtures include training, validation selection, preprocessing and prediction.
They do not replace full-cohort or GPU reproducibility checks.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from patent_novelty.evaluation import common
from patent_novelty.models.patentsberta import evaluate_logistic
from patent_novelty.models.tabular import examiner_mlp

FIXTURE = Path(__file__).parent / 'fixtures/model_outputs.json'


def tabular_inputs():
    rng = np.random.default_rng(32)
    n = 96
    rows = pd.DataFrame({
        'field': np.resize(['A61K', 'G06F', 'H01L'], n),
        'small_entity': np.resize(['yes', 'no'], n),
        'continuation': rng.integers(0, 2, n).astype(float),
        'foreign': rng.integers(0, 2, n).astype(float),
        'claim_length': rng.normal(size=n),
        'filing_year': np.repeat([2008, 2009, 2010, 2011], 24),
        'vector_row': np.arange(n),
    })
    rows.loc[::9, 'claim_length'] = np.nan
    rows.loc[90:, 'field'] = 'UNSEEN'
    labels = pd.DataFrame({'y102': np.resize([0, 0, 1, 1], n),
                           'y103': np.resize([0, 1, 0, 1], n)})
    return rows.iloc[:72], rows.iloc[72:], labels.iloc[:72], labels.iloc[72:], rng.normal(size=(n, 8)).astype(np.float32)


def logistic_outputs():
    train, val, labels, _, vectors = tabular_inputs()
    outputs = {}
    for controls in (True, False):
        model = common.make_model(['claim_length'], .1, controls=controls)
        model.fit(train, labels.y102)
        outputs[f'tabular_{controls}'] = model.predict_proba(val).tolist()
        outputs[f'cv_{controls}'] = list(common.tune_C(train, labels.y102, ['claim_length'], controls=controls))
    for features in ('embeddings', 'controls_claims', 'controls_claims_embeddings'):
        x_train, x_val, _ = evaluate_logistic.design_matrices(train, val, vectors, ['claim_length'], features)
        model = evaluate_logistic.logistic(.1).fit(x_train, labels.y102)
        outputs[features] = model.predict_proba(x_val).tolist()
        outputs[features + '_inputs'] = x_val.tolist()
    return outputs


def sklearn_mlp_outputs():
    train, val, labels, _, _ = tabular_inputs()
    outputs = {}
    for layers in examiner_mlp.ARCHITECTURES:
        for alpha in examiner_mlp.WEIGHT_DECAY:
            model = examiner_mlp.network(['claim_length'], layers, alpha).fit(train, labels)
            outputs[f'{layers}_{alpha}'] = model.predict_proba(val).tolist()
    return outputs


def torch_outputs():
    import torch
    from patent_novelty.models.patentsberta import train_mlp
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(53)
        x = rng.normal(size=(1040, 7)).astype(np.float32)
        y = np.resize([[0, 0], [0, 1], [1, 0], [1, 1]], (1040, 2))
        x_val = rng.normal(size=(16, 7)).astype(np.float32)
        y_val = np.resize([[0, 0], [0, 1], [1, 0], [1, 1]], (16, 2))
        outputs = {}
        for joint in (False, True):
            with patch.object(train_mlp, 'MAX_EPOCHS', 4), patch.object(train_mlp, 'PATIENCE', 2):
                epochs, scores = train_mlp.train_network(x, y, x_val, y_val, torch.device('cpu'), joint,
                                                        widths=(8, 4), monitor_train=True)
            model, final, states = train_mlp.train_network(x, y, x_val, None, torch.device('cpu'), joint,
                                                          fixed_epochs=epochs, widths=(8, 4))
            outputs[str(joint)] = dict(epochs=epochs, validation=scores.tolist(), predictions=final.tolist(),
                                      states=None if states is None else states.tolist(),
                                      weights={k: v.tolist() for k, v in model.state_dict().items()})
        return outputs
    finally:
        torch.set_num_threads(previous_threads)


class ModelEquivalenceTests(unittest.TestCase):
    def assert_outputs(self, actual, expected):
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                with self.subTest(key=key):
                    self.assert_outputs(actual[key], expected[key])
        elif expected is None:
            self.assertIsNone(actual)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

    def check_outputs(self, key, function):
        expected = json.loads(FIXTURE.read_text())['outputs'][key]
        with threadpool_limits(limits=1), contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Got `batch_size`", category=UserWarning)
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.assert_outputs(function(), expected)

    def test_logistic_preprocessing_cv_and_predictions(self):
        self.check_outputs('logistic', logistic_outputs)

    def test_sklearn_mlp_candidates(self):
        self.check_outputs('sklearn_mlp', sklearn_mlp_outputs)

    @unittest.skipUnless(__import__('importlib').util.find_spec('torch'), 'PyTorch training environment required')
    def test_torch_training_selection_refit_and_weights(self):
        self.check_outputs('torch', torch_outputs)


if __name__ == '__main__':
    unittest.main()
