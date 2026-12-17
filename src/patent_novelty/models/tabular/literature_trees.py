"""Exploratory matched tree comparison with and without literature features.

Run: OMP_NUM_THREADS=4 python -B run.py literature-trees --bootstrap 400
Select between 15 and 31 leaves on validation, then refit on train+validation.
Both feature sets use identical applications, preprocessing and search budgets.
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from patent_novelty.evaluation.common import (
    APPS, FEATURES, RESULTS, ROOT, BINARY, CATEGORICAL, load_table, make_preprocessor,
)

FEATURE_NAMES = ['claims_basic', 'familiarity', 'foster', 'new_words']


def fit_predict(fit, apply, target, numeric, leaves):
    columns = CATEGORICAL + BINARY + numeric
    prep = make_preprocessor(numeric)
    x = prep.fit_transform(fit[columns])
    z = prep.transform(apply[columns])
    if hasattr(x, 'toarray'):
        x, z = x.toarray(), z.toarray()
    model = HistGradientBoostingClassifier(
        max_leaf_nodes=leaves, min_samples_leaf=100, max_iter=100,
        learning_rate=0.1, early_stopping=False, random_state=0,
    )
    model.fit(x, fit[target], sample_weight=compute_sample_weight('balanced', fit[target]))
    return model.predict_proba(z)[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', type=int, default=400)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.threads < 1:
        parser.error('bootstrap and threads must be positive')
    inputs = [APPS] + [FEATURES / f'{name}.parquet' for name in FEATURE_NAMES]
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing inputs:\n' + '\n'.join(missing))
    apps, groups = load_table(FEATURE_NAMES, all_rows=False)
    sets = {'basic': groups['claims_basic'], 'literature': sum(groups.values(), [])}
    if any('reuse' in column.lower() for column in sets['literature']):
        raise ValueError('Future reuse scores must never be prediction features')
    scores, validation, differences, predictions = [], [], [], []
    with threadpool_limits(limits=args.threads):
        for block in ['pre', 'post']:
            frame = apps[apps.block.eq(block)]
            train, val, test = [frame[frame.split.eq(s)] for s in ['train', 'val', 'test']]
            assert train.filing_date.max() < val.filing_date.min()
            assert val.filing_date.max() < test.filing_date.min()
            trainval = pd.concat([train, val])
            for target in ['y102', 'y103']:
                test_scores = {}
                for name, numeric in sets.items():
                    candidates = []
                    for leaves in [15, 31]:
                        p = fit_predict(train, val, target, numeric, leaves)
                        auc = roc_auc_score(val[target], p)
                        candidates.append((auc, leaves))
                        validation.append(dict(block=block, target=target, features=name,
                                               max_leaf_nodes=leaves, val_auc=auc))
                        print(f'{block} {target} {name} leaves={leaves}: val AUC {auc:.5f}', flush=True)
                    best_auc, leaves = max(candidates, key=lambda x: x[0])
                    p = fit_predict(trainval, test, target, numeric, leaves)
                    test_scores[name] = p
                    scores.append(dict(block=block, target=target, features=name,
                                       n_train=len(train), n_val=len(val), n_test=len(test),
                                       max_leaf_nodes=leaves, val_auc=best_auc,
                                       test_auc=roc_auc_score(test[target], p)))
                y = test[target].to_numpy()
                rng = np.random.default_rng(0)
                draws = []
                for _ in range(args.bootstrap):
                    idx = rng.integers(0, len(y), len(y))
                    draws.append([roc_auc_score(y[idx], test_scores[name][idx]) for name in sets])
                draws = np.asarray(draws)
                for i, row in enumerate(scores[-2:]):
                    row['ci_low'], row['ci_high'] = np.percentile(draws[:, i], [2.5, 97.5])
                delta = scores[-1]['test_auc'] - scores[-2]['test_auc']
                low, high = np.percentile(draws[:, 1] - draws[:, 0], [2.5, 97.5])
                differences.append(dict(block=block, target=target, auc_delta=delta,
                                        ci_low=low, ci_high=high, bootstrap=args.bootstrap))
                predictions.append(pd.DataFrame(dict(application_number=test.application_number,
                    block=block, target=target, label=y, **test_scores)))
                print(f'{block} {target}: basic={scores[-2]["test_auc"]:.5f}, '
                      f'literature={scores[-1]["test_auc"]:.5f}; delta={delta:+.5f} '
                      f'[{low:+.5f}, {high:+.5f}]', flush=True)
    RESULTS.mkdir(exist_ok=True)
    for suffix, rows in [('', scores), ('_validation', validation), ('_paired', differences)]:
        pd.DataFrame(rows).to_csv(RESULTS / f'results_literature_trees{suffix}.csv', index=False)
    out = ROOT / 'data' / 'predictions' / 'literature_trees.parquet'
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_parquet(out, index=False)
    def digest(path):
        result = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                result.update(chunk)
        return result.hexdigest()
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
        bootstrap=args.bootstrap, threads=args.threads, feature_columns=sets,
        fixed_parameters=dict(max_iter=100, min_samples_leaf=100, learning_rate=0.1,
                              early_stopping=False, random_state=0, class_weight='balanced'),
        selection='max validation AUC per block, target and feature set; leaves in [15,31]',
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        feature_builder_sha256={name: digest(ROOT / 'src' / 'patent_novelty' / 'features' / f'{name}.py')
                               for name in ['familiarity', 'foster', 'new_words']},
        runner_sha256=digest(Path(__file__)), predictions_sha256=digest(out),
        status='exploratory; test periods have been used in earlier project experiments')
    (RESULTS / 'literature_trees_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
