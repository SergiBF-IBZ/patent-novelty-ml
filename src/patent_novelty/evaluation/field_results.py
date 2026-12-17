"""Break down saved literature-tree test predictions by technological field."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from patent_novelty.config import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', type=int, default=400)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('bootstrap must be positive')
    predictions = pd.read_parquet(ROOT / 'data/predictions/literature_trees.parquet')
    apps = pd.read_parquet(ROOT / 'data/processed/applications.parquet')
    joined = predictions.merge(apps[['application_number','field','block','split','y102','y103']],
                               on=['application_number','block'], validate='many_to_one')
    assert len(joined) == len(predictions) and joined['split'].eq('test').all()
    assert joined['field'].isin(['A61K','G06F','H01L']).all()
    rows = []
    for (block, target, field), group in joined.groupby(['block','target','field'], sort=True):
        assert group.application_number.is_unique and group.label.eq(group[target]).all()
        y = group.label.to_numpy()
        scores = [group[name].to_numpy() for name in ['basic','literature']]
        aucs = [roc_auc_score(y, score) for score in scores]
        rng = np.random.default_rng(0)
        samples = []
        for _ in range(args.bootstrap):
            idx = rng.integers(0, len(y), len(y))
            if np.unique(y[idx]).size == 2:
                samples.append([roc_auc_score(y[idx], score[idx]) for score in scores])
        samples = np.asarray(samples)
        low, high = np.percentile(samples, [2.5,97.5], axis=0)
        dl, dh = np.percentile(samples[:,1]-samples[:,0],[2.5,97.5])
        rows.append(dict(block=block,target=target,field=field,n_test=len(y),
            n_positive=int(y.sum()),basic_auc=aucs[0],literature_auc=aucs[1],
            basic_ci_low=low[0],basic_ci_high=high[0],literature_ci_low=low[1],
            literature_ci_high=high[1],auc_delta=aucs[1]-aucs[0],delta_ci_low=dl,
            delta_ci_high=dh,bootstrap=args.bootstrap))
        print(f'{block} {target} {field}: {aucs[0]:.4f} -> {aucs[1]:.4f}, '
              f'delta {aucs[1]-aucs[0]:+.4f} [{dl:+.4f}, {dh:+.4f}]',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results/results_literature_trees_by_field.csv', index=False)


if __name__ == '__main__':
    main()
