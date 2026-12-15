"""Select MLP parameters on expanding chronological folds, then evaluate once."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate import RESULTS
from evaluate_patentsberta import TARGETS, design_matrices, load_cohorts, measure, split_block, write_results
from evaluate_patentsberta_mlp import choose_device, train_network

FEATURES = "controls_claims_embeddings"
REFERENCE = dict(widths=(256, 64), dropout=0.45, weight_decay=0.03, learning_rate=0.001)
CONFIGS = {
    "reference": REFERENCE,
    "slower": dict(REFERENCE, learning_rate=0.0003),
    "faster": dict(REFERENCE, learning_rate=0.002),
    "lower_dropout": dict(REFERENCE, dropout=0.3),
    "higher_dropout": dict(REFERENCE, dropout=0.6),
    "compact": dict(REFERENCE, widths=(128, 32)),
}


def main():
    apps, vectors, claim_cols = load_cohorts()
    device = choose_device("auto")
    validation, results = [], []
    for block in ("pre", "post"):
        train, official_val, test = split_block(apps, block)
        development = pd.concat([train, official_val])
        final_val_year = official_val.filing_year.min()
        last = {}
        for year in sorted(development.filing_year.unique())[1:]:
            fit = development.loc[development.filing_year.lt(year)]
            val = development.loc[development.filing_year.eq(year)]
            x_fit, x_val, _ = design_matrices(fit, val, vectors, claim_cols, FEATURES)
            y_fit, y_val = (frame[list(TARGETS)].to_numpy() for frame in (fit, val))
            for name, config in CONFIGS.items():
                print(f"{block} validation {year} candidate {name}", flush=True)
                epochs, scores = train_network(x_fit, y_fit, x_val, y_val, device, False, **config)
                aucs = [roc_auc_score(y_val[:, i], scores[:, i]) for i in range(len(TARGETS))]
                validation.append(dict(block=block, year=year, candidate=name, epochs=epochs,
                                       val_y102_auc=aucs[0], val_y103_auc=aucs[1], mean_auc=np.mean(aucs)))
                if year == final_val_year:
                    last[name] = epochs, scores
                write_results(validation, RESULTS / "results_patentsberta_forward_cv_validation.csv")
            del x_fit, x_val
        metrics = pd.DataFrame(validation)
        ranking = metrics.loc[metrics.block.eq(block)].groupby("candidate").mean_auc.mean()
        winner = ranking.idxmax()
        print(f"{block} selected {winner} at mean AUC {ranking[winner]:.4f}", flush=True)

        # Report individual seeds and the three-seed ensemble for the preselected configuration.
        x_fit, x_val, _ = design_matrices(train, official_val, vectors, claim_cols, FEATURES)
        x_dev, x_test, _ = design_matrices(development, test, vectors, claim_cols, FEATURES)
        y_fit, y_val, y_dev = (frame[list(TARGETS)].to_numpy() for frame in (train, official_val, development))
        val_predictions, test_predictions, selected_epochs = [], [], []
        for seed in (0, 1, 2):
            if seed == 0:
                epochs, val_scores = last[winner]
            else:
                epochs, val_scores = train_network(
                    x_fit, y_fit, x_val, y_val, device, False, seed=seed, **CONFIGS[winner],
                )
            _, scores, _ = train_network(
                x_dev, y_dev, x_test, None, device, False, fixed_epochs=epochs, seed=seed, **CONFIGS[winner],
            )
            selected_epochs.append(epochs)
            val_predictions.append(val_scores)
            test_predictions.append(scores)
        comparisons = [(str(i), vp, tp, str(e)) for i, (vp, tp, e) in enumerate(
            zip(val_predictions, test_predictions, selected_epochs)
        )]
        comparisons.append(("mean", np.mean(val_predictions, axis=0), np.mean(test_predictions, axis=0),
                            "/".join(map(str, selected_epochs))))
        for seed, val_scores, scores, epochs in comparisons:
            for i, target in enumerate(TARGETS):
                results.append(measure(block, target, FEATURES, train, official_val, test,
                                       val_scores[:, i], scores[:, i], candidate=winner, seed=seed, epochs=epochs))
            write_results(results, RESULTS / "results_patentsberta_forward_cv.csv")
        del x_fit, x_val, x_dev, x_test


if __name__ == "__main__":
    main()
