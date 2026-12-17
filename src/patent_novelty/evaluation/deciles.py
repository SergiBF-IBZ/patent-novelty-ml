"""How different are the applications a model rates riskiest from those it rates safest?

AUC is hard to read, so this turns it into rejection rates: rank the test applications by
predicted probability, split them into ten equal groups (deciles), and report the observed
rejection rate in each group. Logistic regression (C = 1) on train + validation, as in #14.

Two models per block and target: controls + claims (what is known at filing) and
controls + claims + examiner strictness (known once the examiner is assigned).

Usage: python run.py deciles
Output: results/results_deciles.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from patent_novelty.evaluation.common import BINARY, CATEGORICAL, RESULTS, load_table, make_model
from patent_novelty.models.tabular.examiner_mlp import TARGETS, add_examiner


def decile_rates(y, p):
    """Observed rejection rate in each decile of predicted probability (1 = lowest risk)."""
    decile = pd.qcut(p.rank(method="first"), 10, labels=range(1, 11))
    return y.groupby(decile, observed=True).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "results_deciles.csv")
    args = parser.parse_args()
    apps, groups = load_table(["claims_basic"], all_rows=False)
    claims = groups["claims_basic"]
    rows = []
    for block in ["pre", "post"]:
        data = apps[apps["block"] == block]
        trval = data[data["split"].isin(["train", "val"])]
        test = data[data["split"] == "test"]
        trval, test = add_examiner(trval, test)
        for t in TARGETS:
            models = {"controls + claims": claims,
                      "controls + claims + examiner": claims + [f"examiner_{t}"]}
            for name, numeric in models.items():
                cols = CATEGORICAL + BINARY + numeric
                model = make_model(numeric, 1.0).fit(trval[cols], trval[t])
                p = pd.Series(model.predict_proba(test[cols])[:, 1], index=test.index)
                for d, rate in decile_rates(test[t], p).items():
                    rows.append({"block": block, "target": t, "model": name, "decile": int(d), "rate": rate})

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(args.output, index=False)
    wide = out.pivot_table(index=["block", "target", "model"], columns="decile", values="rate", sort=False)
    print("Observed rejection rate by decile of predicted risk (1 = safest 10%, 10 = riskiest 10%):")
    print(wide.round(2).to_string())


if __name__ == "__main__":
    main()
