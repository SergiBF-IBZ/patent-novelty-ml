"""Matched Qwen scoring, independent of dashboards and Slurm."""

import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

MODES = ("query_only", "filing_context", "applicant_diagnostic")

BLOCKS = ("pre", "post")

def prediction_files(root):
    groups = {}
    for mode in MODES:
        frames = []
        for path in sorted((root / "results").glob(f"{mode}-*.csv")):
            content = path.read_bytes()
            if not content.endswith(b"\n"):
                content = content.rsplit(b"\n", 1)[0]
            if b"\n" in content:
                frames.append(pd.read_csv(BytesIO(content), dtype={"application_number": str}))
        if frames:
            groups[mode] = pd.concat(frames, ignore_index=True).drop_duplicates("application_number", keep="last")
    return groups

def threshold(y, scores):
    cuts = np.arange(101) / 100
    yes = np.sort(scores[np.asarray(y) == 1])
    no = np.sort(scores[np.asarray(y) == 0])
    fn, tn = np.searchsorted(yes, cuts), np.searchsorted(no, cuts)
    tp, fp = len(yes) - fn, len(no) - tn
    with np.errstate(divide="ignore", invalid="ignore"):
        macro = 0.5 * (np.nan_to_num(2 * tp / (2 * tp + fp + fn)) +
                       np.nan_to_num(2 * tn / (2 * tn + fp + fn)))
    tied = np.flatnonzero(macro == macro.max())
    return cuts[tied[np.argmin(np.abs(cuts[tied] - 0.5))]]

def compare(labels, q, b):
    return (float(roc_auc_score(labels, q)), float(roc_auc_score(labels, b)))

def paired_interval(labels, scores, base):
    labels = np.asarray(labels)
    rng = np.random.default_rng(0)
    values = []
    for _ in range(400):
        idx = rng.integers(len(labels), size=len(labels))
        y = labels[idx]
        if len(np.unique(y)) == 2:
            a, b = compare(y, scores[idx], base[idx])
            values.append(a - b)
    return np.quantile(values, [0.025, 0.975]).tolist()

def read_report(root, confidence=False):
    path = root / "queries.parquet"
    if not path.is_file():
        return [], [], None, []
    labels = pd.read_parquet(path, columns=["application_number", "block", "split", "y102", "y103", "applicant_ids"])
    labels["has_applicant"] = labels.pop("applicant_ids").map(len).gt(0)
    baseline_path = root / "baseline.parquet"
    baseline = pd.read_parquet(baseline_path).rename(columns={"p102": "baseline102", "p103": "baseline103"})[
        ["application_number", "baseline102", "baseline103"]
    ] if baseline_path.is_file() else None
    progress, metrics = [], []
    results = prediction_files(root)
    for mode in MODES:
        for block in BLOCKS:
            available = labels.loc[labels.block.eq(block)]
            if mode == "applicant_diagnostic":
                available = available.loc[available.has_applicant]
            test_total = int(available.split.eq("test").sum())
            val_total = int(available.split.eq("val").sum())
            current = results.get(mode)
            if current is not None:
                current = current.loc[current.block.eq(block)]
            count = int(current.split.eq("test").sum()) if current is not None else 0
            val_count = int(current.split.eq("val").sum()) if current is not None else 0
            done = bool(count == test_total and val_count == val_total and test_total > 0)
            progress.append(dict(mode=mode, block=block, done=count, total=test_total, val_done=val_count,
                                 val_total=val_total, complete=done))
            if baseline is None or count < 30:
                continue
            subset = current.merge(available[["application_number", "y102", "y103"]],
                                   on="application_number", validate="one_to_one").merge(
                baseline, on="application_number", validate="one_to_one")
            val = subset.loc[subset.split.eq("val")]
            test = subset.loc[subset.split.eq("test")]
            for target in ("102", "103"):
                label, q, b = "y" + target, "p" + target, "baseline" + target
                if test[label].nunique() < 2:
                    continue
                a, reference = compare(test[label], test[q], test[b])
                item = dict(mode=mode, block=block, target=target, n=len(test), auc=a,
                            baseline_auc=reference, delta_auc=a-reference, complete=done,
                            prompt_tokens=float(test.tokens.mean()),
                            excerpts=float(test.excerpted.mean()),
                            identifier_coverage=float(test.ids_in_prompt.sum() / max(test.identified.sum(), 1)))
                if len(val) >= 100 and val[label].nunique() == 2:
                    q_cut, b_cut = [threshold(val[label], val[score].to_numpy()) for score in (q, b)]
                    item["macro_f1"] = float(f1_score(test[label], test[q] >= q_cut, average="macro", zero_division=0))
                    item["baseline_macro_f1"] = float(f1_score(test[label], test[b] >= b_cut, average="macro", zero_division=0))
                if confidence and done:
                    item["ci_low"], item["ci_high"] = paired_interval(test[label], test[q].to_numpy(), test[b].to_numpy())
                metrics.append(item)
    context = root / "context_queries.parquet"
    coverage, effects = None, []
    if context.is_file():
        attrs = pd.read_parquet(context, columns=["application_number", "inline_ids", "applicant_ids", "retrieved_rows"])
        coverage = {key: int(attrs[key].map(len).gt(0).sum())
                    for key in ("inline_ids", "applicant_ids", "retrieved_rows")}
        coverage["queries"] = len(attrs)
        if "query_only" in results and "filing_context" in results:
            key = ["application_number", "p102", "p103"]
            with_context = results["filing_context"].loc[results["filing_context"].split.eq("test"), key]
            no_context = results["query_only"].loc[results["query_only"].split.eq("test"), key]
            comparison = with_context.merge(no_context, on="application_number", suffixes=("_with", "_without"))
            comparison = comparison.merge(labels[["application_number", "block", "y102", "y103"]],
                                          on="application_number", validate="one_to_one")
            explicitly_cited = set(attrs.loc[attrs.inline_ids.map(len).gt(0), "application_number"])
            for cohort, frame in comparison.groupby("block"):
                pairs = [("all", frame), ("explicit", frame.loc[frame.application_number.isin(explicitly_cited)])]
                for scope, test in pairs:
                    if len(test) < 25:
                        continue
                    for target in ("102", "103"):
                        y = test[f"y{target}"]
                        if y.nunique() == 2:
                            a, b = compare(y, test[f"p{target}_with"], test[f"p{target}_without"])
                            effects.append(dict(block=cohort, scope=scope, target=target, n=len(test),
                                                with_context=a, query_only=b, delta_auc=a-b))
    return progress, metrics, coverage, effects

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--confidence', action='store_true')
    args = parser.parse_args()
    progress, metrics, coverage, effects = read_report(args.directory, args.confidence)
    pd.DataFrame(metrics).to_csv(args.directory / 'final_metrics.csv', index=False)
    pd.DataFrame(effects).to_csv(args.directory / 'context_effects.csv', index=False)
    print(pd.DataFrame(progress).to_string(index=False))

if __name__ == '__main__':
    main()
