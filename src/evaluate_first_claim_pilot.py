"""Compare title/abstract and first-independent-claim embeddings on a matched pilot."""

import argparse
import re

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.metrics import roc_auc_score

from build_claim_features import CANCELLED, CLAIM_MARKER
from build_text_vectors import build_patentsberta
from evaluate import RESULTS, ROOT, SEED
from evaluate_patentsberta import TARGETS, design_matrices, load_cohorts, logistic, measure, write_results
from evaluate_patentsberta_mlp import choose_device, train_network
from tune_patentsberta_mlp import paired_deltas

DEPENDENCY = re.compile(r"\b(?:claims?|cl\.)\s+(?:nos?\.\s*)?\d|\b(?:preceding|previous|foregoing) claims?\b", re.I)
FEATURES = ("title_abstract", "first_independent_claim", "both")
SAMPLE_SIZE = {"train": 8000, "val": 3000, "test": 4000}


def first_independent_claim(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    markers = list(CLAIM_MARKER.finditer(text))
    if not markers or markers[0].start() != 0:
        return None
    expected = 1
    for index, marker in enumerate(markers):
        number, last = int(marker[1]), int(marker[2] or marker[1])
        if number != expected or last < number:
            return None
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        body = text[marker.end():end].strip()
        expected = last + 1
        if CANCELLED.fullmatch(body):
            continue
        if last != number or not any(char.isalpha() for char in body):
            return None
        if not DEPENDENCY.search(body):
            return body
    return None


def prepare_corpus(apps):
    sample = pd.concat([
        frame.sample(n=min(SAMPLE_SIZE[split], len(frame)), random_state=SEED)
        for (_, split), frame in apps.groupby(["block", "split"])
    ]).copy()
    texts = []
    for year in sorted(sample.filing_year.unique()):
        source = ROOT / "data" / "text" / f"text_{year}.parquet"
        data = pd.read_parquet(source, columns=["application_number", "claims"])
        data["application_number"] = data.application_number.astype(str).str.zfill(8)
        texts.append(data.loc[data.application_number.isin(sample.application_number)])
    sample = sample.merge(pd.concat(texts), on="application_number", how="left", validate="one_to_one")
    sample["text"] = sample.pop("claims").map(first_independent_claim)
    coverage = sample.assign(usable=sample.text.notna()).groupby(["block", "split"]).usable.agg(["size", "sum"])
    print(coverage.to_string(), flush=True)
    coverage = coverage.rename(columns={"size": "sampled", "sum": "parsed"}).reset_index()
    write_results(coverage.to_dict("records"), RESULTS / "results_first_claim_pilot_coverage.csv")
    return sample.loc[sample.text.notna()].sort_values("application_number").reset_index(drop=True)


def matrices(fit, hold, base_vectors, claim_vectors, claim_cols, feature):
    if feature == "title_abstract":
        return design_matrices(fit, hold, base_vectors, claim_cols, "controls_claims_embeddings")[:2]
    fit_claim, hold_claim = (frame.assign(vector_row=frame.claim_row) for frame in (fit, hold))
    if feature == "first_independent_claim":
        return design_matrices(fit_claim, hold_claim, claim_vectors, claim_cols, "controls_claims_embeddings")[:2]
    title = design_matrices(fit, hold, base_vectors, claim_cols, "controls_claims_embeddings")[:2]
    claims = design_matrices(fit_claim, hold_claim, claim_vectors, claim_cols, "embeddings")[:2]
    return tuple(np.concatenate(parts, axis=1) for parts in zip(title, claims))


def evaluate(corpus, base_vectors, claim_vectors, claim_cols, device):
    rows, paired = [], []
    for block, cohort in corpus.groupby("block"):
        train, val, test = (cohort.loc[cohort.split.eq(split)] for split in ("train", "val", "test"))
        trainval = pd.concat([train, val])
        ranks = {}
        test_predictions = {}
        for feature in FEATURES:
            print(f"{block}: {feature} logistic", flush=True)
            x_train, x_val = matrices(train, val, base_vectors, claim_vectors, claim_cols, feature)
            x_fit, x_test = matrices(trainval, test, base_vectors, claim_vectors, claim_cols, feature)
            aucs = []
            for target in TARGETS:
                settings = []
                for C in (0.001, 0.01, 0.1):
                    scores = logistic(C).fit(x_train, train[target]).predict_proba(x_val)[:, 1]
                    settings.append((roc_auc_score(val[target], scores), C, scores))
                auc, C, val_scores = max(settings, key=lambda row: row[0])
                aucs.append(auc)
                scores = logistic(C).fit(x_fit, trainval[target]).predict_proba(x_test)[:, 1]
                test_predictions[feature, target] = scores
                rows.append(measure(block, target, feature, train, val, test, val_scores, scores,
                                    model="logistic", C=C))
            ranks[feature] = np.mean(aucs)
            write_results(rows, RESULTS / "results_first_claim_pilot.csv")
        for target in TARGETS:
            reference = test_predictions["title_abstract", target]
            challengers = {name: test_predictions[name, target] for name in FEATURES[1:]}
            for contrast in paired_deltas(test[target], reference, challengers):
                contrast["reference_auc"] = contrast.pop("logistic_auc")
                paired.append(dict(block=block, target=target, **contrast))
            write_results(paired, RESULTS / "results_first_claim_pilot_paired_auc.csv")
        winner = max(ranks, key=ranks.get)
        for feature in dict.fromkeys(("title_abstract", winner)):
            config = dict(widths=(256, 64), dropout=0.45, weight_decay=0.03)
            print(f"{block}: {feature} neural", flush=True)
            x_train, x_val = matrices(train, val, base_vectors, claim_vectors, claim_cols, feature)
            x_fit, x_test = matrices(trainval, test, base_vectors, claim_vectors, claim_cols, feature)
            epochs, val_scores = train_network(x_train, train[list(TARGETS)].to_numpy(),
                                               x_val, val[list(TARGETS)].to_numpy(), device, False, **config)
            _, scores, _ = train_network(x_fit, trainval[list(TARGETS)].to_numpy(), x_test, None,
                                         device, False, fixed_epochs=epochs, **config)
            for i, target in enumerate(TARGETS):
                rows.append(measure(block, target, feature, train, val, test, val_scores[:, i], scores[:, i],
                                    model="neural", epochs=epochs))
            write_results(rows, RESULTS / "results_first_claim_pilot.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    device = choose_device(args.device)
    apps, base_vectors, claim_cols = load_cohorts()
    corpus = prepare_corpus(apps)
    output = ROOT / "data" / "vectors" / "first_claim_pilot"
    output.mkdir(parents=True, exist_ok=True)
    final = output / "patentsberta.npy"
    ids = output / "patentsberta_ids.parquet"
    with FileLock(str(output / ".lock"), timeout=0):
        if not final.is_file() or not ids.is_file():
            build_patentsberta(corpus, output, device.type, 32)
            (output / "patentsberta_partial.npy").replace(final)
            (output / "checkpoint.json").unlink()
    if not pd.read_parquet(ids).application_number.equals(corpus.application_number):
        raise ValueError("Claim vector IDs differ from the sampled applications")
    claim_vectors = np.load(final, mmap_mode="r")
    if claim_vectors.shape != (len(corpus), 768):
        raise ValueError("Claim vector shape differs from the sample")
    corpus["claim_row"] = np.arange(len(corpus))
    evaluate(corpus, base_vectors, claim_vectors, claim_cols, device)


if __name__ == "__main__":
    main()
