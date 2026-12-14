"""
scripts/evaluate_matching_methods.py
----------------------------
Compares fuzzy-ratio feature sets and transcript preprocessings for the matching
classifier, on the same labeled pairs as scripts/train_matching_model.py
(YouTube-only + YouTube x TikTok annotation files).

For each preprocessing variant of the full grid (every combination of the 4
preprocessing flags x every cut length: 16 x 6 = 96 variants), computes the
partial / token-sort / token-set ratios of every labeled pair, then runs a 5-fold
cross-validation of a logistic regression for each feature set (FEATURE_SETS): the
threshold maximizing F1 on the training folds (as for the final model), then the
test fold's metrics at that threshold. All variants use the same pairs and folds.

Outputs (data/pairs_of_transcripts/evaluation/):
  - features_{variant}.csv          ratios per labeled pair; reused on later runs
                                    (the no-cut variants take long), --recompute to redo them
  - matching_evaluation_folds.csv   one row per variant x feature set x fold: sizes, threshold,
                                    accuracy, precision, recall, f1, tp/fp/tn/fn of the test fold;
                                    shown by notebooks/02_matching_preprocessing_evaluation.ipynb

Usage: python -m scripts.evaluate_matching_methods [--recompute]
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)

if os.path.isdir("../data/"):
    os.chdir("../")

from src.transcript_matching import add_distances
from scripts.train_matching_model import (YT_ANNOTATION_FILES, YT_TT_ANNOTATION_FILES,
                                          load_all_transcripts, prepare_labeled_pairs)

OUTPUT_DIR = "data/pairs_of_transcripts/evaluation"
FOLDS_REPORT = "matching_evaluation_folds.csv"
N_FOLDS = 5
MIN_TRANSCRIPT_LENGTH = 100

PREPROCESSING_FLAGS = ["strip_accents", "lowercase", "remove_brackets", "remove_openers"]
CUTS = [0, 2000, 5000, 10000, 15000, 20000]  # 0 = full transcripts


def variant_name(flags: tuple, cut: int) -> str:
    return f"{'-'.join(flags) or 'none'}_cut{cut}"


# full grid: every combination of preprocessing flags x every cut length (16 x 6 = 96 variants)
VARIANTS = {
    variant_name(flags, cut): {**{f: int(f in flags) for f in PREPROCESSING_FLAGS}, "cut_transcripts": cut}
    for n in range(len(PREPROCESSING_FLAGS) + 1)
    for flags in itertools.combinations(PREPROCESSING_FLAGS, n)
    for cut in CUTS
}

FEATURE_SETS = {
    "partial": ["partial"],
    "sort": ["sort"],
    "set": ["set"],
    "partial sort": ["partial", "sort"],
    "partial set": ["partial", "set"],
    "sort set": ["sort", "set"],
    "partial sort set": ["partial", "sort", "set"],
}


def feature_columns(ratios: list, cut: int) -> list:
    """With a cut, each ratio comes twice: cut transcript 1 vs full 2, and full 1 vs cut 2."""
    suffixes = ["_cut_t1", "_cut_t2"] if cut else [""]
    return [f"{r}ratio{s}" for r in ratios for s in suffixes]


def load_labeled_pairs() -> pd.DataFrame:
    transcripts = load_all_transcripts()
    pairs = pd.concat([prepare_labeled_pairs(pd.read_excel(f, index_col=0), transcripts)
                       for f in YT_ANNOTATION_FILES + YT_TT_ANNOTATION_FILES]).reset_index(drop=True)
    long_enough = ((pairs.transcript1.str.len() > MIN_TRANSCRIPT_LENGTH)
                   & (pairs.transcript2.str.len() > MIN_TRANSCRIPT_LENGTH))
    pairs = pairs[long_enough].reset_index(drop=True)
    print(f"{len(pairs)} labeled pairs ({pairs.label_binary.sum()} matching)")
    return pairs[["videoId1", "videoId2", "transcript1", "transcript2", "label_binary"]]


def compute_features(pairs: pd.DataFrame, name: str, recompute: bool) -> pd.DataFrame:
    path = f"{OUTPUT_DIR}/features_{name}.csv"
    if os.path.isfile(path) and not recompute:
        return pd.read_csv(path, dtype={"videoId1": str, "videoId2": str})
    print(f"computing ratios for variant '{name}'")
    features, _ = add_distances(pairs.copy(), VARIANTS[name], preprocessing_summary="", keep_all_columns=True)
    features.columns = [c.replace("fw.", "") for c in features.columns]
    ratio_cols = [c for c in features.columns if "ratio" in c]
    features = features[["videoId1", "videoId2", "label_binary"] + ratio_cols]
    features.to_csv(path, index=False)
    return features


def cross_validate(features: pd.DataFrame, columns: list, folds: list) -> list:
    """One report per fold: threshold maximizing F1 on the training folds, then the
    confusion counts and metrics of the test fold at that threshold.
    folds: (train_idx, test_idx) pairs, e.g. from StratifiedKFold.split."""
    cv_report = []
    for i, (train_idx, test_idx) in enumerate(folds):
        X_train, y_train = features.loc[train_idx, columns], features.loc[train_idx, "label_binary"]
        X_test, y_test = features.loc[test_idx, columns], features.loc[test_idx, "label_binary"]

        model = LogisticRegression().fit(X_train, y_train)
        prec, rec, thr = precision_recall_curve(y_train, model.predict_proba(X_train)[:, 1])
        f1 = 2 * prec * rec / (prec + rec)
        best_thr = np.mean([thr[np.argmax(f1)], thr[np.argmax(f1) - 1]])

        y_pred = (model.predict_proba(X_test)[:, 1] >= best_thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        cv_report.append({
            "fold": i,
            "n_train": len(train_idx), "n_test": len(test_idx), "n_test_matches": int(y_test.sum()),
            "best_thr": best_thr,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        })
    return cv_report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recompute", action="store_true", help="recompute the ratios of every variant")
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pairs = load_labeled_pairs()
    # folds stratified on the label (same share of matches in each fold), shared by all variants
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
    folds = list(splitter.split(pairs, pairs["label_binary"]))

    fold_rows = []
    for name, preprocessing in VARIANTS.items():
        features = compute_features(pairs, name, args.recompute)
        for feature_set, ratios in FEATURE_SETS.items():
            cv_report = cross_validate(features, feature_columns(ratios, preprocessing["cut_transcripts"]), folds)
            fold_rows += [{"variant": name, "feature_set": feature_set, **preprocessing,
                           "n_pairs": len(features), **fold} for fold in cv_report]
        print(f"{name}: done")

    folds_report = pd.DataFrame(fold_rows)
    folds_report.to_csv(f"{OUTPUT_DIR}/{FOLDS_REPORT}", index=False)

    summary = (folds_report.groupby(["variant", "feature_set"])[["accuracy", "precision", "recall", "f1"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    print("\n10 best configurations (mean over the folds):")
    print(summary.sort_values("accuracy_mean", ascending=False).head(10).round(3).to_string())


if __name__ == "__main__":
    main()