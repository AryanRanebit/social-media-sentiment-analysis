"""Stage 2 checks. Result-file tests recompute numbers independently from the
confusion matrices; data tests recompute VADER from the raw split and skip if
the dataset has not been downloaded."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))


def _mc():
    return pd.read_csv(os.path.join(R, "model_comparison.csv")).set_index("model")


def _cms():
    return {k: np.array(v) for k, v in json.load(open(os.path.join(R, "confusion_matrices.json"))).items()}


def test_accuracy_matches_confusion_matrix():
    mc = _mc()
    for k, cm in _cms().items():
        assert abs(cm.trace() / cm.sum() - mc.loc[k, "accuracy"]) < 1e-4


def test_f1_and_recall_match_confusion_matrix():
    mc = _mc()
    for k, cm in _cms().items():
        tn, fp, fn, tp = cm.ravel()
        p, r = tp / (tp + fp), tp / (tp + fn)
        assert abs(2 * p * r / (p + r) - mc.loc[k, "positive_f1"]) < 1e-4
        assert abs(tn / (tn + fp) - mc.loc[k, "neg_recall"]) < 1e-4


def test_same_test_size_everywhere():
    mc = _mc()
    sizes = {int(cm.sum()) for cm in _cms().values()}
    assert sizes == {int(mc["n_test"].iloc[0])}


def test_ci_contains_point_estimate():
    mc = _mc()
    assert ((mc.pos_f1_ci95_low <= mc.positive_f1) & (mc.positive_f1 <= mc.pos_f1_ci95_high)).all()


def test_stage1_numbers_unchanged():
    mc = _mc()
    assert abs(mc.loc["logreg_baseline", "positive_f1"] - 0.7700) < 1e-4
    assert abs(mc.loc["logreg_best", "positive_f1"] - 0.7797) < 1e-4


def test_segments_cover_whole_test_set():
    seg = pd.read_csv(os.path.join(R, "error_segments.csv"))
    n = int(_mc()["n_test"].iloc[0])
    for s, g in seg.groupby("segment"):
        assert g["n"].sum() == n, s


def test_vader_recomputed_from_raw_data():
    if not os.path.exists(os.path.join(ROOT, "data", "cache.pkl")):
        pytest.skip("dataset not downloaded")
    import data
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _, _, (X, y) = data.load_split()
    a = SentimentIntensityAnalyzer()
    pred = np.array([1 if a.polarity_scores(t)["compound"] >= 0 else 0 for t in X])
    assert abs((pred == np.asarray(y)).mean() - _mc().loc["vader_lexicon", "accuracy"]) < 1e-4
