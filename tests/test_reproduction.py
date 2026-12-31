"""Do the published numbers still come out of the code?

Every other test in this repo checks a table against itself or against the raw
split. None of them re-fits the models, so the headline claim - test F1 0.7797
for the kept config, 0.7700 for the baseline, selected on validation - was
never actually re-measured after it was written down.

These tests fit both models from scratch and compare against
results/model_comparison.csv and the README. They need the 40k subsample, so
they skip when `python scripts/fetch_data.py` has not been run.

Runtime is about a minute on a laptop; the fits are the same ones
scripts/stage2_evaluate.py runs.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "autoresearch"))

RAW = os.path.join(ROOT, "data", "training.1600000.processed.noemoticon.csv")
RESULTS = os.path.join(ROOT, "results")

pytestmark = pytest.mark.skipif(
    not os.path.exists(RAW),
    reason="run scripts/fetch_data.py first (needs the 40k subsample)",
)

BASELINE = dict(
    model="logreg", max_features=20000, ngram_max=1, min_df=1,
    sublinear_tf=False, C=1.0,
)


@pytest.fixture(scope="module")
def fitted():
    """Train the baseline and the kept config once for the whole module."""
    import data
    import models
    from candidate import CFG

    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = data.load_split()
    out = {}
    for name, cfg in [("logreg_baseline", BASELINE), ("logreg_best", CFG)]:
        pipe = models.build_pipeline(cfg)
        pipe.fit(X_tr, y_tr)
        out[name] = {
            "val_pred": pipe.predict(X_val),
            "test_pred": pipe.predict(X_te),
            "y_val": np.asarray(y_val),
            "y_te": np.asarray(y_te),
        }
    return out


def f1(y, pred):
    from sklearn.metrics import f1_score
    return f1_score(y, pred)


def test_published_test_scores_are_reproducible(fitted):
    from sklearn.metrics import accuracy_score

    published = pd.read_csv(os.path.join(RESULTS, "model_comparison.csv")).set_index("model")
    for name, run in fitted.items():
        assert accuracy_score(run["y_te"], run["test_pred"]) == pytest.approx(
            published.loc[name, "accuracy"], abs=1e-3
        ), name
        assert f1(run["y_te"], run["test_pred"]) == pytest.approx(
            published.loc[name, "positive_f1"], abs=1e-3
        ), name


def test_readme_test_numbers_match_a_fresh_run(fitted):
    """README: 'Held-out test (run once, after tuning): baseline 0.7700, best kept 0.7797'."""
    baseline = f1(fitted["logreg_baseline"]["y_te"], fitted["logreg_baseline"]["test_pred"])
    best = f1(fitted["logreg_best"]["y_te"], fitted["logreg_best"]["test_pred"])
    assert round(baseline, 4) == pytest.approx(0.7700, abs=1e-3)
    assert round(best, 4) == pytest.approx(0.7797, abs=1e-3)


def test_selection_rule_still_holds_on_validation(fitted):
    """The runner keeps a config only if validation F1 improves by 0.002."""
    baseline = f1(fitted["logreg_baseline"]["y_val"], fitted["logreg_baseline"]["val_pred"])
    best = f1(fitted["logreg_best"]["y_val"], fitted["logreg_best"]["val_pred"])
    assert best >= baseline + 0.002, (
        f"kept config {best:.4f} no longer clears the baseline {baseline:.4f} by 0.002"
    )


def test_test_split_size_matches_the_published_table(fitted):
    published = pd.read_csv(os.path.join(RESULTS, "model_comparison.csv")).set_index("model")
    assert len(fitted["logreg_best"]["y_te"]) == int(published.loc["logreg_best", "n_test"])


def test_reproduction_test_is_not_vacuous(fitted):
    """Guard against the assertions above passing on any numbers at all."""
    published = pd.read_csv(os.path.join(RESULTS, "model_comparison.csv")).set_index("model")
    baseline = f1(fitted["logreg_baseline"]["y_te"], fitted["logreg_baseline"]["test_pred"])
    assert baseline != pytest.approx(published.loc["vader_lexicon", "positive_f1"], abs=1e-3)
