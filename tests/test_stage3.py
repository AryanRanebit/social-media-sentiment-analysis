"""Stage 3 checks.

Two groups:
- helper tests on toy arrays (always run, no dataset or model needed)
- result-file tests that recompute numbers from results/*.csv and skip when the
  stage 3 outputs have not been generated yet
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))

import calibration  # noqa: E402


# --- helpers -----------------------------------------------------------------
def test_bins_cover_every_row_once():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([0.05, 0.95, 0.35, 0.65, 0.55, 0.15])
    rows = calibration.reliability_bins(y, p, n_bins=10)
    assert len(rows) == 10
    assert sum(r["n"] for r in rows) == len(y)


def test_bin_rates_are_correct():
    # two tweets land in the 0.9-1.0 bin: one positive, one negative
    rows = calibration.reliability_bins([1, 0], [0.95, 0.92], n_bins=10)
    top = rows[-1]
    assert top["n"] == 2
    assert top["mean_predicted"] == pytest.approx(0.935)
    assert top["observed_positive"] == pytest.approx(0.5)


def test_empty_bins_stay_empty():
    rows = calibration.reliability_bins([1, 1], [0.01, 0.02], n_bins=10)
    assert rows[5]["n"] == 0
    assert np.isnan(rows[5]["mean_predicted"])


def test_ece_zero_when_calibrated():
    # predicted 0.5 on a coin-flip half, and 1.0 on always-positive
    y = np.array([1, 0, 1, 1])
    p = np.array([0.5, 0.5, 1.0, 1.0])
    rows = calibration.reliability_bins(y, p, n_bins=10)
    assert calibration.ece(rows) == pytest.approx(0.0, abs=1e-9)


def test_ece_matches_manual_weighting():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.8, 0.8, 0.8, 0.8])
    rows = calibration.reliability_bins(y, p, n_bins=10)
    assert calibration.ece(rows) == pytest.approx(0.3)  # |0.5 - 0.8|


def test_ece_rejects_empty_table():
    with pytest.raises(ValueError):
        calibration.ece([{"n": 0, "mean_predicted": float("nan"), "observed_positive": float("nan")}])


def test_brier_known_values():
    assert calibration.brier([1, 1], [1.0, 1.0]) == pytest.approx(0.0)
    assert calibration.brier([1, 0], [0.5, 0.5]) == pytest.approx(0.25)


def test_abstention_keeps_everything_at_half():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.4, 0.6])
    row = calibration.abstention_table(y, p, thresholds=(0.5,))[0]
    assert row["n_answered"] == 4
    assert row["coverage"] == pytest.approx(1.0)
    assert row["accuracy_answered"] == pytest.approx(1.0)


def test_abstention_drops_low_confidence_and_counts_errors():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.45, 0.6])  # the 0.45 tweet is a confident-enough miss at 0.5? no: conf .55
    rows = calibration.abstention_table(y, p, thresholds=(0.5, 0.7, 0.85))
    assert [r["coverage"] for r in rows] == pytest.approx([1.0, 0.5, 0.5])
    assert rows[0]["errors_answered"] == 0
    assert rows[2]["errors_avoided"] == 0


# --- result files ------------------------------------------------------------
needs_results = pytest.mark.skipif(
    not os.path.exists(os.path.join(R, "abstention.csv")),
    reason="stage 3 outputs not generated (run scripts/stage3_calibration.py)",
)


@needs_results
def test_summary_ece_matches_bin_table():
    bins = pd.read_csv(os.path.join(R, "calibration_bins.csv"))
    summary = pd.read_csv(os.path.join(R, "calibration_summary.csv")).set_index("model")
    for model in summary.index:
        rows = bins[bins.model == model].to_dict("records")
        assert calibration.ece(rows) == pytest.approx(summary.loc[model, "ece"], abs=1e-4)


@needs_results
def test_bins_cover_the_test_split():
    bins = pd.read_csv(os.path.join(R, "calibration_bins.csv"))
    summary = pd.read_csv(os.path.join(R, "calibration_summary.csv")).set_index("model")
    for model in summary.index:
        assert bins[bins.model == model].n.sum() == summary.loc[model, "n_test"]


@needs_results
def test_abstention_is_monotone_and_starts_from_the_full_split():
    abst = pd.read_csv(os.path.join(R, "abstention.csv"))
    for model, g in abst.groupby("model"):
        g = g.sort_values("threshold")
        assert g.coverage.is_monotonic_decreasing, model
        assert g.errors_avoided.is_monotonic_increasing, model
        assert g.coverage.iloc[0] == pytest.approx(1.0)
        assert g.errors_avoided.iloc[0] == 0


@needs_results
def test_abstention_at_half_matches_reported_accuracy():
    abst = pd.read_csv(os.path.join(R, "abstention.csv"))
    mc = pd.read_csv(os.path.join(R, "model_comparison.csv")).set_index("model")
    for model, g in abst.groupby("model"):
        base = g[g.threshold == 0.5].iloc[0]
        assert base.accuracy_answered == pytest.approx(mc.loc[model, "accuracy"], abs=1e-3)


# --- dataset window (needs the downloaded dataset) ---------------------------
needs_dataset = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "data", "training.1600000.processed.noemoticon.csv")),
    reason="dataset not downloaded (run scripts/fetch_data.py)",
)


@needs_dataset
def test_dataset_window_matches_documented_dates():
    import data  # imported here so the helper tests above run without the data

    d = data.load_dates()
    assert str(d.min().date()) == "2009-04-06"
    assert str(d.max().date()) == "2009-06-25"
    assert d.dt.date.nunique() == 48


@needs_dataset
def test_classes_are_capped_so_time_trends_are_not_valid():
    """Both classes hold exactly 800k tweets and the positive class stops
    earlier, so per-day volume and sentiment share reflect collection caps,
    not Twitter. This is why stage 3 is calibration, not a time trend."""
    import data

    raw = pd.read_csv(data.RAW_CSV, header=None, usecols=[0], names=["label"], encoding="latin-1")
    assert (raw.label == 0).sum() == 800_000
    assert (raw.label == 4).sum() == 800_000
    d = data.load_dates()
    assert str(d[raw.label == 4].max().date()) == "2009-06-16"
    assert str(d[raw.label == 0].max().date()) == "2009-06-25"
