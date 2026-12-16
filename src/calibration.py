"""Calibration and abstention helpers.

Pure functions on (labels, predicted P(positive)) arrays so they can be tested
without the dataset. "Confidence" here always means max(p, 1 - p): how sure the
binary prediction is, whichever side it lands on.
"""
import numpy as np


def reliability_bins(y, p, n_bins=10):
    """Equal-width bins on predicted P(positive).

    Returns one dict per bin. Empty bins keep n=0 and NaN rates so the table
    still lines up with the bin edges in a chart.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y and p must have the same length")
    if len(p) == 0:
        raise ValueError("no rows to bin")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        rows.append(
            {
                "bin": b,
                "bin_low": round(float(edges[b]), 2),
                "bin_high": round(float(edges[b + 1]), 2),
                "n": n,
                "mean_predicted": round(float(p[m].mean()), 4) if n else float("nan"),
                "observed_positive": round(float(y[m].mean()), 4) if n else float("nan"),
            }
        )
    return rows


def ece(rows):
    """Expected calibration error: n-weighted mean |observed - predicted|."""
    total = sum(r["n"] for r in rows)
    if total == 0:
        raise ValueError("empty bin table")
    gap = sum(
        r["n"] * abs(r["observed_positive"] - r["mean_predicted"])
        for r in rows
        if r["n"]
    )
    return float(gap / total)


def brier(y, p):
    """Brier score: mean squared error of the probability itself."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def abstention_table(y, p, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """Accuracy/coverage as predictions below each confidence level are dropped.

    At a threshold t, only tweets with max(p, 1-p) >= t are answered. A model
    that knows when it is unsure should lose little coverage and gain accuracy.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(float)
    conf = np.maximum(p, 1.0 - p)
    correct = pred == y
    total_errors = int((~correct).sum())
    rows = []
    for t in thresholds:
        keep = conf >= t
        n = int(keep.sum())
        errors_kept = int((~correct[keep]).sum()) if n else 0
        rows.append(
            {
                "threshold": round(float(t), 2),
                "n_answered": n,
                "coverage": round(n / len(y), 4),
                "accuracy_answered": round(float(correct[keep].mean()), 4) if n else float("nan"),
                "errors_answered": errors_kept,
                "errors_avoided": total_errors - errors_kept,
            }
        )
    return rows
