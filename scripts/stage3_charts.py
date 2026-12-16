#!/usr/bin/env python3
"""Stage 3 charts, drawn from results/calibration_*.csv and results/abstention.csv."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "charts")
os.makedirs(C, exist_ok=True)

bins = pd.read_csv(os.path.join(R, "calibration_bins.csv"))
summary = pd.read_csv(os.path.join(R, "calibration_summary.csv")).set_index("model")
abst = pd.read_csv(os.path.join(R, "abstention.csv"))

BLUE, ORANGE, GREY = "#4c78a8", "#f58518", "#8a8a8a"
STYLE = {"logreg_baseline": ("LogReg baseline (unigram 20k)", BLUE, "o"),
         "logreg_best": ("LogReg best (bigram 50k)", ORANGE, "s")}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

# --- Panel 1: reliability diagram -------------------------------------------
ax1.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="perfect calibration")
for model, (label, colour, marker) in STYLE.items():
    b = bins[(bins.model == model) & (bins.n > 0)]
    ax1.plot(b.mean_predicted, b.observed_positive, marker=marker, color=colour,
             lw=1.6, ms=5, label=label)
    ax1.fill_between(b.mean_predicted, b.mean_predicted, b.observed_positive,
                     color=colour, alpha=0.08)
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.set_xlabel("predicted P(positive)")
ax1.set_ylabel("observed share positive")
ax1.set_title("Reliability on the held-out test split (10 bins)")
ax1.text(0.03, 0.90,
         f"ECE  baseline {summary.loc['logreg_baseline','ece']:.3f}   "
         f"best {summary.loc['logreg_best','ece']:.3f}\n"
         f"Brier baseline {summary.loc['logreg_baseline','brier']:.3f}   "
         f"best {summary.loc['logreg_best','brier']:.3f}",
         fontsize=8, color="#333333")
ax1.legend(fontsize=8, loc="lower right")

# --- Panel 2: abstention trade-off ------------------------------------------
a = abst[abst.model == "logreg_best"].sort_values("coverage")
ax2.plot(a.coverage * 100, a.accuracy_answered * 100, color=ORANGE, lw=1.8,
         marker="o", ms=5)
for _, r in a.iterrows():
    ax2.annotate(f"{r.threshold:.2f}", (r.coverage * 100, r.accuracy_answered * 100),
                 textcoords="offset points", xytext=(9, 6), fontsize=7.5, color="#333333",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
full = a[a.threshold == 0.5].iloc[0]
ax2.axhline(full.accuracy_answered * 100, ls=":", color=GREY, lw=1)
ax2.text(2, full.accuracy_answered * 100 - 2.4, "answer everything (78.0%)", fontsize=7.5, color=GREY)
ax2.set_xlim(0, 104)
ax2.set_ylim(75, 100)
ax2.set_xlabel("share of tweets answered (%)")
ax2.set_ylabel("accuracy on answered tweets (%)")
ax2.set_title("Accuracy bought by abstaining (labels = confidence threshold)")

fig.tight_layout()
fig.savefig(os.path.join(C, "calibration.png"), dpi=140)
plt.close(fig)
print("wrote docs/charts/calibration.png")
