#!/usr/bin/env python3
"""Draw stage 2 charts from results/*.csv and results/confusion_matrices.json only."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "charts")
os.makedirs(C, exist_ok=True)
NAMES = {"vader_lexicon": "VADER lexicon\n(no training)", "logreg_baseline": "LogReg baseline\n(unigram 20k)",
         "logreg_best": "LogReg best\n(bigram 50k)"}

mc = pd.read_csv(os.path.join(R, "model_comparison.csv"))
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(mc))
err = [mc.positive_f1 - mc.pos_f1_ci95_low, mc.pos_f1_ci95_high - mc.positive_f1]
ax.bar(x, mc.accuracy, 0.38, label="Accuracy", color="#4c78a8")
ax.bar(x + 0.4, mc.positive_f1, 0.38, yerr=err, capsize=4, label="Positive-class F1 (95% bootstrap CI)", color="#f58518")
ax.set_xticks(x + 0.2)
ax.set_xticklabels([NAMES[m] for m in mc.model], fontsize=8)
ax.set_ylim(0.5, 0.85)
ax.set_title("Held-out test (5,932 tweets): model comparison")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(C, "model_comparison.png"), dpi=130); plt.close(fig)

cms = json.load(open(os.path.join(R, "confusion_matrices.json")))
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (k, cm) in zip(axes, cms.items()):
    cm = np.array(cm)
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred neg", "pred pos"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true neg", "true pos"])
    ax.set_title(NAMES[k].replace("\n", " "), fontsize=9)
fig.suptitle("Confusion matrices (row-normalised colour, counts shown)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(C, "confusion_matrices.png"), dpi=130); plt.close(fig)

seg = pd.read_csv(os.path.join(R, "error_segments.csv"))
s = seg[seg.segment == "length_bucket"]
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(s.value.astype(str), s.accuracy, color="#54a24b")
for i, (a, n) in enumerate(zip(s.accuracy, s.n)):
    ax.text(i, a + 0.005, f"{a:.1%}\nn={n}", ha="center", fontsize=8)
ax.set_ylim(0.6, 0.92); ax.set_xlabel("Tweet length (words, cleaned)")
ax.set_ylabel("Accuracy"); ax.set_title("Best model accuracy by tweet length")
fig.tight_layout(); fig.savefig(os.path.join(C, "accuracy_by_length.png"), dpi=130); plt.close(fig)

t = pd.read_csv(os.path.join(R, "top_terms.csv"))
t = pd.concat([t[t.direction == "negative"].head(10), t[t.direction == "positive"].head(10)]).iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 5))
ax.barh(t.term, t.coef, color=["#e45756" if c < 0 else "#4c78a8" for c in t.coef])
ax.set_title("Top 10 terms per class (LogReg coefficients, best model)")
ax.set_xlabel("coefficient (negative = pushes to negative)")
fig.tight_layout(); fig.savefig(os.path.join(C, "top_terms.png"), dpi=130); plt.close(fig)
print("ok")
