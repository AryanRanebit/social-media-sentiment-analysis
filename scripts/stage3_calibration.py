#!/usr/bin/env python3
"""Stage 3: calibration and abstention on the held-out test split.

Stage 2 asked how accurate the fixed models are. This stage asks a different
question: when the model says it is 90% sure, is it right 90% of the time, and
can a confidence threshold buy accuracy by answering fewer tweets?

No model is tuned here. Configs come from autoresearch/candidate.py (best kept
on validation) and the untouched baseline. Outputs go to results/ .
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "autoresearch"))
import calibration
import data
import models
from candidate import CFG

OUT = os.path.join(ROOT, "results")
BASELINE = dict(CFG, model="logreg", max_features=20000, ngram_max=1,
                min_df=1, sublinear_tf=False, C=1.0)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def main():
    os.makedirs(OUT, exist_ok=True)
    (X_tr, y_tr), _, (X_te, y_te) = data.load_split()
    y_te = np.asarray(y_te)

    bin_rows, summary_rows, abst_rows = [], [], []
    for name, cfg in [("logreg_baseline", BASELINE), ("logreg_best", CFG)]:
        pipe = models.build_pipeline(cfg)
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        rows = calibration.reliability_bins(y_te, p, n_bins=10)
        for r in rows:
            bin_rows.append(dict(model=name, **r))
        summary_rows.append(
            dict(
                model=name,
                n_test=len(y_te),
                ece=round(calibration.ece(rows), 4),
                brier=round(calibration.brier(y_te, p), 4),
                mean_confidence=round(float(np.maximum(p, 1 - p).mean()), 4),
            )
        )
        for r in calibration.abstention_table(y_te, p, THRESHOLDS):
            abst_rows.append(dict(model=name, **r))

    pd.DataFrame(bin_rows).to_csv(os.path.join(OUT, "calibration_bins.csv"), index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUT, "calibration_summary.csv"), index=False)
    abst = pd.DataFrame(abst_rows)
    abst.to_csv(os.path.join(OUT, "abstention.csv"), index=False)

    print(summary.to_string(index=False))
    print()
    print(abst[abst.model == "logreg_best"].to_string(index=False))
    print()
    print(pd.DataFrame(bin_rows).query("model == 'logreg_best'").to_string(index=False))


if __name__ == "__main__":
    main()
