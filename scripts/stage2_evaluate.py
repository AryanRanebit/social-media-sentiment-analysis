#!/usr/bin/env python3
"""Stage 2: descriptive evaluation of FIXED models on the held-out test split.

No model is tuned here. The configs come from autoresearch/candidate.py (best
kept on validation) and the untouched baseline. VADER is used with its default
lexicon and default thresholds, with no fitting. Outputs go to results/ .
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "autoresearch"))
import data
import models
from candidate import CFG
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

OUT = os.path.join(ROOT, "results")
BASELINE = dict(CFG, model="logreg", max_features=20000, ngram_max=1,
                min_df=1, sublinear_tf=False, C=1.0)
NEGATIONS = {"not", "no", "never", "dont", "don't", "cant", "can't", "wont",
             "won't", "isnt", "isn't", "didnt", "didn't", "cannot", "nothing"}
rng = np.random.default_rng(42)


def boot_ci(y, pred, n=1000):
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        vals.append(f1_score(y[s], pred[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    os.makedirs(OUT, exist_ok=True)
    (X_tr, y_tr), _, (X_te, y_te) = data.load_split()
    y_te = np.asarray(y_te)
    preds = {}
    vader = SentimentIntensityAnalyzer()
    # VADER on the same cleaned text; compound >= 0 -> positive (its default
    # neutral band is not used because the labels are binary).
    preds["vader_lexicon"] = np.array(
        [int(vader.polarity_scores(t)["compound"] >= 0) for t in X_te])
    pipes = {}
    for name, cfg in [("logreg_baseline", BASELINE), ("logreg_best", CFG)]:
        p = models.build_pipeline(cfg)
        p.fit(X_tr, y_tr)
        pipes[name] = p
        preds[name] = p.predict(X_te)
    rows = []
    cms = {}
    for name, pred in preds.items():
        pr, rc, f1, _ = precision_recall_fscore_support(y_te, pred, labels=[0, 1])
        lo, hi = boot_ci(y_te, pred)
        cm = confusion_matrix(y_te, pred, labels=[0, 1])
        cms[name] = cm.tolist()
        rows.append(dict(model=name, n_test=len(y_te),
                         accuracy=round(accuracy_score(y_te, pred), 4),
                         macro_f1=round(float(np.mean(f1)), 4),
                         positive_f1=round(float(f1[1]), 4),
                         pos_f1_ci95_low=round(lo, 4), pos_f1_ci95_high=round(hi, 4),
                         neg_precision=round(float(pr[0]), 4), neg_recall=round(float(rc[0]), 4),
                         pos_precision=round(float(pr[1]), 4), pos_recall=round(float(rc[1]), 4)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    json.dump(cms, open(os.path.join(OUT, "confusion_matrices.json"), "w"), indent=1)

    # Error analysis of the best model, by tweet length and by negation words.
    best = preds["logreg_best"]
    df = pd.DataFrame({"text": X_te, "y": y_te, "pred": best})
    df["correct"] = df["y"] == df["pred"]
    df["words"] = df["text"].str.split().str.len()
    df["length_bucket"] = pd.cut(df["words"], [-1, 5, 10, 15, 100],
                                 labels=["0-5", "6-10", "11-15", "16+"])
    df["has_negation"] = df["text"].apply(
        lambda t: any(w in NEGATIONS for w in re.findall(r"[a-z']+", t)))
    df["has_question_or_exclaim"] = df["text"].str.contains(r"[!?]")
    seg = []
    for col in ["length_bucket", "has_negation", "has_question_or_exclaim"]:
        g = df.groupby(col, observed=True)["correct"].agg(["mean", "size"]).reset_index()
        for _, r in g.iterrows():
            seg.append(dict(segment=col, value=str(r[col]), accuracy=round(float(r["mean"]), 4), n=int(r["size"])))
    pd.DataFrame(seg).to_csv(os.path.join(OUT, "error_segments.csv"), index=False)

    # Most influential words (logreg coefficients, best model, train-fit).
    vec = pipes["logreg_best"].named_steps["tfidf"]
    coef = pipes["logreg_best"].named_steps["clf"].coef_[0]
    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(coef)
    top = [dict(direction="negative", term=terms[i], coef=round(float(coef[i]), 3)) for i in order[:20]]
    top += [dict(direction="positive", term=terms[i], coef=round(float(coef[i]), 3)) for i in order[::-1][:20]]
    pd.DataFrame(top).to_csv(os.path.join(OUT, "top_terms.csv"), index=False)

    # Confident mistakes: a sample for manual reading in docs.
    prob = pipes["logreg_best"].predict_proba(X_te)[:, 1]
    df["p_pos"] = prob
    df["conf"] = np.where(df["pred"] == 1, prob, 1 - prob)
    wrong = df[~df["correct"]].sort_values("conf", ascending=False).head(15)
    wrong[["text", "y", "pred", "conf"]].round(3).to_csv(
        os.path.join(OUT, "confident_errors.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(seg).to_string(index=False))
    print(pd.DataFrame(top).head(10).to_string(index=False))
    print(wrong[["text", "y", "pred", "conf"]].round(2).to_string())


if __name__ == "__main__":
    main()
