# Stage 2: evaluation and error analysis

Held-out test split only (5,932 tweets, 50/50 classes within rounding), scored
with the fixed models from stage 1. Nothing here was tuned: the configs come
from `autoresearch/candidate.py` and the untouched baseline, and VADER runs
with its default lexicon, with compound >= 0 mapped to positive.
Reproduce: `python3 scripts/stage2_evaluate.py && python3 scripts/stage2_charts.py`.

## Model comparison (results/model_comparison.csv)

| Model | Accuracy | Positive F1 (95% CI) | Neg recall | Pos recall |
|---|---|---|---|---|
| VADER lexicon, no training | 0.657 | 0.721 (0.711 to 0.732) | 0.425 | 0.890 |
| LogReg baseline, unigram 20k | 0.769 | 0.770 (0.758 to 0.782) | 0.761 | 0.776 |
| LogReg best, bigram 50k | 0.780 | 0.780 (0.767 to 0.790) | 0.780 | 0.780 |

CIs are 1,000-resample bootstraps of the test set (seed 42).

- Training on this data beats the lexicon by about 12 accuracy points. VADER
  labels 57% of true negatives as positive; it is biased toward positive
  because tweets here use slang, sarcasm and dialect its lexicon does not score.
- Best vs baseline: +0.010 accuracy, but the two F1 intervals overlap. I did
  not run a paired test, so this gain should be read as small and not proven.
- The best model is balanced across the classes (78% recall on both).

Charts: `docs/charts/model_comparison.png`, `docs/charts/confusion_matrices.png`.

## Where the best model fails (results/error_segments.csv)

- Length: accuracy falls from 83.9% on tweets of 0-5 words to 72.5% on 16+ words
  (n=980 vs 2,023). Longer tweets mix signals that a bag of n-grams cannot order.
- Negation: tweets containing a negation word (not, no, never, can't ...) are
  74.2% correct vs 79.2% without (n=1,362 vs 4,570). The word list is small and
  hand-written; it is a rough proxy only.
- Punctuation: tweets with ! or ? are scored no differently (78.0% both).

The most confident wrong predictions (results/confident_errors.csv) are mostly
tweets where the label is arguably wrong or the words point the other way, for
example "not bad" labeled positive but predicted negative, or "miss my doggies"
labeled positive. The labels come from emoticons, not human judgment, so part
of the remaining error is label noise, not model failure.

Top terms (docs/charts/top_terms.png): negative side is sad, miss, not, sick,
wish, no; positive side is thanks, love, great, happy, good. Coefficients
describe this dataset and are association, not causal effect.

## Limitations

- Labels are weak (emoticon-derived, 2009 tweets). Test accuracy measures
  agreement with those labels, not true human-judged sentiment.
- 40k-tweet subsample of 1.6M, two classes only. No neutral class.
- Single split, single seed. The test split was used for this descriptive
  report after model choice; no further tuning should follow from it.
- Text is from 2009 and the vocabulary has changed. No claim is made about
  accuracy on current social-media posts.
- Error-segment numbers are descriptive; no significance tests were run.
