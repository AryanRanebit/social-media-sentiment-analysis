# Stage 3: calibration and abstention

Stage 2 measured how often the fixed models are right. This stage asks two
follow-up questions on the same held-out test split (5,932 tweets, scored
once, never used for tuning):

1. When the model says it is 90% sure, is it right 90% of the time?
2. If we only answer the tweets it is sure about, how much accuracy does that
   buy, and how many tweets do we give up?

Reproduce: `python3 scripts/stage3_calibration.py && python3 scripts/stage3_charts.py`.

"Confidence" below is max(p, 1 - p): how sure the binary prediction is,
whichever side it lands on.

## Summary (results/calibration_summary.csv)

| Model | ECE | Brier | Mean confidence |
|---|---|---|---|
| LogReg baseline, unigram 20k | 0.044 | 0.160 | 0.727 |
| LogReg best, bigram 50k | 0.065 | 0.158 | 0.715 |

ECE (expected calibration error) is the n-weighted gap between predicted and
observed positive rates across 10 equal-width probability bins. Brier is the
mean squared error of the probability itself. Lower is better for both.

The better classifier is the worse-calibrated one. It gains 1.1 accuracy points
and a marginally better Brier score, but its probabilities sit further from the
truth: ECE 0.065 against 0.044 for the simpler baseline. If the probabilities
are going to be read as probabilities (ranking, thresholds, expected costs),
that difference matters more than the accuracy gap.

## Reliability table (results/calibration_bins.csv, best model)

| Predicted bin | n | Mean predicted | Observed positive |
|---|---|---|---|
| 0.0-0.1 | 328 | 0.062 | 0.049 |
| 0.1-0.2 | 550 | 0.153 | 0.113 |
| 0.2-0.3 | 727 | 0.251 | 0.147 |
| 0.3-0.4 | 662 | 0.350 | 0.281 |
| 0.4-0.5 | 705 | 0.450 | 0.397 |
| 0.5-0.6 | 745 | 0.551 | 0.584 |
| 0.6-0.7 | 723 | 0.652 | 0.732 |
| 0.7-0.8 | 670 | 0.747 | 0.827 |
| 0.8-0.9 | 560 | 0.849 | 0.946 |
| 0.9-1.0 | 262 | 0.938 | 0.989 |

The pattern is the same for the baseline and is worth reading carefully:

- In the low bins the model over-states positive. When it says 25% positive,
  about 15% are. It is not "sure negative" as often as its numbers claim.
- In the high bins it under-states positive. When it says 94% positive, about
  99% are.
- Confidence is compressed toward 0.5. That is the usual shape for
  L2-regularised logistic regression: the probabilities are usable for
  ordering, not literal odds.

The practical consequence is good news: the model's confident answers are
better than advertised, and its errors sit in the middle where it is unsure.

## Abstention (results/abstention.csv, best model)

| Confidence threshold | Tweets answered | Coverage | Accuracy on answered | Errors avoided |
|---|---|---|---|---|
| 0.50 | 5,932 | 100.0% | 78.0% | 0 |
| 0.60 | 4,482 | 75.6% | 84.1% | 590 |
| 0.70 | 3,097 | 52.2% | 89.2% | 970 |
| 0.80 | 1,700 | 28.7% | 93.5% | 1,193 |
| 0.90 | 590 | 10.0% | 96.8% | 1,285 |
| 0.95 | 179 | 3.0% | 97.2% | 1,299 |

At 0.60 the model answers three tweets in four and is right 84% of the time.
At 0.80 it answers under a third and is right 93.5%. For a triage use case
(flag what needs a human) the 0.60 row is the useful one: a quarter of the
volume is passed on, and the error count falls from 1,304 to 714.

The baseline behaves similarly and holds more tweets at high confidence
(382 vs 262 in the top bin), which is why its mean confidence is higher.

Chart: `docs/charts/calibration.png` (reliability diagram plus the
accuracy/coverage curve).

## Why there is no time-trend chart here

The README's earlier next-step list included trend visualisations over time.
Checking the data before building one:

- The dataset covers 6 Apr to 25 Jun 2009, 48 days with any tweets.
- It holds exactly 800,000 negative and 800,000 positive tweets.
- The positive class stops on 16 Jun; negatives run to 25 Jun.

So the collection was capped per class, and the last nine days are 100%
negative by construction. Any "sentiment share over time" or "volume over
time" chart from this data would describe the sampling, not Twitter. That is
why stage 3 is calibration instead, and why the trend idea is dropped rather
than shipped.

Reproduce the check: `python3 -c "import sys; sys.path.insert(0,'src'); import data; d=data.load_dates(); print(d.min(), d.max(), d.dt.date.nunique())"`.
It is also asserted in `tests/test_stage3.py` when the dataset is present.

## Limitations

- Test split only, single split, single seed. The numbers are descriptive.
- Labels are emoticon-derived, so part of the miscalibration is label noise,
  not model shape.
- Two classes only; there is no neutral band, so "confidence" here cannot
  express "this tweet is neither".
- The abstention table assumes a use case where declining to answer is
  acceptable. It is not a recommendation for any particular product.
- ECE depends on binning. Ten equal-width bins on 5,932 tweets leave small
  bins at the extremes (262 and 328 rows), so per-bin rates carry sampling
  noise of a few points.
