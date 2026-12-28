# NPS Comment Classifier

Classify thousands of free-text customer comments into topics automatically, and send only the uncertain ones to a human.

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![tests](https://img.shields.io/badge/tests-pytest-green) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

## The problem

Satisfaction surveys (NPS) generate large volumes of open-text comments. Reading and tagging them by hand is slow, inconsistent between reviewers, and does not scale. Pure automation is not the answer either: a model that labels everything will be wrong on vague or ambiguous comments.

## The approach

1. **Text model**: TF-IDF on words (1-2 grams) and on characters (3-5 grams, robust to typos), followed by Logistic Regression.
2. **Confidence routing**: each comment gets a probability. Above the threshold it is labelled automatically; below it, it goes to a manual review queue.
3. **Business metrics, not only accuracy**: the project reports *coverage* (how much manual work is avoided) next to *accuracy of the automated labels*, and shows the trade-off for different thresholds.

## Results

20,000 synthetic comments, 7 topics, 75/25 stratified train/test split (5,000 test comments), threshold = 0.70, seed 42:

| Metric | Value |
|---|---|
| Accuracy if the model labelled everything | 89.1% |
| Comments labelled automatically (manual work avoided) | 85.9% |
| **Accuracy of the automatically labelled comments** | **98.2%** |
| Comments sent to manual review | 703 of 5,000 |

Threshold trade-off (higher threshold = safer labels, more manual review):

| Threshold | Coverage | Automated accuracy |
|---|---|---|
| 0.5 | 92.1% | 95.3% |
| 0.6 | 89.2% | 96.7% |
| **0.7** | **85.9%** | **98.2%** |
| 0.8 | 82.6% | 99.4% |
| 0.9 | 79.8% | 99.8% |

Full per-class report: [`reports/classification_report.txt`](reports/classification_report.txt).

## About the data (read this)

All data is **synthetic**. Comments are generated from templates about a fictional company, with typos, comments that mix two topics, and vague comments ("ok", "tudo bem") labelled at random. That last part is deliberate: it caps the achievable accuracy below 100%, like real survey data.

Because the data is artificial, the numbers above show **how the pipeline behaves**, not how it would perform on a real company's comments. On real data you should expect lower accuracy and should re-tune the threshold on a labelled validation set. The code is the part that carries over.

## Run it

```bash
pip install -e ".[dev]"
nps-classifier                 # generates data, trains, evaluates, writes reports/
nps-classifier --threshold 0.8 # safer labels, more manual review
pytest                         # 7 tests
```

Use the model in your own code:

```python
from nps_classifier.model import CommentClassifier

clf = CommentClassifier(threshold=0.7).fit(train_texts, train_labels)
result = clf.predict(["o atendimento foi muito demorado", "ok"])
result.labels      # ['atendimento', 'revisao_manual']
result.confidence  # model confidence per comment
```

## Project layout

```
src/nps_classifier/
  data.py    synthetic comment generator
  model.py   pipeline, confidence routing, business metrics
  cli.py     train / evaluate / report
tests/       determinism, routing logic, thresholds, vague comments
reports/     metrics.json, threshold trade-off, per-class report
data/        sample.csv (200 rows)
```

## Next steps

- Calibrate probabilities (isotonic / Platt) before choosing the threshold
- Compare with a transformer-based model and with an LLM for the hard cases
- Active learning: use the manual review queue as new labelled data
