"""Text classifier with confidence-based routing (auto-label vs. manual review)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

MANUAL_REVIEW = "revisao_manual"


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")),
            # character n-grams make the model robust to typos
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        ]
    )
    return Pipeline([("features", features), ("clf", LogisticRegression(max_iter=1000, C=5.0))])


@dataclass
class RoutingResult:
    labels: np.ndarray  # predicted label, or MANUAL_REVIEW when below threshold
    confidence: np.ndarray
    predicted: np.ndarray  # raw model prediction (before routing)


class CommentClassifier:
    """Predicts a category and routes low-confidence comments to humans."""

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold
        self.pipeline = build_pipeline()

    def fit(self, texts, labels) -> "CommentClassifier":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts) -> RoutingResult:
        proba = self.pipeline.predict_proba(texts)
        idx = proba.argmax(axis=1)
        predicted = self.pipeline.classes_[idx]
        confidence = proba.max(axis=1)
        labels = np.where(confidence >= self.threshold, predicted, MANUAL_REVIEW)
        return RoutingResult(labels=labels, confidence=confidence, predicted=predicted)


def evaluate(y_true, result: RoutingResult) -> dict:
    """Metrics that matter for the business case.

    * model_accuracy: accuracy if every comment were labelled by the model
    * coverage: share of comments labelled automatically (= manual work avoided)
    * automated_accuracy: accuracy on the automatically labelled comments only
    """
    y_true = np.asarray(y_true)
    auto = result.labels != MANUAL_REVIEW
    return {
        "n_comments": int(len(y_true)),
        "model_accuracy": float((result.predicted == y_true).mean()),
        "coverage": float(auto.mean()),
        "automated_accuracy": float((result.predicted[auto] == y_true[auto]).mean()) if auto.any() else float("nan"),
        "sent_to_manual_review": int((~auto).sum()),
    }


def threshold_table(clf: CommentClassifier, texts, y_true, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    rows = []
    original = clf.threshold
    for t in thresholds:
        clf.threshold = t
        m = evaluate(y_true, clf.predict(texts))
        rows.append({"threshold": t, "coverage": m["coverage"], "automated_accuracy": m["automated_accuracy"]})
    clf.threshold = original
    return pd.DataFrame(rows)
