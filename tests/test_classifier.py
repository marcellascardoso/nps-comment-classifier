import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from nps_classifier.data import CATEGORIES, generate
from nps_classifier.model import MANUAL_REVIEW, CommentClassifier, evaluate


@pytest.fixture(scope="module")
def trained():
    df = generate(4000, seed=1)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["comment"], df["category"], test_size=0.25, random_state=1, stratify=df["category"]
    )
    return CommentClassifier(threshold=0.7).fit(X_tr, y_tr), X_te, y_te


def test_generator_is_deterministic():
    assert generate(200, seed=7).equals(generate(200, seed=7))


def test_generator_labels_are_valid_and_balanced():
    df = generate(3000, seed=3)
    assert set(df["category"]) == set(CATEGORIES)
    assert df["category"].value_counts(normalize=True).min() > 0.10


def test_model_beats_random_by_a_wide_margin(trained):
    clf, X_te, y_te = trained
    metrics = evaluate(y_te, clf.predict(X_te))
    assert metrics["model_accuracy"] > 0.80  # random guess would be ~0.14


def test_routing_sends_low_confidence_to_manual_review(trained):
    clf, X_te, _ = trained
    res = clf.predict(X_te)
    assert np.all((res.labels == MANUAL_REVIEW) == (res.confidence < clf.threshold))


def test_automated_labels_are_more_accurate_than_overall(trained):
    clf, X_te, y_te = trained
    m = evaluate(y_te, clf.predict(X_te))
    assert m["automated_accuracy"] > m["model_accuracy"]
    assert 0.5 < m["coverage"] < 1.0


def test_higher_threshold_means_less_automation(trained):
    clf, X_te, y_te = trained
    clf.threshold = 0.6
    low = evaluate(y_te, clf.predict(X_te))["coverage"]
    clf.threshold = 0.9
    high = evaluate(y_te, clf.predict(X_te))["coverage"]
    clf.threshold = 0.7
    assert high < low


def test_vague_comment_is_not_trusted(trained):
    clf, _, _ = trained
    res = clf.predict(["ok", "o atendimento foi muito demorado"])
    assert res.labels[0] == MANUAL_REVIEW
    assert res.labels[1] == "atendimento"
