"""Command line: generate data, train, evaluate and write a report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .data import generate
from .model import CommentClassifier, evaluate, threshold_table


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train and evaluate the comment classifier on synthetic data")
    p.add_argument("--n", type=int, default=20000, help="number of synthetic comments")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.7, help="min. confidence to auto-label")
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args(argv)

    df = generate(args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.parent / "data" / "comments_synthetic.csv", index=False)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["comment"], df["category"], test_size=0.25, random_state=args.seed, stratify=df["category"]
    )
    clf = CommentClassifier(threshold=args.threshold).fit(X_tr, y_tr)
    result = clf.predict(X_te)

    metrics = evaluate(y_te, result)
    table = threshold_table(clf, X_te, y_te)
    report = classification_report(y_te, result.predicted, zero_division=0)

    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    table.to_csv(args.out / "threshold_tradeoff.csv", index=False)
    (args.out / "classification_report.txt").write_text(report)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nTrade-off by confidence threshold:\n", table.round(3).to_string(index=False))
    print("\n", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
