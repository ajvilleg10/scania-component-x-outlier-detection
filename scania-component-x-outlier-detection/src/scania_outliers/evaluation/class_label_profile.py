from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import roc_auc_score


def summarize_scores_by_class(
    rows: Iterable[dict[str, Any]],
    *,
    score_col: str,
    class_col: str = "class_label",
) -> list[dict[str, Any]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(class_col) is None or row.get(score_col) is None:
            continue
        grouped[int(row[class_col])].append(float(row[score_col]))

    output: list[dict[str, Any]] = []
    for class_label in sorted(grouped):
        scores = np.asarray(grouped[class_label], dtype=float)
        output.append(
            {
                "class_label": int(class_label),
                "n_vehicles": int(len(scores)),
                "mean_score": float(np.mean(scores)),
                "median_score": float(np.median(scores)),
                "q25_score": float(np.percentile(scores, 25)),
                "q75_score": float(np.percentile(scores, 75)),
                "p95_score": float(np.percentile(scores, 95)),
            }
        )
    return output


def pairwise_auc_against_class_zero(
    rows: Iterable[dict[str, Any]],
    *,
    score_col: str,
    class_col: str = "class_label",
) -> list[dict[str, Any]]:
    rows = list(rows)
    output: list[dict[str, Any]] = []
    for positive_class in (1, 2, 3, 4):
        selected = [r for r in rows if int(r.get(class_col, -1)) in {0, positive_class} and r.get(score_col) is not None]
        y = np.asarray([1 if int(r[class_col]) == positive_class else 0 for r in selected], dtype=int)
        scores = np.asarray([float(r[score_col]) for r in selected], dtype=float)
        if len(selected) == 0 or len(np.unique(y)) < 2:
            auc = None
        else:
            auc = float(roc_auc_score(y, scores))
        output.append(
            {
                "comparison": f"class_0_vs_{positive_class}",
                "positive_class": int(positive_class),
                "n_samples": int(len(selected)),
                "n_positive": int(np.sum(y == 1)) if len(y) else 0,
                "roc_auc": auc,
            }
        )
    return output
