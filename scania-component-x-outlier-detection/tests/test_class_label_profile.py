from scania_outliers.evaluation.class_label_profile import pairwise_auc_against_class_zero, summarize_scores_by_class


def test_class_label_profile_summarizes_original_classes():
    rows = [
        {"class_label": 0, "p95_score": 0.1},
        {"class_label": 0, "p95_score": 0.2},
        {"class_label": 1, "p95_score": 0.8},
        {"class_label": 2, "p95_score": 0.9},
    ]
    summary = summarize_scores_by_class(rows, score_col="p95_score")
    assert [r["class_label"] for r in summary] == [0, 1, 2]
    aucs = pairwise_auc_against_class_zero(rows, score_col="p95_score")
    class1 = next(r for r in aucs if r["positive_class"] == 1)
    assert class1["roc_auc"] == 1.0
