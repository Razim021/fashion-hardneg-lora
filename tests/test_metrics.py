import math
import unittest

from src.metrics import compute_metrics, fit_threshold, predictions_at_threshold, query_bootstrap_ci


def scored(label, score, query="q", kind=None, contradiction="color"):
    return {
        "label": label, "score": score, "query_id": query,
        "neg_type": kind or ("pos" if label == "Yes" else "hard"),
        "contradiction_type": contradiction,
    }


class MetricsTests(unittest.TestCase):
    def test_handoff_operating_point_and_two_label_macro_f1(self):
        # Baseline A's observed confusion matrix: TP32/TN92/FP2/FN15.
        boundary = 0.4993768334388733
        rows = [scored("Yes", boundary)] + [scored("Yes", 0.8) for _ in range(31)]
        rows += [scored("Yes", 0.1) for _ in range(15)]
        for kind in ("random", "hard"):
            rows += [scored("No", 0.2, kind=kind) for _ in range(46)]
            rows += [scored("No", 0.9, kind=kind)]
        threshold, metrics, predictions = fit_threshold(rows)
        self.assertEqual(threshold, boundary)
        self.assertEqual(metrics["confusion_matrix"], {"tp": 32, "tn": 92, "fp": 2, "fn": 15})
        self.assertAlmostEqual(metrics["macro_f1"], 0.8527731711811314, places=14)
        self.assertEqual(metrics["accuracy"], 124 / 141)
        self.assertEqual(metrics["positive_recall"], 32 / 47)
        self.assertEqual(metrics["negative_groups"]["hard"]["fpr"], 1 / 47)
        self.assertEqual(metrics["negative_groups"]["random"]["fpr"], 1 / 47)
        self.assertEqual(len(predictions), 141)

    def test_equal_macro_f1_chooses_higher_threshold(self):
        rows = [scored("Yes", 0.9), scored("No", 0.8), scored("Yes", 0.7), scored("No", 0.6)]
        threshold, _, _ = fit_threshold(rows)
        self.assertEqual(threshold, 0.9)

    def test_all_no_operating_point_and_tied_scores(self):
        rows = [scored("Yes", 0.5)] + [scored("No", 0.5) for _ in range(9)]
        threshold, metrics, predictions = fit_threshold(rows)
        self.assertEqual(threshold, math.nextafter(0.5, math.inf))
        self.assertEqual(predictions, ["No"] * 10)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 9)

    def test_score_equal_to_threshold_predicts_yes(self):
        self.assertEqual(predictions_at_threshold([scored("No", 0.5)], 0.5), ["Yes"])

    def test_validation_rejects_invalid_scores_and_one_class_fitting(self):
        for value in (math.nan, math.inf, -0.1, 1.1):
            with self.subTest(score=value), self.assertRaises(ValueError):
                compute_metrics([scored("No", value)], 0.5)
        with self.assertRaises(ValueError):
            fit_threshold([scored("No", 0.5)])
        with self.assertRaises(ValueError):
            predictions_at_threshold([scored("Yes", 0.5)], math.nan)

    def test_absent_negative_group_is_missing_not_zero(self):
        measured = compute_metrics([scored("Yes", 0.9), scored("No", 0.2)], 0.5)
        self.assertIsNone(measured["negative_groups"]["random"]["fpr"])
        self.assertEqual(measured["contradiction_types"]["color"]["n"], 1)

    def test_bootstrap_keeps_query_groups_together(self):
        # Exactly one correct answer per query at this threshold. Query-level
        # resampling therefore keeps accuracy exactly .5 in every draw, while
        # a row-level bootstrap would vary it.
        rows = [
            scored("Yes", 0.9, "q1"), scored("No", 0.9, "q1"),
            scored("Yes", 0.1, "q2"), scored("No", 0.1, "q2"),
        ]
        ci = query_bootstrap_ci(rows, 0.5, samples=100, seed=7)
        self.assertEqual(ci["intervals"]["accuracy"]["lower"], 0.5)
        self.assertEqual(ci["intervals"]["accuracy"]["upper"], 0.5)
        self.assertFalse(ci["threshold_refitted"])
        self.assertEqual(ci, query_bootstrap_ci(rows, 0.5, samples=100, seed=7))


if __name__ == "__main__":
    unittest.main()


def _paired_rows(scores, labels, neg_types, queries):
    return [
        {"example_id": f"e{i}", "query_id": q, "label": l, "neg_type": n, "score": s}
        for i, (s, l, n, q) in enumerate(zip(scores, labels, neg_types, queries))
    ]


def test_paired_bootstrap_diff_identical_runs_is_zero():
    from src.metrics import paired_bootstrap_diff

    labels = ["Yes", "No", "No"] * 4
    negs = ["", "random", "hard"] * 4
    queries = [f"q{i // 3}" for i in range(12)]
    scores = [0.9, 0.2, 0.6, 0.8, 0.1, 0.4, 0.3, 0.2, 0.7, 0.95, 0.05, 0.3]
    rows = _paired_rows(scores, labels, negs, queries)
    out = paired_bootstrap_diff(rows, rows, 0.5, 0.5, samples=200)
    f1 = out["metrics"]["macro_f1"]
    assert f1["diff"] == 0 and f1["lower"] == 0 and f1["upper"] == 0
    assert not f1["excludes_zero"]


def test_paired_bootstrap_diff_detects_consistent_gain():
    from src.metrics import paired_bootstrap_diff

    n = 40
    labels = ["Yes", "No", "No"] * n
    negs = ["", "random", "hard"] * n
    queries = [f"q{i // 3}" for i in range(3 * n)]
    base = _paired_rows([0.4, 0.2, 0.6] * n, labels, negs, queries)  # misses all, accepts hard
    new = _paired_rows([0.9, 0.1, 0.2] * n, labels, negs, queries)   # perfect
    out = paired_bootstrap_diff(base, new, 0.5, 0.5, samples=200)
    assert out["metrics"]["macro_f1"]["lower"] > 0
    assert out["metrics"]["hard_fpr"]["diff"] == -1.0


def test_paired_bootstrap_diff_rejects_mismatched_examples():
    import pytest
    from src.metrics import paired_bootstrap_diff

    a = _paired_rows([0.9, 0.1], ["Yes", "No"], ["", "hard"], ["q0", "q0"])
    b = _paired_rows([0.9, 0.1], ["Yes", "Yes"], ["", "hard"], ["q0", "q0"])
    with pytest.raises(ValueError):
        paired_bootstrap_diff(a, b, 0.5, 0.5)
