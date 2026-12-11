"""Binary matching metrics and query-level confidence intervals (standard library only)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Iterable


def _validated(rows: Iterable[dict]) -> list[dict]:
    rows = list(rows)
    if not rows:
        raise ValueError("Metrics need at least one scored example.")
    for row in rows:
        if row.get("label") not in {"Yes", "No"}:
            raise ValueError("Every scored example needs label Yes or No.")
        try:
            score = float(row["score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Every example needs a numeric score.") from error
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Probability scores must be finite and between 0 and 1.")
    return rows


def _macro_f1(tp: int, tn: int, fp: int, fn: int) -> float:
    yes_denominator = 2 * tp + fp + fn
    no_denominator = 2 * tn + fp + fn
    yes_f1 = 2 * tp / yes_denominator if yes_denominator else 0.0
    no_f1 = 2 * tn / no_denominator if no_denominator else 0.0
    return (yes_f1 + no_f1) / 2


def predictions_at_threshold(rows: Iterable[dict], threshold: float) -> list[str]:
    rows = _validated(rows)
    if not math.isfinite(threshold):
        raise ValueError("The threshold must be finite.")
    return ["Yes" if float(row["score"]) >= threshold else "No" for row in rows]


def compute_metrics(rows: Iterable[dict], threshold: float) -> dict:
    """Use the same >= rule and two-label macro-F1 as the Baseline A handoff."""
    rows = _validated(rows)
    predictions = predictions_at_threshold(rows, threshold)
    tp = tn = fp = fn = 0
    negatives: dict[str, list[bool]] = defaultdict(list)
    contradictions: dict[str, list[bool]] = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        truth = row["label"]
        tp += truth == "Yes" and prediction == "Yes"
        tn += truth == "No" and prediction == "No"
        fp += truth == "No" and prediction == "Yes"
        fn += truth == "Yes" and prediction == "No"
        if truth == "No":
            mistaken = prediction == "Yes"
            negatives[row.get("neg_type", "unknown")].append(mistaken)
            contradictions[row.get("contradiction_type") or "unspecified"].append(mistaken)

    def rates(groups: dict[str, list[bool]]) -> dict:
        return {
            name: {
                "n": len(values),
                "false_positives": sum(values),
                "fpr": sum(values) / len(values) if values else None,
            }
            for name, values in sorted(groups.items())
        }

    # Include both groups even when one is absent, so callers do not confuse missing with zero.
    negatives.setdefault("random", [])
    negatives.setdefault("hard", [])
    return {
        "threshold": float(threshold),
        "n_examples": len(rows),
        "n_queries": len({row.get("query_id", row.get("example_id")) for row in rows}),
        "macro_f1": _macro_f1(tp, tn, fp, fn),
        "accuracy": (tp + tn) / len(rows),
        "positive_recall": tp / (tp + fn) if tp + fn else None,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "negative_groups": rates(negatives),
        "contradiction_types": rates(contradictions),
    }


def fit_threshold(rows: Iterable[dict]) -> tuple[float, dict, list[str]]:
    """Maximize validation macro-F1; break ties using the higher threshold.

    Include the all-No operating point, matching baseline_a.py. Group equal scores
    before updating the confusion matrix so tied examples cannot be split.
    """
    rows = _validated(rows)
    if {row["label"] for row in rows} != {"Yes", "No"}:
        raise ValueError("Threshold fitting needs both Yes and No examples.")
    grouped: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[float(row["score"])].append(row)
    positive_count = sum(row["label"] == "Yes" for row in rows)
    negative_count = len(rows) - positive_count
    tp, tn, fp, fn = 0, negative_count, 0, positive_count
    best_threshold = math.nextafter(max(grouped), math.inf)
    best_key = (_macro_f1(tp, tn, fp, fn), best_threshold)
    for threshold in sorted(grouped, reverse=True):
        for row in grouped[threshold]:
            if row["label"] == "Yes":
                tp += 1
                fn -= 1
            else:
                fp += 1
                tn -= 1
        key = (_macro_f1(tp, tn, fp, fn), threshold)
        if key > best_key:
            best_key, best_threshold = key, threshold
    metrics = compute_metrics(rows, best_threshold)
    return best_threshold, metrics, predictions_at_threshold(rows, best_threshold)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def query_bootstrap_ci(
    rows: Iterable[dict], threshold: float, samples: int = 1000, seed: int = 0
) -> dict:
    """Percentile CIs at a fixed threshold, resampling complete query groups."""
    rows = _validated(rows)
    if samples < 1:
        raise ValueError("Bootstrap sample count must be positive.")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not row.get("query_id"):
            raise ValueError("Query-level bootstrap needs query_id on every row.")
        grouped[row["query_id"]].append(row)
    query_ids = sorted(grouped)
    rng = random.Random(seed)
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        selected = rng.choices(query_ids, k=len(query_ids))
        draw = [row for query_id in selected for row in grouped[query_id]]
        measured = compute_metrics(draw, threshold)
        flattened = {
            "macro_f1": measured["macro_f1"],
            "accuracy": measured["accuracy"],
            "positive_recall": measured["positive_recall"],
            "random_fpr": measured["negative_groups"]["random"]["fpr"],
            "hard_fpr": measured["negative_groups"]["hard"]["fpr"],
        }
        for name, value in flattened.items():
            if value is not None:
                values[name].append(value)
    return {
        "unit": "query_id",
        "n_queries": len(query_ids),
        "n_resamples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "threshold_refitted": False,
        "intervals": {
            name: {
                "lower": _percentile(measurements, 0.025),
                "upper": _percentile(measurements, 0.975),
                "valid_resamples": len(measurements),
            }
            for name, measurements in sorted(values.items())
        },
    }


def paired_bootstrap_diff(
    rows_base: Iterable[dict],
    rows_new: Iterable[dict],
    threshold_base: float,
    threshold_new: float,
    samples: int = 1000,
    seed: int = 0,
) -> dict:
    """CI for (new - base) on the SAME examples, resampling query groups jointly.

    Both runs must score an identical set of example_ids with identical labels and
    neg_types; each bootstrap draw uses the same queries for both conditions.
    """
    base = {row["example_id"]: row for row in _validated(rows_base)}
    new = {row["example_id"]: row for row in _validated(rows_new)}
    if set(base) != set(new):
        raise ValueError("Paired bootstrap needs both runs on the same example_ids.")
    for example_id, row in base.items():
        other = new[example_id]
        for key in ("query_id", "label", "neg_type"):
            if row.get(key) != other.get(key):
                raise ValueError(f"{example_id}: runs disagree on {key}.")
    if samples < 1:
        raise ValueError("Bootstrap sample count must be positive.")
    grouped: dict[str, list[str]] = defaultdict(list)
    for example_id, row in base.items():
        if not row.get("query_id"):
            raise ValueError("Paired bootstrap needs query_id on every row.")
        grouped[row["query_id"]].append(example_id)
    query_ids = sorted(grouped)

    def flat(rows_by_id: dict, ids: list[str], threshold: float) -> dict:
        measured = compute_metrics([rows_by_id[i] for i in ids], threshold)
        return {
            "macro_f1": measured["macro_f1"],
            "positive_recall": measured["positive_recall"],
            "random_fpr": measured["negative_groups"]["random"]["fpr"],
            "hard_fpr": measured["negative_groups"]["hard"]["fpr"],
        }

    all_ids = [i for q in query_ids for i in grouped[q]]
    point_base = flat(base, all_ids, threshold_base)
    point_new = flat(new, all_ids, threshold_new)
    rng = random.Random(seed)
    diffs: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        ids = [i for q in rng.choices(query_ids, k=len(query_ids)) for i in grouped[q]]
        b, n = flat(base, ids, threshold_base), flat(new, ids, threshold_new)
        for name in b:
            if b[name] is not None and n[name] is not None:
                diffs[name].append(n[name] - b[name])
    return {
        "unit": "query_id",
        "n_queries": len(query_ids),
        "n_resamples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "difference": "new - base",
        "metrics": {
            name: {
                "base": point_base[name],
                "new": point_new[name],
                "diff": (
                    point_new[name] - point_base[name]
                    if point_new[name] is not None and point_base[name] is not None else None
                ),
                "lower": _percentile(values, 0.025) if values else None,
                "upper": _percentile(values, 0.975) if values else None,
                "excludes_zero": bool(values) and (
                    _percentile(values, 0.025) > 0 or _percentile(values, 0.975) < 0
                ),
            }
            for name, values in sorted(diffs.items())
        },
    }
