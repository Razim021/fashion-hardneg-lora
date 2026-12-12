"""Recompute A/B/C test metrics on the human-reviewed test set, from existing scores.

Drops every test negative a reviewer did not KEEP and every BAD-QUERY query
(annotation/test_review/*.csv), then rescoring is unnecessary: each run keeps
its own val-fitted threshold and is re-measured on the remaining examples.

  python scripts/recompute_reviewed_test.py --out results/reviewed_test/summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import compute_metrics, paired_bootstrap_diff  # noqa: E402

REVIEWS = ["jifan", "razim", "zhiyuan"]


def load_decisions() -> tuple[dict, set]:
    """Return {(query_id, neg_type, candidate): label} and the set of BAD-QUERY ids."""
    decisions, bad = {}, set()
    for name in REVIEWS:
        path = ROOT / f"annotation/test_review/{name}_test_review.csv"
        with path.open(encoding="utf-8-sig", newline="") as h:
            for row in csv.DictReader(h):
                if row["label"] == "BAD-QUERY":
                    bad.add(row["query_id"])
                decisions[(row["query_id"], row["neg_type"], row["candidate_image"])] = row["label"]
    return decisions, bad


def load_run(path: Path) -> tuple[dict, float]:
    with (path / "scores.csv").open(encoding="utf-8", newline="") as h:
        rows = {r["example_id"]: r for r in csv.DictReader(h)}
    return rows, json.loads((path / "metrics.json").read_text())["threshold"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    test = [json.loads(l) for l in (ROOT / "examples/test.jsonl").open()]
    decisions, bad = load_decisions()
    keep, missing = [], []
    for x in test:
        if x["query_id"] in bad:
            continue
        if x["label"] == "No":
            label = decisions.get((x["query_id"], x["neg_type"], x["candidate"]))
            if label is None:
                missing.append(x["example_id"])
                continue
            if label != "KEEP":
                continue
        keep.append(x["example_id"])
    if missing:
        raise SystemExit(f"{len(missing)} test negatives have no review decision, e.g. {missing[:3]}")
    kept = [x for x in test if x["example_id"] in set(keep)]
    counts = Counter(x["neg_type"] for x in kept)
    n_queries = len({x["query_id"] for x in kept})
    print(f"reviewed test: {n_queries} queries, {len(kept)} examples {dict(counts)}; "
          f"{len(test) - len(kept)} of {len(test)} examples removed, {len(bad)} bad queries")

    runs = {"A": [args.results / "cond_a/test"]}
    for c in ("b", "c"):
        runs[c.upper()] = [args.results / f"cond_{c}/seed_{s}/test" for s in range(3)]
    table, per_run = {}, {}
    for cond, paths in runs.items():
        ms = []
        for path in paths:
            rows, thr = load_run(path)
            ms.append(compute_metrics([rows[i] for i in keep], thr))
        per_run[cond] = ms
        table[cond] = {
            "macro_f1": mean(m["macro_f1"] for m in ms),
            "macro_f1_seeds": [m["macro_f1"] for m in ms],
            "positive_recall": mean(m["positive_recall"] for m in ms),
            "random_fpr": mean(m["negative_groups"]["random"]["fpr"] for m in ms),
            "hard_fpr": mean(m["negative_groups"]["hard"]["fpr"] for m in ms),
        }
        t = table[cond]
        print(f"{cond}: macro-F1 {100*t['macro_f1']:.2f} | pos recall {100*t['positive_recall']:.2f} | "
              f"random FPR {100*t['random_fpr']:.2f} | hard FPR {100*t['hard_fpr']:.2f}")

    paired = []
    for s in range(3):
        b, tb = load_run(runs["B"][s])
        c, tc = load_run(runs["C"][s])
        boot = paired_bootstrap_diff([b[i] for i in keep], [c[i] for i in keep], tb, tc,
                                     samples=args.samples, seed=0)
        f1, hf = boot["metrics"]["macro_f1"], boot["metrics"]["hard_fpr"]
        print(f"seed {s}: C-B macro-F1 {100*f1['diff']:+.2f} [{100*f1['lower']:+.2f}, {100*f1['upper']:+.2f}] | "
              f"hard FPR {100*hf['diff']:+.2f} [{100*hf['lower']:+.2f}, {100*hf['upper']:+.2f}]")
        paired.append({"seed": s, **boot})
    print(f"mean C-B macro-F1: {100*(table['C']['macro_f1']-table['B']['macro_f1']):+.2f} pp")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "test_set": {"queries": n_queries, "examples": len(kept), "counts": dict(counts),
                         "bad_queries": sorted(bad), "kept_example_ids": keep},
            "table": table, "paired_c_minus_b": paired}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
