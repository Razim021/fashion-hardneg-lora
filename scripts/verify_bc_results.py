"""Recompute and cross-check the A/B/C results table from raw eval output dirs.

Each DIR is an eval.py output directory containing scores.csv and metrics.json.
Pass B and C dirs in seed order (0 1 2) so seeds are paired.

  python scripts/verify_bc_results.py \
    --a-val outputs/eval_a_val --a-test outputs/eval_a_test \
    --b-val  .../b_s0_val  .../b_s1_val  .../b_s2_val \
    --b-test .../b_s0_test .../b_s1_test .../b_s2_test \
    --c-val  .../c_s0_val  .../c_s1_val  .../c_s2_val \
    --c-test .../c_s0_test .../c_s1_test .../c_s2_test \
    --out analysis/bc_verification.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_metrics, paired_bootstrap_diff  # noqa: E402

TOL = 1e-9
problems: list[str] = []


def flag(msg: str) -> None:
    problems.append(msg)
    print(f"  !! {msg}")


def load(run_dir: str) -> dict:
    d = Path(run_dir)
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    with (d / "scores.csv").open(encoding="utf-8", newline="") as h:
        rows = list(csv.DictReader(h))
    return {"dir": str(d), "metrics": metrics, "rows": rows}


def recheck(name: str, run: dict) -> dict:
    m = run["metrics"]
    if not m.get("completed") or m.get("smoke_test"):
        flag(f"{name}: run not completed or is a smoke test")
    thr = m["threshold"]
    got = compute_metrics(run["rows"], thr)
    for key in ("macro_f1", "accuracy", "positive_recall"):
        if not math.isclose(got[key] or 0, m.get(key) or 0, abs_tol=TOL):
            flag(f"{name}: {key} in metrics.json={m.get(key)} but scores.csv gives {got[key]}")
    for g in ("random", "hard"):
        a, b = got["negative_groups"][g]["fpr"], m["negative_groups"][g]["fpr"]
        if (a is None) != (b is None) or (a is not None and not math.isclose(a, b, abs_tol=TOL)):
            flag(f"{name}: {g}_fpr mismatch ({b} vs recomputed {a})")
    return got


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}%"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a-val", required=True)
    p.add_argument("--a-test", required=True)
    for c in ("b", "c"):
        p.add_argument(f"--{c}-val", nargs="+", required=True)
        p.add_argument(f"--{c}-test", nargs="+", required=True)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    if not (len(args.b_val) == len(args.b_test) == len(args.c_val) == len(args.c_test)):
        p.error("Give the same number of B/C val/test dirs (one per seed).")
    seeds = range(len(args.b_val))
    runs = {"A": {"val": [load(args.a_val)], "test": [load(args.a_test)]}}
    for c in ("B", "C"):
        runs[c] = {s: [load(d) for d in getattr(args, f"{c.lower()}_{s}")] for s in ("val", "test")}

    print("1. Recompute every metrics.json from its scores.csv")
    rec = {c: {s: [recheck(f"{c}/{s}/{i}", r) for i, r in enumerate(runs[c][s])] for s in ("val", "test")}
           for c in runs}

    print("2. Consistency checks")
    test_hashes = {r["metrics"].get("manifest_sha256") for c in runs for r in runs[c]["test"]}
    val_hashes = {r["metrics"].get("manifest_sha256") for c in runs for r in runs[c]["val"]}
    if len(test_hashes) != 1:
        flag(f"test runs use {len(test_hashes)} different test manifests")
    if len(val_hashes) != 1:
        flag(f"val runs use {len(val_hashes)} different val manifests")
    for c in runs:
        for i, (v, t) in enumerate(zip(runs[c]["val"], runs[c]["test"])):
            mv, mt = v["metrics"], t["metrics"]
            if mt.get("split") != "test" or mv.get("split") != "val":
                flag(f"{c}/{i}: split fields are {mv.get('split')}/{mt.get('split')}")
            if mt.get("threshold_source") != "val_artifact":
                flag(f"{c}/{i}: test threshold_source={mt.get('threshold_source')} (expected val_artifact)")
            if not math.isclose(mv["threshold"], mt["threshold"], abs_tol=TOL):
                flag(f"{c}/{i}: test threshold {mt['threshold']} != its val threshold {mv['threshold']}")
    t0 = runs["A"]["test"][0]["metrics"]
    print(f"  test: {t0.get('n_queries')} queries, {t0.get('n_examples')} examples, "
          f"unverified negatives={t0.get('unverified_negative_examples')}, allow_unverified={t0.get('allow_unverified')}")

    print("3. Table (B/C = mean over seeds)")
    table = {}
    for c in runs:
        table[c] = {
            "val_macro_f1": mean(m["macro_f1"] for m in rec[c]["val"]),
            "test_macro_f1": mean(m["macro_f1"] for m in rec[c]["test"]),
            "test_hard_fpr": mean(m["negative_groups"]["hard"]["fpr"] for m in rec[c]["test"]),
            "test_pos_recall": mean(m["positive_recall"] for m in rec[c]["test"]),
        }
        r = table[c]
        print(f"  {c}: val F1 {pct(r['val_macro_f1'])} | test F1 {pct(r['test_macro_f1'])} | "
              f"hard FPR {pct(r['test_hard_fpr'])} | pos recall {pct(r['test_pos_recall'])}")
    print(f"  C - B test F1: {100 * (table['C']['test_macro_f1'] - table['B']['test_macro_f1']):+.2f} pp")

    print("4. Per seed: C vs B, paired query bootstrap on test")
    per_seed = []
    for i in seeds:
        dv = rec["C"]["val"][i]["macro_f1"] - rec["B"]["val"][i]["macro_f1"]
        boot = paired_bootstrap_diff(
            runs["B"]["test"][i]["rows"], runs["C"]["test"][i]["rows"],
            runs["B"]["test"][i]["metrics"]["threshold"], runs["C"]["test"][i]["metrics"]["threshold"],
            samples=args.samples, seed=args.seed,
        )
        f1 = boot["metrics"]["macro_f1"]
        print(f"  seed {i}: val dF1 {100 * dv:+.2f} pp | test dF1 {100 * f1['diff']:+.2f} pp "
              f"[{100 * f1['lower']:+.2f}, {100 * f1['upper']:+.2f}] excludes 0: {f1['excludes_zero']}")
        per_seed.append({"seed_index": i, "val_macro_f1_diff": dv, "test_bootstrap": boot})

    print(f"\n{len(problems)} problem(s) found." if problems else "\nAll checks passed.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"table": table, "per_seed": per_seed, "problems": problems}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
