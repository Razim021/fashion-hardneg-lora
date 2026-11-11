"""Turn reviewed sheets into model-ready Yes/No examples.

Per usable query (not BAD-QUERY, random row = KEEP, at least one hard KEEP):
  positive : (ref, text, target)            label Yes
  random   : (ref, text, random negative)   label No
  hard     : (ref, text, first hard KEEP)   label No
Queries without a usable random or hard negative are dropped from ALL conditions.

Output: examples/{split}.jsonl with fields
  example_id, query_id, ref, candidate, text, label (Yes|No), neg_type (pos|random|hard),
  contradiction_type, verified (False if the source row is still a Claude pre-label)

Usage:
  python src/data/build_examples.py --splits val
"""
import argparse, csv, json, os
from collections import Counter, defaultdict

p = argparse.ArgumentParser()
p.add_argument("--sheets", default="annotation/review_sheets")
p.add_argument("--out", default="examples")
p.add_argument("--splits", nargs="+", default=["val"])
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

for split in a.splits:
    by_q = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a.sheets, f"{split}.csv"))):
        by_q[r["query_id"]].append(r)
    ex, why = [], Counter()
    for qid, rows in by_q.items():
        rows.sort(key=lambda r: int(r["rank"]))
        rnd = rows[0]
        if rnd["label"] == "BAD-QUERY":
            why["bad_query"] += 1; continue
        if not rnd["label"]:
            why["unreviewed"] += 1; continue
        if rnd["label"] != "KEEP":
            why["no_random_keep"] += 1; continue
        hard = next((r for r in rows[1:] if r["label"] == "KEEP"), None)
        if hard is None:
            why["no_hard_keep"] += 1; continue
        base = {"query_id": qid, "ref": rnd["ref_image"], "text": rnd["request_text"]}
        ver = lambda r: "pre-label" not in r["notes"]
        ex.append({"example_id": f"{qid}.pos", **base, "candidate": rnd["target_image"], "label": "Yes",
                   "neg_type": "pos", "contradiction_type": "", "verified": True})
        for kind, r in [("random", rnd), ("hard", hard)]:
            ex.append({"example_id": f"{qid}.{kind}", **base, "candidate": r["candidate_image"], "label": "No",
                       "neg_type": kind, "contradiction_type": r["contradiction_type"], "verified": ver(r)})
    path = os.path.join(a.out, f"{split}.jsonl")
    with open(path, "w") as f:
        for e in ex:
            f.write(json.dumps(e) + "\n")
    n_q = len(ex) // 3
    unver = sum(not e["verified"] for e in ex)
    print(f"{split}: {n_q}/{len(by_q)} queries usable -> {len(ex)} examples; dropped {dict(why)}")
    print(f"  hard contradiction types: {dict(Counter(e['contradiction_type'] for e in ex if e['neg_type'] == 'hard'))}")
    if unver:
        print(f"  WARNING: {unver} negatives are still unverified pre-labels")
    print(f"  wrote {path}")
