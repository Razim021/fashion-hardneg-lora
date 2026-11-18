"""Create paired, equal-budget B/C training sets from reviewed query triples.

B uses one positive and one random negative per query. C uses the same positive
and one negative per query, replacing exactly half with reviewed hard negatives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.build_examples import (
    CONTRADICTIONS, QUERY_ID, check_example_splits, check_images,
    file_sha256, image_id, jsonl_text, load_split_images, write_outputs,
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows


def validate_examples(examples: list[dict], allow_unverified: bool = False) -> dict[str, dict[str, dict]]:
    groups, seen = defaultdict(dict), set()
    required = {"example_id", "query_id", "ref", "candidate", "text", "label", "neg_type", "verified"}
    for row in examples:
        if not isinstance(row, dict) or required - set(row):
            missing = required - set(row) if isinstance(row, dict) else required
            raise ValueError(f"Manifest example missing fields: {sorted(missing)}")
        qid, kind = row["query_id"], row["neg_type"]
        if not isinstance(qid, str) or not QUERY_ID.fullmatch(qid):
            raise ValueError(f"Invalid query ID: {qid!r}")
        if kind not in {"pos", "random", "hard"}:
            raise ValueError(f"Invalid neg_type: {kind!r}")
        eid = row["example_id"]
        if not isinstance(eid, str) or not eid or eid in seen:
            raise ValueError(f"Invalid or duplicate example ID: {eid!r}")
        seen.add(eid)
        if kind in groups[qid]:
            raise ValueError(f"Duplicate {kind} example for {qid}")
        image_id(row["ref"], "reference")
        image_id(row["candidate"], "candidate")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Empty request for {qid}")
        if row["label"] != ("Yes" if kind == "pos" else "No"):
            raise ValueError(f"Label disagrees with neg_type for {qid}/{kind}")
        if not isinstance(row["verified"], bool):
            raise ValueError(f"verified must be a JSON boolean for {qid}/{kind}")
        if kind != "pos":
            if row.get("contradiction_type") not in CONTRADICTIONS:
                raise ValueError(f"Negative requires a rubric contradiction type for {qid}/{kind}")
            if not allow_unverified and row["verified"] is not True:
                raise ValueError(f"Unverified negative for {qid}/{kind}; preliminary runs require --allow-unverified")
        groups[qid][kind] = dict(row)
    for qid, group in groups.items():
        if set(group) != {"pos", "random", "hard"}:
            raise ValueError(f"Expected exactly pos/random/hard for {qid}; found {sorted(group)}")
        positive = group["pos"]
        if any(row["ref"] != positive["ref"] or row["text"] != positive["text"] for row in group.values()):
            raise ValueError(f"Query reference/text mismatch for {qid}")
        if any(group[k]["candidate"] in {positive["ref"], positive["candidate"]} for k in ("random", "hard")):
            raise ValueError(f"Negative equals the reference or positive for {qid}")
        if group["random"]["candidate"] == group["hard"]["candidate"]:
            raise ValueError(f"Random and hard candidates are identical for {qid}")
    return dict(groups)


def build_train_sets(examples: list[dict], seed: int = 0, allow_unverified: bool = False,
                     limit_queries: int | None = None) -> tuple[list[dict], list[dict], dict]:
    groups = validate_examples(examples, allow_unverified)
    if len(groups) < 2:
        raise ValueError("At least two complete queries are required for exact 50/50 C negatives")
    if limit_queries is not None and (limit_queries < 2 or limit_queries % 2):
        raise ValueError("--limit-queries must be an even integer of at least 2")
    rng, qids = random.Random(seed), sorted(groups)
    rng.shuffle(qids)
    dropped = [qids.pop()] if len(qids) % 2 else []
    if limit_queries is not None:
        qids = qids[:limit_queries]
    hard_qids = set(rng.sample(qids, len(qids) // 2))
    b_rows, c_rows = [], []
    for qid in qids:
        c_kind = "hard" if qid in hard_qids else "random"
        for kind in ("pos", "negative"):
            b = dict(groups[qid]["pos" if kind == "pos" else "random"])
            c = dict(groups[qid]["pos" if kind == "pos" else c_kind])
            for row in (b, c):
                row["paired_c_neg_type"] = c_kind
            b_rows.append(b)
            c_rows.append(c)
    # The same permutation preserves the paired sample schedule.
    order = list(range(len(b_rows)))
    rng.shuffle(order)
    b_rows, c_rows = [b_rows[i] for i in order], [c_rows[i] for i in order]
    summary = {
        "seed": seed, "input_queries": len(groups), "selected_queries": qids,
        "n_queries": len(qids), "examples_per_condition": len(b_rows),
        "dropped_for_even_budget": dropped,
        "not_selected_by_limit": sorted(set(groups) - set(qids) - set(dropped)),
        "hard_replacement_queries": sorted(hard_qids), "hard_fraction_among_negatives": 0.5,
        "counts": {"B": dict(Counter(r["neg_type"] for r in b_rows)), "C": dict(Counter(r["neg_type"] for r in c_rows))},
        "sha256": {"B": hashlib.sha256(jsonl_text(b_rows).encode()).hexdigest(), "C": hashlib.sha256(jsonl_text(c_rows).encode()).hexdigest()},
        "allow_unverified": allow_unverified,
    }
    return b_rows, c_rows, summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", "--source", dest="input", type=Path, required=True, help="Reviewed training triples")
    p.add_argument("--out", type=Path, default=Path("examples"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-queries", type=int)
    p.add_argument("--val", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--split-images-dir", type=Path)
    p.add_argument("--allow-unverified", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    try:
        examples = read_jsonl(a.input)
        validate_examples(examples, a.allow_unverified)
        manifests = {"train": examples}
        for split, path in (("val", a.val), ("test", a.test)):
            if path:
                manifests[split] = read_jsonl(path)
        pools = load_split_images(a.split_images_dir) if a.split_images_dir else None
        check_example_splits(manifests, pools)
        if a.images:
            check_images(examples, a.images)
        b, c, summary = build_train_sets(examples, a.seed, a.allow_unverified, a.limit_queries)
        summary["source_manifest"] = str(a.input)
        summary["source_sha256"] = file_sha256(a.input)
        summary["validation_manifests"] = {split: {"path": str(path), "sha256": file_sha256(path)} for split, path in (("val", a.val), ("test", a.test)) if path}
        write_outputs({
            a.out / "train_b.jsonl": jsonl_text(b),
            a.out / "train_c.jsonl": jsonl_text(c),
            a.out / "train_pair_summary.json": json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        }, a.overwrite)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    except (ValueError, OSError) as error:
        p.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
