"""Build audited pos/random/hard examples from reviewed candidate CSV files.

Overlays join on (query_id, neg_type, candidate_image), never spreadsheet row.
An unreviewed candidate is not an implicit rejection of that candidate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {"", "KEEP", "DROP-valid", "DROP-ambiguous", "DROP-bad-image", "BAD-QUERY"}
CONTRADICTIONS = {"color", "pattern", "sleeve/length", "shape/fit", "graphic/text", "other"}
REQUIRED_COLUMNS = {"query_id", "neg_type", "rank", "ref_image", "candidate_image", "target_image", "request_text", "label", "contradiction_type", "reviewer", "notes"}
IMAGE_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
QUERY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
PRELABEL = re.compile(r"pre[ -]?label|claude[ -]?generated|auto[ -]?label", re.I)
AUTOMATED_REVIEWERS = {"claude", "gpt", "chatgpt", "ai", "automatic", "auto"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_id(value: str, context: str = "image") -> str:
    if not isinstance(value, str) or not IMAGE_ID.fullmatch(value):
        raise ValueError(f"Unsafe or empty {context} ID: {value!r}")
    return value


def row_key(row: dict) -> tuple[str, str, str]:
    return row["query_id"], row["neg_type"], row["candidate_image"]


def read_review_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]


def merge_reviews(rows: list[dict], overlay: list[dict]) -> tuple[list[dict], dict]:
    """Apply decided overlay rows by exact identity; reject stale redraws."""
    merged, lookup = [dict(row) for row in rows], {}
    for row in merged:
        key = row_key(row)
        if key in lookup:
            raise ValueError(f"Duplicate source candidate identity: {key}")
        lookup[key] = row
    applied, blank, seen, missing = 0, 0, set(), []
    for update in overlay:
        if not update.get("label", "").strip():
            blank += 1
            continue
        key = row_key(update)
        if key in seen:
            raise ValueError(f"Duplicate decided overlay identity: {key}")
        seen.add(key)
        if key not in lookup:
            missing.append(key)
            continue
        original = lookup[key]
        for field in ("ref_image", "target_image", "request_text"):
            if update.get(field) and update[field] != original[field]:
                raise ValueError(f"Overlay changes {field} for {key}; reconcile the data version first")
        original.update(label=update["label"], contradiction_type=update.get("contradiction_type", ""),
                        reviewer=update.get("reviewer") or original.get("reviewer", ""), notes=update.get("notes", ""))
        # A decided review replaces a stale automated note/flag as a whole.
        for field in ("verified", "reviewed"):
            original.pop(field, None)
            if update.get(field, "") != "":
                original[field] = update[field]
        applied += 1
    if missing:
        raise ValueError(f"{len(missing)} decided overlay identities do not match the source: {missing[:5]}. Do not transfer a label to a redrawn candidate.")
    return merged, {"applied_decisions": applied, "ignored_blank_rows": blank, "unmatched_decisions": 0}


def _boolean(value: object, context: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid explicit review flag for {context}: {value!r}")


def is_reviewed(row: dict) -> bool:
    """Explicit flags override the documented reviewer/decision fallback."""
    if PRELABEL.search(str(row.get("notes", ""))):
        return False
    for field in ("verified", "reviewed"):
        if row.get(field, "") != "":
            return _boolean(row[field], str(row_key(row)))
    reviewer = str(row.get("reviewer", "")).strip()
    return bool(row.get("label")) and bool(reviewer) and reviewer.lower() not in AUTOMATED_REVIEWERS


def validate_rows(rows: list[dict]) -> None:
    seen = set()
    for row in rows:
        missing = REQUIRED_COLUMNS - set(row)
        if missing:
            raise ValueError(f"Review row missing fields: {sorted(missing)}")
        qid = row["query_id"]
        if not QUERY_ID.fullmatch(qid):
            raise ValueError(f"Invalid query ID: {qid!r}")
        for field in ("ref_image", "candidate_image", "target_image"):
            image_id(row[field], field)
        if not row["request_text"] or row["neg_type"] not in {"random", "hard"}:
            raise ValueError(f"Invalid request or neg_type for {qid}")
        label, ct = row["label"], row["contradiction_type"]
        if label not in LABELS:
            raise ValueError(f"Unknown label {label!r} for {qid}; use the rubric (bare DROP is invalid)")
        try:
            rank = int(row["rank"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid rank for {qid}") from error
        if (row["neg_type"] == "random" and rank != 0) or (row["neg_type"] == "hard" and rank < 1):
            raise ValueError(f"Invalid {row['neg_type']} rank {rank} for {qid}")
        if label == "BAD-QUERY" and row["neg_type"] != "random":
            raise ValueError(f"BAD-QUERY must be on the random row: {qid}")
        if (ct and ct not in CONTRADICTIONS) or (label == "KEEP" and not ct):
            raise ValueError(f"KEEP requires a valid contradiction_type for {qid}")
        if label not in {"", "KEEP"} and ct:
            raise ValueError(f"Only KEEP rows may have contradiction_type: {qid}")
        key = row_key(row)
        if key in seen:
            raise ValueError(f"Duplicate candidate identity: {key}")
        seen.add(key)


def build_examples(rows: list[dict], allow_unverified: bool = False) -> tuple[list[dict], dict]:
    validate_rows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["query_id"]].append(row)
    examples, dropped, unverified_exclusions = [], Counter(), []

    def require_reviewed(qid: str, decisions: list[dict]) -> list[dict]:
        unverified = [row for row in decisions if row["label"] and not is_reviewed(row)]
        if unverified and not allow_unverified:
            raise ValueError(f"{qid} contains unverified/pre-label decisions affecting selection; review it or use --allow-unverified for a preliminary run")
        return unverified

    def exclude(qid: str, reason: str, decisions: list[dict]) -> None:
        # Review provenance governs exclusion as well as accepted negatives.
        unverified = require_reviewed(qid, decisions)
        dropped[reason] += 1
        if unverified:
            unverified_exclusions.append({
                "query_id": qid, "reason": reason,
                "decisions": [{
                    "neg_type": row["neg_type"], "rank": int(row["rank"]),
                    "candidate_image": row["candidate_image"], "label": row["label"],
                    "reviewer": row["reviewer"], "notes": row["notes"],
                    "prelabel": bool(PRELABEL.search(row["notes"])),
                } for row in unverified],
            })

    for qid, candidates in sorted(grouped.items()):
        random_rows = [r for r in candidates if r["neg_type"] == "random"]
        if len(random_rows) != 1:
            raise ValueError(f"Expected exactly one random candidate for {qid}")
        rnd = random_rows[0]
        if any(r[field] != rnd[field] for r in candidates for field in ("ref_image", "target_image", "request_text")):
            raise ValueError(f"Inconsistent query definition within {qid}")
        hard_rows = sorted((r for r in candidates if r["neg_type"] == "hard"), key=lambda r: int(r["rank"]))
        ranks = [int(r["rank"]) for r in hard_rows]
        if ranks and ranks != list(range(1, max(ranks) + 1)):
            raise ValueError(f"Hard ranks must be unique and contiguous from 1 for {qid}")
        if rnd["label"] == "BAD-QUERY":
            exclude(qid, "bad_query", [rnd])
            continue
        if not rnd["label"]:
            exclude(qid, "unreviewed_random", [])
            continue
        if rnd["label"] != "KEEP":
            exclude(qid, "no_random_keep", [rnd])
            continue
        first_keep = next((i for i, r in enumerate(hard_rows) if r["label"] == "KEEP"), None)
        if first_keep is None:
            exclude(qid, "no_hard_keep", [rnd, *hard_rows])
            continue
        prefix = hard_rows[:first_keep + 1]
        if any(not r["label"] for r in prefix):
            exclude(qid, "unreviewed_hard_prefix", [rnd, *prefix])
            continue
        hard = hard_rows[first_keep]
        if any(r["candidate_image"] in {rnd["ref_image"], rnd["target_image"]} for r in (rnd, hard)):
            raise ValueError(f"Negative equals the reference or positive for {qid}")
        if rnd["candidate_image"] == hard["candidate_image"]:
            raise ValueError(f"Random and hard candidates are identical for {qid}")
        require_reviewed(qid, [rnd, *prefix])
        random_verified, hard_verified = is_reviewed(rnd), all(is_reviewed(r) for r in prefix)
        base = {"query_id": qid, "ref": rnd["ref_image"], "text": rnd["request_text"]}
        examples.append({"example_id": f"{qid}.pos", **base, "candidate": rnd["target_image"], "label": "Yes", "neg_type": "pos", "contradiction_type": "", "verified": True})
        for kind, row, verified in (("random", rnd, random_verified), ("hard", hard, hard_verified)):
            examples.append({"example_id": f"{qid}.{kind}", **base, "candidate": row["candidate_image"], "label": "No", "neg_type": kind, "contradiction_type": row["contradiction_type"], "reviewer": row["reviewer"], "verified": verified})
    return examples, {
        "input_queries": len(grouped), "usable_queries": len(examples) // 3, "n_examples": len(examples),
        "dropped_queries": dict(dropped),
        "unverified_negatives": sum(r["label"] == "No" and not r["verified"] for r in examples),
        "unverified_exclusion_decisions": sum(len(item["decisions"]) for item in unverified_exclusions),
        "prelabel_exclusion_decisions": sum(decision["prelabel"] for item in unverified_exclusions for decision in item["decisions"]),
        "unverified_exclusions": unverified_exclusions,
        "verification_policy": "Every nonblank decision affecting inclusion or exclusion requires an explicit verified/reviewed flag if present, otherwise a named reviewer and rubric decision without a pre-label marker. Hard selection also requires its full preceding review prefix. Preliminary runs audit unverified exclusion decisions separately from retained unverified negatives.",
        "hard_contradiction_types": dict(Counter(r["contradiction_type"] for r in examples if r["neg_type"] == "hard")),
    }


def check_images(examples: list[dict], directory: Path) -> None:
    from PIL import Image
    for asin in sorted({r[k] for r in examples for k in ("ref", "candidate")}):
        path = directory / f"{image_id(asin)}.jpg"
        if not path.is_file():
            raise ValueError(f"Missing image: {path}")
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:
            raise ValueError(f"Unreadable image: {path}") from error


def load_split_images(directory: Path) -> dict[str, set[str]]:
    pools = {}
    for split in ("train", "val", "test"):
        path = directory / f"{split}_images.txt"
        if not path.is_file():
            raise ValueError(f"Missing split identity list: {path}")
        ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for asin in ids:
            image_id(asin)
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {path}")
        pools[split] = set(ids)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if pools[a] & pools[b]:
            raise ValueError(f"Image identity leakage between {a} and {b}: {sorted(pools[a] & pools[b])[:5]}")
    return pools


def check_example_splits(manifests: dict[str, list[dict]], pools: dict[str, set[str]] | None = None) -> None:
    queries, images = {}, {}
    for split, rows in manifests.items():
        queries[split] = {r["query_id"] for r in rows}
        images[split] = {r[k] for r in rows for k in ("ref", "candidate")}
        if pools is not None and not images[split] <= pools[split]:
            raise ValueError(f"{split} candidates outside its identity pool: {sorted(images[split] - pools[split])[:5]}")
    names = list(manifests)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if queries[a] & queries[b]:
                raise ValueError(f"Query leakage between {a} and {b}")
            if images[a] & images[b]:
                raise ValueError(f"Image leakage between {a} and {b}")


def jsonl_text(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def write_outputs(outputs: dict[Path, str], overwrite: bool = False) -> None:
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not overwrite:
        raise ValueError(f"Output files already exist: {existing}; use a new directory or --overwrite")
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sheets", type=Path, default=Path("annotation/review_sheets"))
    p.add_argument("--out", type=Path, default=Path("examples"))
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["val"])
    p.add_argument("--reviews", type=Path, action="append", default=[], help="Reviewed CSV overlay(s), joined on exact candidate identities")
    p.add_argument("--images", type=Path, help="Verify selected images exist and can be decoded")
    p.add_argument("--split-images-dir", type=Path, help="Directory with all three identity-disjoint *_images.txt lists")
    p.add_argument("--allow-unverified", action="store_true", help="Preliminary only: preserve verified=false for pre-labels")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    try:
        if len(a.splits) != len(set(a.splits)):
            raise ValueError("Each split may be requested only once")
        if a.reviews and len(a.splits) != 1:
            raise ValueError("Use --reviews with one --splits value to avoid applying it to the wrong split")
        pools = load_split_images(a.split_images_dir) if a.split_images_dir else None
        manifests, summary, outputs = {}, {}, {}
        for split in a.splits:
            source = a.sheets / f"{split}.csv"
            rows, overlays = read_review_csv(source), []
            for path in a.reviews:
                rows, stats = merge_reviews(rows, read_review_csv(path))
                overlays.append({"path": str(path), "sha256": file_sha256(path), **stats})
            examples, stats = build_examples(rows, a.allow_unverified)
            if not examples:
                raise ValueError(f"No usable reviewed examples for {split}; dropped {stats['dropped_queries']}")
            if a.images:
                check_images(examples, a.images)
            manifests[split] = examples
            stats.update(source_csv=str(source), source_sha256=file_sha256(source), review_overlays=overlays, allow_unverified=a.allow_unverified)
            summary[split] = stats
            outputs[a.out / f"{split}.jsonl"] = jsonl_text(examples)
        check_example_splits(manifests, pools)
        outputs[a.out / "build_summary.json"] = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        write_outputs(outputs, a.overwrite)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    except (ValueError, OSError) as error:
        p.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
