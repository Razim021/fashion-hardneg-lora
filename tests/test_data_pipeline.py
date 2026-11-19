"""CPU tests for review provenance, identity joins, and paired B/C budgets."""
import contextlib
import copy
import csv
import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.data.build_examples import (
    REQUIRED_COLUMNS, build_examples, check_example_splits, check_images,
    is_reviewed, load_split_images, main as build_main, merge_reviews,
)
from src.data.build_train_sets import build_train_sets, main as train_sets_main


def review_query(qid="q0"):
    base = {"query_id": qid, "ref_image": qid + "ref", "target_image": qid + "pos", "request_text": "make it blue", "reviewer": "reviewer", "notes": ""}
    rows = []
    for kind, rank, label, ct in (("random", 0, "KEEP", "color"), ("hard", 1, "DROP-valid", ""), ("hard", 2, "KEEP", "pattern"), ("hard", 3, "", "")):
        rows.append({**base, "neg_type": kind, "rank": str(rank), "candidate_image": qid + ("rnd" if kind == "random" else f"hard{rank}"), "label": label, "contradiction_type": ct})
    return rows


def triples(n=4):
    rows = []
    for i in range(n):
        examples, _ = build_examples(review_query(f"q{i}"))
        rows.extend(examples)
    return rows


class ReviewExamplesTests(unittest.TestCase):
    def test_first_keep_after_decided_prefix(self):
        rows, summary = build_examples(review_query())
        self.assertEqual([r["neg_type"] for r in rows], ["pos", "random", "hard"])
        self.assertEqual(rows[-1]["candidate"], "q0hard2")
        self.assertTrue(all(r["verified"] for r in rows))
        self.assertEqual(summary["usable_queries"], 1)

    def test_false_negative_random_excludes_whole_query(self):
        source = review_query()
        source[0].update(label="DROP-valid", contradiction_type="")
        examples, summary = build_examples(source)
        self.assertEqual(examples, [])
        self.assertEqual(summary["dropped_queries"], {"no_random_keep": 1})

    def test_bad_query_excludes_positive_too(self):
        source = review_query()
        source[0].update(label="BAD-QUERY", contradiction_type="")
        examples, summary = build_examples(source)
        self.assertFalse(examples)
        self.assertEqual(summary["dropped_queries"]["bad_query"], 1)

    def test_population_exclusions_require_review_and_audit_prelabels(self):
        for label, reason in (("BAD-QUERY", "bad_query"), ("DROP-valid", "no_random_keep")):
            with self.subTest(label=label):
                source = review_query()
                source[0].update(label=label, contradiction_type="", notes="Claude pre-label")
                with self.assertRaisesRegex(ValueError, "affecting selection"):
                    build_examples(source)
                examples, summary = build_examples(source, allow_unverified=True)
                self.assertEqual(examples, [])
                self.assertEqual(summary["unverified_negatives"], 0)
                self.assertEqual(summary["unverified_exclusion_decisions"], 1)
                self.assertEqual(summary["prelabel_exclusion_decisions"], 1)
                exclusion = summary["unverified_exclusions"][0]
                self.assertEqual((exclusion["query_id"], exclusion["reason"]), ("q0", reason))
                self.assertEqual(exclusion["decisions"][0]["candidate_image"], "q0rnd")
        source = review_query()
        source[0].update(label="DROP-valid", contradiction_type="", verified="false")
        with self.assertRaisesRegex(ValueError, "unverified/pre-label"):
            build_examples(source)
        _, summary = build_examples(source, allow_unverified=True)
        self.assertEqual(summary["unverified_exclusion_decisions"], 1)
        self.assertEqual(summary["prelabel_exclusion_decisions"], 0)

    def test_blank_before_keep_is_not_implicit_rejection(self):
        source = review_query()
        source[1]["label"] = ""
        examples, summary = build_examples(source)
        self.assertFalse(examples)
        self.assertEqual(summary["dropped_queries"]["unreviewed_hard_prefix"], 1)

    def test_no_keep_is_recorded(self):
        source = review_query()
        source[2].update(label="DROP-ambiguous", contradiction_type="")
        examples, summary = build_examples(source)
        self.assertFalse(examples)
        self.assertEqual(summary["dropped_queries"]["no_hard_keep"], 1)

    def test_no_hard_keep_exclusion_requires_reviewed_drop_decisions(self):
        source = review_query()
        source[2].update(label="DROP-ambiguous", contradiction_type="", notes="pre-label")
        with self.assertRaisesRegex(ValueError, "affecting selection"):
            build_examples(source)
        _, summary = build_examples(source, allow_unverified=True)
        self.assertEqual(summary["dropped_queries"], {"no_hard_keep": 1})
        self.assertEqual(summary["unverified_exclusion_decisions"], 1)
        self.assertEqual(summary["unverified_exclusions"][0]["decisions"][0]["rank"], 2)

    def test_prefix_gap_cannot_hide_unverified_selection_decisions(self):
        source = review_query()
        source[1]["label"] = ""
        source[2]["notes"] = "pre-label"
        with self.assertRaisesRegex(ValueError, "affecting selection"):
            build_examples(source)
        _, summary = build_examples(source, allow_unverified=True)
        self.assertEqual(summary["dropped_queries"], {"unreviewed_hard_prefix": 1})
        self.assertEqual(summary["prelabel_exclusion_decisions"], 1)

    def test_unused_trailing_prelabels_do_not_taint_selection(self):
        source = review_query()
        source[-1].update(label="DROP-valid", notes="pre-label")
        examples, summary = build_examples(source)
        self.assertTrue(all(row["verified"] for row in examples))
        self.assertEqual(summary["unverified_exclusion_decisions"], 0)
        self.assertEqual(summary["unverified_exclusions"], [])

    def test_selected_random_and_hard_must_differ(self):
        source = review_query()
        source[2]["candidate_image"] = source[0]["candidate_image"]
        for allow_unverified in (False, True):
            with self.subTest(allow_unverified=allow_unverified):
                with self.assertRaisesRegex(ValueError, "Random and hard candidates are identical"):
                    build_examples(source, allow_unverified=allow_unverified)

    def test_unknown_label_and_contradiction_rejected(self):
        source = review_query()
        source[-1]["label"] = "DROP"
        with self.assertRaisesRegex(ValueError, "bare DROP"):
            build_examples(source)
        source = review_query()
        source[0]["contradiction_type"] = ""
        with self.assertRaisesRegex(ValueError, "contradiction_type"):
            build_examples(source)

    def test_prelabel_cannot_become_verified_by_missing_note_check(self):
        source = review_query()
        source[0]["notes"] = "Claude pre-label"
        with self.assertRaisesRegex(ValueError, "unverified/pre-label"):
            build_examples(source)
        examples, summary = build_examples(source, allow_unverified=True)
        self.assertFalse(examples[1]["verified"])
        self.assertTrue(examples[2]["verified"])
        self.assertEqual(summary["unverified_negatives"], 1)

    def test_prelabel_prefix_taints_hard_selection(self):
        source = review_query()
        source[1]["notes"] = "automatic pre-label"
        with self.assertRaises(ValueError):
            build_examples(source)
        examples, _ = build_examples(source, allow_unverified=True)
        self.assertFalse(examples[2]["verified"])

    def test_named_reviewer_required_and_explicit_false_respected(self):
        source = review_query()
        source[0]["reviewer"] = ""
        self.assertFalse(is_reviewed(source[0]))
        with self.assertRaises(ValueError):
            build_examples(source)
        source = review_query()
        source[0]["verified"] = "False"
        self.assertFalse(is_reviewed(source[0]))

    def test_identity_join_never_transfers_label_to_redraw(self):
        source, update = review_query(), review_query()[0]
        update = {**update, "candidate_image": "redrawn"}
        with self.assertRaisesRegex(ValueError, "redrawn candidate"):
            merge_reviews(source, [update])

    def test_overlay_clears_stale_automated_provenance(self):
        source = review_query()
        source[0].update(notes="pre-label", verified="false")
        updated, summary = merge_reviews(source, [review_query()[0]])
        self.assertTrue(is_reviewed(updated[0]))
        self.assertEqual(updated[0]["notes"], "")
        self.assertEqual(summary["applied_decisions"], 1)

    def test_overlay_rejects_changed_query_definition(self):
        update = review_query()[0]
        update["request_text"] = "actually make it red"
        with self.assertRaisesRegex(ValueError, "request_text"):
            merge_reviews(review_query(), [update])

    def test_unsafe_image_and_query_inconsistency_rejected(self):
        source = review_query()
        source[0]["candidate_image"] = "../secret"
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            build_examples(source)
        source = review_query()
        source[1]["target_image"] = "different"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            build_examples(source)

    def test_rank_hole_not_treated_as_reviewed_prefix(self):
        source = review_query()
        source.pop(1)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            build_examples(source)

    def test_bad_image_is_rejected(self):
        examples, _ = build_examples(review_query())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row in examples:
                for field in ("ref", "candidate"):
                    (root / f"{row[field]}.jpg").write_text("not an image")
            with self.assertRaisesRegex(ValueError, "Unreadable"):
                check_images(examples, root)

    def test_csv_cli_is_import_safe_and_writes_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (root / "val.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_COLUMNS))
                writer.writeheader()
                writer.writerows(review_query())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(build_main(["--sheets", str(root), "--out", str(root / "out"), "--splits", "val"]), 0)
            self.assertEqual(len((root / "out/val.jsonl").read_text().splitlines()), 3)
            audit = json.loads((root / "out/build_summary.json").read_text())
            self.assertEqual(audit["val"]["unverified_negatives"], 0)
            self.assertEqual(len(audit["val"]["source_sha256"]), 64)
        command = [sys.executable, "-c", "import src.data.build_examples; import src.data.build_train_sets"]
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


class PairedTrainingTests(unittest.TestCase):
    def test_exact_budget_and_common_schedule(self):
        b, c, audit = build_train_sets(triples(6), seed=3)
        self.assertEqual(len(b), 12)
        self.assertEqual(audit["counts"], {"B": {"pos": 6, "random": 6}, "C": {"pos": 6, "random": 3, "hard": 3}})
        for left, right in zip(b, c):
            self.assertEqual(left["query_id"], right["query_id"])
            self.assertEqual(left["label"], right["label"])
            self.assertEqual(left["paired_c_neg_type"], right["paired_c_neg_type"])
            if left["label"] == "Yes":
                self.assertEqual(left, right)
            elif right["neg_type"] == "random":
                self.assertEqual(left, right)
            else:
                self.assertNotEqual(left["candidate"], right["candidate"])

    def test_deterministic_under_input_row_order(self):
        original = triples(8)
        shuffled = copy.deepcopy(original)
        random.Random(19).shuffle(shuffled)
        self.assertEqual(build_train_sets(original, seed=9), build_train_sets(shuffled, seed=9))
        self.assertNotEqual(build_train_sets(original, seed=9)[2]["hard_replacement_queries"], build_train_sets(original, seed=12)[2]["hard_replacement_queries"])

    def test_odd_query_is_removed_from_both_and_recorded(self):
        b, c, audit = build_train_sets(triples(5), seed=1)
        self.assertEqual(len(b), 8)
        self.assertEqual(len(c), 8)
        self.assertEqual(len(audit["dropped_for_even_budget"]), 1)
        dropped = audit["dropped_for_even_budget"][0]
        self.assertNotIn(dropped, {r["query_id"] for r in b + c})

    def test_query_limit_preserves_even_budget(self):
        b, c, audit = build_train_sets(triples(8), limit_queries=4)
        self.assertEqual(len(b), 8)
        self.assertEqual(sum(r["neg_type"] == "hard" for r in c), 2)
        with self.assertRaisesRegex(ValueError, "even integer"):
            build_train_sets(triples(8), limit_queries=3)

    def test_unverified_duplicate_and_incomplete_groups_rejected(self):
        source = triples(2)
        source[1]["verified"] = False
        with self.assertRaisesRegex(ValueError, "Unverified"):
            build_train_sets(source)
        b, _, _ = build_train_sets(source, allow_unverified=True)
        self.assertTrue(any(not r["verified"] for r in b))
        with self.assertRaisesRegex(ValueError, "exactly pos/random/hard"):
            build_train_sets(triples(2)[:-1])
        source = triples(2)
        source[2]["candidate"] = source[1]["candidate"]
        with self.assertRaisesRegex(ValueError, "identical"):
            build_train_sets(source)

    def test_split_identities_and_manifest_leakage_rejected(self):
        train = triples(2)
        val = [dict(train[0], query_id="another", example_id="another.pos")]
        with self.assertRaisesRegex(ValueError, "Image leakage"):
            check_example_splits({"train": train, "val": val})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, ids in {"train": "shared\na\n", "val": "shared\nb\n", "test": "c\n"}.items():
                (root / f"{split}_images.txt").write_text(ids)
            with self.assertRaisesRegex(ValueError, "identity leakage"):
                load_split_images(root)
        with self.assertRaisesRegex(ValueError, "outside its identity pool"):
            check_example_splits({"train": train}, {"train": {"notpresent"}})

    def test_paired_cli_writes_manifests_and_reproducible_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in triples(4)))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(train_sets_main(["--input", str(path), "--out", str(root / "out")]), 0)
            b = [json.loads(l) for l in (root / "out/train_b.jsonl").read_text().splitlines()]
            c = [json.loads(l) for l in (root / "out/train_c.jsonl").read_text().splitlines()]
            audit = json.loads((root / "out/train_pair_summary.json").read_text())
            self.assertEqual(len(b), len(c))
            self.assertEqual(audit["n_queries"], 4)
            self.assertTrue(all("paired_c_neg_type" in row for row in b + c))


if __name__ == "__main__":
    unittest.main()
