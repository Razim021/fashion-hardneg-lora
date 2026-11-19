import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.eval import (
    adapter_fingerprint, align_scores_with_manifest, build_parser,
    calibration_artifact, canonical_manifest_hash, load_scored_csv,
    prepare_run, run, validate_calibration,
)


def examples(prefix="V", verified=True):
    return [
        {
            "example_id": f"{prefix}.{kind}", "query_id": f"{prefix}_query",
            "ref": f"{prefix}_ref", "candidate": f"{prefix}_{kind}",
            "text": "is gray", "label": "Yes" if kind == "pos" else "No",
            "neg_type": kind, "contradiction_type": "" if kind == "pos" else "color",
            "verified": True if kind == "pos" else verified,
            "score": score,
        }
        for kind, score in (("pos", 0.8), ("random", 0.2), ("hard", 0.6))
    ]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.config = self.root / "config.yaml"
        self.config.write_text(json.dumps({
            "model": "Qwen/Qwen2.5-VL-3B-Instruct", "model_revision": "test-revision",
            "processor_use_fast": True,
            "data": {
                "val_manifest": str(self.root / "val.jsonl"),
                "test_manifest": str(self.root / "test.jsonl"),
            },
            "eval": {"bootstrap_samples": 0, "score_mode": "raw"},
        }))
        self.val_rows = examples("V")
        self.test_rows = examples("T")
        self.val_scores = self.root / "val_scores.csv"
        self.test_scores = self.root / "test_scores.csv"
        write_csv(self.val_scores, self.val_rows)
        write_csv(self.test_scores, self.test_rows)
        for name, rows in (("val", self.val_rows), ("test", self.test_rows)):
            (self.root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def tearDown(self):
        self.directory.cleanup()

    def args(self, *arguments):
        return build_parser().parse_args([
            "--config", str(self.config), "--out", str(self.root / "output"),
            *map(str, arguments),
        ])

    def fit_val(self, **kwargs):
        arguments = ["--scores-csv", self.val_scores, "--out", self.root / "val_output"]
        arguments += kwargs.pop("extra", [])
        return run(self.args(*arguments))

    def test_offline_validation_calibration_and_frozen_test_threshold(self):
        measured = self.fit_val()
        self.assertEqual(measured["macro_f1"], 1.0)
        self.assertEqual(measured["threshold"], 0.8)
        artifact = self.root / "val_output" / "threshold.json"
        stored = json.loads(artifact.read_text())
        self.assertEqual(stored["source_split"], "val")
        # On test .7 would be optimal, but test must retain the validation threshold .8.
        self.test_rows[0]["score"] = 0.7
        write_csv(self.test_scores, self.test_rows)
        tested = run(self.args(
            "--split", "test", "--scores-csv", self.test_scores,
            "--threshold-file", artifact, "--out", self.root / "test_output",
        ))
        self.assertEqual(tested["threshold"], 0.8)
        self.assertEqual(tested["accuracy"], 2 / 3)
        self.assertEqual(tested["threshold_source"], "val_artifact")
        self.assertFalse((self.root / "test_output" / "threshold.json").exists())

    def test_test_never_accepts_float_or_missing_threshold(self):
        for extra in ([], ["--threshold", "0.5"]):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "threshold-file"):
                prepare_run(self.args("--split", "test", "--scores-csv", self.test_scores, *extra))

    def test_calibration_rejects_scoring_changes_and_overlapping_splits(self):
        self.fit_val()
        artifact = self.root / "val_output" / "threshold.json"
        with self.assertRaisesRegex(ValueError, "identity"):
            prepare_run(self.args(
                "--split", "test", "--scores-csv", self.test_scores,
                "--threshold-file", artifact, "--score-mode", "yes-no",
            ))
        with self.assertRaisesRegex(ValueError, "queries overlap"):
            prepare_run(self.args(
                "--split", "test", "--scores-csv", self.val_scores, "--threshold-file", artifact,
            ))
        same_images = examples("T")
        same_images[0]["candidate"] = self.val_rows[0]["candidate"]
        write_csv(self.test_scores, same_images)
        with self.assertRaisesRegex(ValueError, "image IDs overlap"):
            prepare_run(self.args(
                "--split", "test", "--scores-csv", self.test_scores, "--threshold-file", artifact,
            ))

    def test_smoke_and_fixed_val_checks_do_not_create_calibration(self):
        smoke = run(self.args("--scores-csv", self.val_scores, "--limit", 1))
        self.assertTrue(smoke["smoke_test"])
        self.assertNotIn("macro_f1", smoke)
        self.assertFalse((self.root / "output" / "threshold.json").exists())
        fixed = run(self.args(
            "--scores-csv", self.val_scores, "--threshold", "0.5", "--overwrite-output-dir",
        ))
        self.assertEqual(fixed["threshold_source"], "explicit_val")
        self.assertFalse((self.root / "output" / "threshold.json").exists())

    def test_successful_overwrite_smoke_removes_old_threshold_artifact(self):
        self.fit_val()
        artifact = self.root / "val_output" / "threshold.json"
        self.assertTrue(artifact.exists())
        run(self.args(
            "--scores-csv", self.val_scores, "--limit", 1,
            "--out", artifact.parent, "--overwrite-output-dir",
        ))
        self.assertFalse(artifact.exists())

    def test_output_must_not_overwrite_input_artifacts(self):
        self.fit_val()
        artifact = self.root / "val_output" / "threshold.json"
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            prepare_run(self.args(
                "--split", "test", "--scores-csv", self.test_scores,
                "--threshold-file", artifact, "--out", artifact.parent, "--overwrite-output-dir",
            ))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.fit_val()

    def test_unverified_negatives_require_explicit_preliminary_override(self):
        write_csv(self.val_scores, examples("V", verified=False))
        with self.assertRaisesRegex(ValueError, "Unverified negative"):
            self.fit_val()
        measured = self.fit_val(extra=["--allow-unverified"])
        self.assertEqual(measured["unverified_negative_examples"], 2)
        artifact = self.root / "val_output" / "threshold.json"
        with self.assertRaisesRegex(ValueError, "Calibration used unverified"):
            prepare_run(self.args(
                "--split", "test", "--scores-csv", self.test_scores, "--threshold-file", artifact,
            ))

    def test_scores_must_match_associated_manifest(self):
        changed = examples("V")
        changed[1]["candidate"] = "V_replacement"
        write_csv(self.val_scores, changed)
        with self.assertRaisesRegex(ValueError, "does not match manifest"):
            prepare_run(self.args(
                "--scores-csv", self.val_scores, "--manifest", self.root / "val.jsonl",
            ))

    def test_condition_and_incomplete_adapter_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires --adapter"):
            prepare_run(self.args("--scores-csv", self.val_scores, "--condition", "B"))
        adapter = self.root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": "Qwen/Qwen2.5-VL-3B-Instruct",
        }))
        (adapter / "adapter_model.safetensors").write_bytes(b"test weights, never loaded")
        (adapter / "run_metadata.json").write_text(json.dumps({"completed": False}))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            prepare_run(self.args(
                "--scores-csv", self.val_scores, "--condition", "B", "--adapter", adapter,
            ))

    def test_adapter_content_change_invalidates_calibration(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": "Qwen/Qwen2.5-VL-3B-Instruct",
        }))
        weights = adapter / "adapter_model.safetensors"
        weights.write_bytes(b"first test weights, never loaded")
        run(self.args(
            "--scores-csv", self.val_scores, "--condition", "B", "--adapter", adapter,
            "--out", self.root / "adapter_val",
        ))
        artifact = self.root / "adapter_val" / "threshold.json"
        weights.write_bytes(b"second test weights, never loaded")
        with self.assertRaisesRegex(ValueError, "identity"):
            prepare_run(self.args(
                "--split", "test", "--scores-csv", self.test_scores, "--condition", "B",
                "--adapter", adapter, "--threshold-file", artifact,
            ))

    def test_dry_run_does_not_write_or_load_model(self):
        measured = run(self.args("--scores-csv", self.val_scores, "--dry-run"))
        self.assertTrue(measured["dry_run"])
        self.assertFalse((self.root / "output").exists())

    def test_known_test_manifest_cannot_be_used_as_validation(self):
        with self.assertRaisesRegex(ValueError, "Configured test manifest"):
            prepare_run(self.args(
                "--scores-csv", self.test_scores, "--manifest", self.root / "test.jsonl",
            ))

    def test_probability_column_respects_score_mode(self):
        rows = examples("V")
        for row in rows:
            row.update(p_yes=0.1, p_no=0.3, p_yes_given_yes_no=0.25, score=0.99)
        write_csv(self.val_scores, rows)
        raw = load_scored_csv(self.val_scores, "raw")
        conditional = load_scored_csv(self.val_scores, "yes-no")
        self.assertEqual(raw[0]["score"], 0.1)
        self.assertEqual(conditional[0]["score"], 0.25)


if __name__ == "__main__":
    unittest.main()
