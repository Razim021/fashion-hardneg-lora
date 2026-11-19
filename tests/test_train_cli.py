"""CPU-only checks for paired training selection and CLI invariants."""
import subprocess
import sys
import unittest
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from PIL import Image

from src.train_lora import (
    group_training_rows, select_training_queries, training_counts,
    validate_training_settings, main,
)


def paired(condition="C", n=8):
    rows = []
    for i in range(n):
        c_type = "random" if i < n // 2 else "hard"
        neg = c_type if condition == "C" else "random"
        base = {"query_id": f"q{i}", "ref": f"ref{i}", "text": "make it blue",
                "paired_c_neg_type": c_type, "verified": True}
        rows.extend([
            {**base, "example_id": f"q{i}.pos", "label": "Yes", "neg_type": "pos", "candidate": f"pos{i}"},
            {**base, "example_id": f"q{i}.{neg}", "label": "No", "neg_type": neg, "candidate": f"neg{i}"},
        ])
    return rows


class TrainingSelectionTests(unittest.TestCase):
    def test_condition_b_only_random(self):
        self.assertEqual(len(group_training_rows(paired("B"), "B")), 8)
        with self.assertRaisesRegex(ValueError, "only random"):
            group_training_rows(paired("C"), "B")

    def test_three_example_eval_manifest_rejected(self):
        rows = paired()
        rows.append({**rows[1], "example_id": "extra", "neg_type": "hard"})
        with self.assertRaisesRegex(ValueError, "exactly one positive"):
            group_training_rows(rows, "C")

    def test_unbalanced_c_rejected(self):
        rows = paired()
        rows[-1]["neg_type"] = "random"
        rows[-1]["paired_c_neg_type"] = "random"
        rows[-2]["paired_c_neg_type"] = "random"
        with self.assertRaisesRegex(ValueError, "50/50"):
            group_training_rows(rows, "C")

    def test_limit_selects_whole_queries_and_same_bc_ids(self):
        b = select_training_queries(paired("B"), "B", 4, 7)
        c = select_training_queries(paired("C"), "C", 4, 7)
        self.assertEqual(len(b), 8)
        self.assertEqual({r["query_id"] for r in b}, {r["query_id"] for r in c})
        self.assertEqual(training_counts(c)["negative_types"], {"random": 2, "hard": 2})
        self.assertEqual(c, select_training_queries(paired("C"), "C", 4, 7))

    def test_odd_or_too_small_limit_rejected(self):
        for n in (1, 3, -2):
            with self.assertRaisesRegex(ValueError, "even"):
                select_training_queries(paired(), "C", n, 0)

    def test_missing_pair_metadata_rejected_for_limited_pilot(self):
        rows = paired()
        for row in rows:
            row.pop("paired_c_neg_type")
        with self.assertRaisesRegex(ValueError, "paired_c_neg_type"):
            select_training_queries(rows, "C", 4, 0)
        self.assertEqual(len(select_training_queries(rows, "C", None, 0)), 16)

    def test_bad_pair_metadata_rejected(self):
        rows = paired()
        rows[0]["paired_c_neg_type"] = "hard"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            group_training_rows(rows, "C")

    def test_settings_validate_budget_and_fraction(self):
        validate_training_settings({"train": {"lr": "2e-4"}, "negatives": {"random_frac": 0.5, "hard_frac": 0.5}}, "C")
        for train in ({"lr": 0}, {"lr": float("nan")}, {"epochs": 0}, {"per_device_batch_size": 1.5}):
            with self.assertRaises(ValueError):
                validate_training_settings({"train": train}, "C")
        with self.assertRaisesRegex(ValueError, "fractions"):
            validate_training_settings({"negatives": {"random_frac": 1, "hard_frac": 0}}, "C")
        with self.assertRaisesRegex(ValueError, "answer-only"):
            validate_training_settings({"prompt": {"mask_prompt_in_loss": False}}, "C")

    def test_help_does_not_import_gpu_stack(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "src/train_lora.py", "--help"], cwd=root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--dry-run", result.stdout)
        self.assertIn("--limit-queries", result.stdout)


class TrainingDryRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.train = paired("C", 4)
        self.val = [
            {"example_id": "val.pos", "query_id": "val", "ref": "valref", "candidate": "valpos",
             "text": "blue", "label": "Yes", "neg_type": "pos", "verified": True},
            {"example_id": "val.random", "query_id": "val", "ref": "valref", "candidate": "valneg",
             "text": "blue", "label": "No", "neg_type": "random", "verified": True},
        ]
        self.train_path, self.val_path = self.root / "train.jsonl", self.root / "val.jsonl"
        self.output = self.root / "output"
        self.config = self.root / "config.yaml"
        self.config.write_text(yaml.safe_dump({
            "condition": "C", "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "data": {"train_c_manifest": str(self.train_path), "val_manifest": str(self.val_path),
                     "images": str(self.images), "negatives_per_query": 1},
            "train": {"lr": 2e-4}, "output_dir": str(self.output),
            "negatives": {"random_frac": 0.5, "hard_frac": 0.5},
        }))
        for row in self.train + self.val:
            for key in ("ref", "candidate"):
                Image.new("RGB", (16, 16), "white").save(self.images / (row[key] + ".jpg"))
        self.write_manifests()

    def write_manifests(self):
        for path, rows in ((self.train_path, self.train), (self.val_path, self.val)):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def dry_run(self, *extra):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["--config", str(self.config), "--seed", "0", "--dry-run", *extra])
        self.assertEqual(result, 0)
        return json.loads(output.getvalue())

    def test_dry_run_validates_real_images_and_creates_no_output(self):
        meta = self.dry_run("--limit-queries", "2", "--max-steps", "3")
        self.assertFalse(self.output.exists())
        self.assertTrue(meta["dry_run"])
        self.assertEqual(meta["data"]["queries"], 2)
        self.assertEqual(meta["data"]["negative_types"], {"random": 1, "hard": 1})
        self.assertEqual(meta["max_steps_requested"], 3)
        self.assertEqual(len(meta["train_manifest_sha256"]), 64)
        self.assertNotIn("peak_allocated_gib", meta)

    def test_unverified_default_rejected_and_explicit_exception_recorded(self):
        self.train[1]["verified"] = False
        self.write_manifests()
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.dry_run()
        meta = self.dry_run("--allow-unverified")
        self.assertTrue(meta["allow_unverified"])
        self.assertEqual(meta["data"]["unverified_negatives"], 1)

    def test_cross_split_image_leakage_rejected(self):
        self.val[0]["candidate"] = self.train[0]["candidate"]
        self.write_manifests()
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            self.dry_run()

    def test_missing_image_rejected_before_loading_weights(self):
        (self.images / (self.train[0]["candidate"] + ".jpg")).unlink()
        with self.assertRaisesRegex(ValueError, "Image preflight"):
            self.dry_run()

    def test_existing_output_refused(self):
        seeded_output = self.output / "seed_0"
        seeded_output.mkdir(parents=True)
        (seeded_output / "existing").write_text("keep")
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.dry_run()
        self.dry_run("--overwrite-output-dir")
        self.assertEqual((seeded_output / "existing").read_text(), "keep")

    def test_output_file_reports_clear_error(self):
        destination = self.root / "file.txt"
        destination.write_text("keep")
        with self.assertRaisesRegex(ValueError, "not a directory"):
            self.dry_run("--output-dir", str(destination))

    def test_multiple_visible_gpus_rejected_before_model_or_output_creation(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 2,
        ))
        error = io.StringIO()
        # This exercises the real CLI after all manifest/image preflights. No
        # transformers import or torch.device access should happen on rejection.
        with patch.dict(sys.modules, {"torch": fake_torch}), \
                patch("src.modeling.load_runtime") as load, redirect_stderr(error):
            with self.assertRaises(SystemExit) as stopped:
                main(["--config", str(self.config), "--device", "cuda:0"])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("Exactly one CUDA GPU", error.getvalue())
        self.assertIn("CUDA_VISIBLE_DEVICES", error.getvalue())
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_dry_run_does_not_require_single_visible_gpu(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 4,
        ))
        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = self.dry_run()
        self.assertTrue(result["dry_run"])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
