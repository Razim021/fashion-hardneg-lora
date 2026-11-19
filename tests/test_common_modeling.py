import json
import tempfile
import unittest
from pathlib import Path

from src.common import assert_disjoint, check_images, check_split_image_pools, load_config, validate_manifest
from src.modeling import answer_only_sequences, answer_token_ids, render_prompt, assert_trainable_parameters


def example(q="q0", kind="pos", candidate="T0", verified=True):
    return {"example_id": q+"."+kind, "query_id": q, "ref": "R0", "candidate": candidate,
            "text": "is gray", "label": "Yes" if kind == "pos" else "No",
            "neg_type": kind, "verified": verified}


class ConfigAndManifestTests(unittest.TestCase):
    def test_recursive_include_merges_nested_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"base.yaml").write_text("train:\n  lr: 0.1\n  batch: 1\n", encoding="utf-8")
            (p/"cond.yaml").write_text("include: base.yaml\ntrain:\n  batch: 2\n", encoding="utf-8")
            self.assertEqual(load_config(p/"cond.yaml"), {"train": {"lr": 0.1, "batch": 2}})

    def test_include_cycle_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"a.yaml").write_text("include: b.yaml\n", encoding="utf-8")
            (p/"b.yaml").write_text("include: a.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cyclic"):
                load_config(p/"a.yaml")

    def test_missing_verified_is_not_human_review(self):
        row = example(kind="random", candidate="N0")
        del row["verified"]
        with self.assertRaisesRegex(ValueError, "Unverified"):
            validate_manifest([row])
        self.assertEqual(len(validate_manifest([row], allow_unverified=True)), 1)

    def test_ids_do_not_escape_image_directory(self):
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            validate_manifest([example(candidate="../secrets")])

    def test_split_checks_candidate_reference_crossing(self):
        train = [example()]
        val = [example(q="q2", candidate="R0")]
        val[0]["ref"] = "R2"
        with self.assertRaisesRegex(ValueError, "shared image"):
            assert_disjoint(train, val)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_manifest([example(), example()])

    def test_missing_image_report_is_actionable(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "2 missing"):
                check_images([example()], tmp)

    def test_repo_configs_share_training_hyperparameters(self):
        root=Path(__file__).resolve().parents[1]
        b,c=(load_config(root/"configs"/name) for name in ("cond_b.yaml","cond_c.yaml"))
        for key in ("model","model_revision","processor_revision","processor_use_fast","train","lora","image","prompt"):
            self.assertEqual(b[key], c[key], key)

    def test_reserved_test_images_block_training_without_test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, ids in {"train": "R0\nT0\n", "val": "R1\nT1\n", "test": "R2\nT2\n"}.items():
                (root / f"{split}_images.txt").write_text(ids, encoding="utf-8")
            # No test manifest is supplied; its reserved identities still count.
            with self.assertRaisesRegex(ValueError, "outside their reserved pool"):
                check_split_image_pools({"train": [example(candidate="T2")]}, root)

    def test_overlapping_reserved_pools_fail_before_manifest_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                (root / f"{split}_images.txt").write_text("shared\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pools overlap"):
                check_split_image_pools({}, root)

    def test_pool_provenance_includes_all_three_reserved_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                (root / f"{split}_images.txt").write_text(f"{split}_image\n", encoding="utf-8")
            metadata = check_split_image_pools({}, root)
            self.assertEqual(set(metadata), {"train", "val", "test"})
            self.assertEqual(metadata["test"]["images"], 1)
            self.assertEqual(len(metadata["test"]["sha256"]), 64)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return {"Yes":[7], "No":[8]}.get(text, list(range(len(text.split()))))


class FakeProcessor:
    tokenizer = FakeTokenizer()
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.messages = messages
        return "rendered"


class MaskTests(unittest.TestCase):
    def test_prompt_visual_tokens_and_padding_never_supervised(self):
        result = answer_only_sequences([[0, 90, 91], [20, 21, 22]], [[0,1,1],[1,1,1]],
                                       [[7],[8]], eos_token_id=9,pad_token_id=0)
        self.assertEqual(result["input_ids"], [[90,91,7,9,0],[20,21,22,8,9]])
        self.assertEqual(result["labels"], [[-100,-100,7,9,-100],[-100,-100,-100,8,9]])
        self.assertEqual(result["attention_mask"][0], [1,1,1,1,0])

    def test_multi_token_answers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "one Yes/No"):
            answer_only_sequences([[20]],[[1]],[[7,8]],9,0)

    def test_two_images_reference_then_candidate_in_prompt(self):
        processor=FakeProcessor()
        self.assertEqual(render_prompt(processor, "is gray"), "rendered")
        content=processor.messages[0]["content"]
        self.assertEqual([x["type"] for x in content], ["image","image","text"])
        self.assertIn("first image is the reference",content[2]["text"])

    def test_request_is_not_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            render_prompt(FakeProcessor(), "too many tokens", max_text_tokens=2)

    def test_distinct_single_answers(self):
        self.assertEqual(answer_token_ids(FakeTokenizer()), (7,8))

    def test_vision_parameters_cannot_accidentally_train(self):
        class Parameter:
            requires_grad=True
            def numel(self):return 16
        class Model:
            def named_parameters(self):
                return [("base_model.model.visual.attn.lora_A.weight",Parameter())]
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            assert_trainable_parameters(Model())


if __name__ == "__main__":
    unittest.main()
