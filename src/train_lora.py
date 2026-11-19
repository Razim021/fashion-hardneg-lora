"""Train the paired B/C LoRA conditions, or validate a run without loading a model.

Run from the repository root, for example::

    python src/train_lora.py --config configs/cond_b.yaml --seed 0 --dry-run
    python src/train_lora.py --config configs/cond_c.yaml --seed 0 --max-steps 5

GPU libraries are imported only for an actual run. ``--dry-run`` performs data,
image, class-balance, split-leakage and output-path checks; it is not a training
benchmark and never reports estimated or simulated GPU measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any


# Both ``python src/train_lora.py`` and ``python -m src.train_lora`` are supported.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def group_training_rows(rows: list[dict], condition: str) -> dict[str, list[dict]]:
    """Reject generic three-example evaluation manifests and malformed pairs."""
    if condition not in {"B", "C"}:
        raise ValueError("Training condition must be B or C; condition A is untuned.")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["query_id"]].append(row)
    if not groups:
        raise ValueError("The training manifest is empty.")
    negatives = Counter()
    for qid, pair in groups.items():
        positives = [r for r in pair if r["label"] == "Yes" and r["neg_type"] == "pos"]
        negative = [r for r in pair if r["label"] == "No" and r["neg_type"] in {"random", "hard"}]
        if len(pair) != 2 or len(positives) != 1 or len(negative) != 1:
            raise ValueError(
                f"{qid}: expected exactly one positive and one selected negative. "
                "Use build_train_sets.py; do not train on the three-example eval manifest."
            )
        if len({(r["ref"], r["text"]) for r in pair}) != 1:
            raise ValueError(f"{qid}: paired examples have inconsistent reference/text.")
        if positives[0]["candidate"] == negative[0]["candidate"]:
            raise ValueError(f"{qid}: positive and negative use the same candidate.")
        negatives[negative[0]["neg_type"]] += 1
        paired_types = {r.get("paired_c_neg_type") for r in pair}
        if paired_types != {None}:
            if len(paired_types) != 1 or not paired_types <= {"random", "hard"}:
                raise ValueError(f"{qid}: inconsistent paired_c_neg_type metadata.")
            if condition == "C" and next(iter(paired_types)) != negative[0]["neg_type"]:
                raise ValueError(f"{qid}: C negative disagrees with paired_c_neg_type.")
    if condition == "B" and negatives["hard"]:
        raise ValueError("Condition B must contain only random negatives.")
    if condition == "C" and negatives["random"] != negatives["hard"]:
        raise ValueError("Condition C must have an exact 50/50 random/hard negative mix.")
    return dict(groups)


def select_training_queries(
    rows: list[dict], condition: str, limit: int | None, seed: int,
) -> list[dict]:
    """Limit whole, paired queries without changing the C treatment fraction.

    The builder annotates both B and C with ``paired_c_neg_type``. Stratifying by
    that common assignment means an identical seed/limit selects the same query
    IDs in both conditions. A legacy manifest may be used in full, but cannot be
    safely subsampled into a paired pilot without this metadata.
    """
    groups = group_training_rows(rows, condition)
    if limit is None:
        return list(rows)
    if limit < 2 or limit % 2:
        raise ValueError("--limit-queries must be an even integer of at least 2.")
    if not all(pair[0].get("paired_c_neg_type") in {"random", "hard"} for pair in groups.values()):
        raise ValueError("Paired query limiting needs paired_c_neg_type; rebuild with build_train_sets.py.")
    n = min(limit, len(groups))
    if n % 2:
        raise ValueError("Paired query limiting requires an even number of available queries.")
    strata: dict[str, list[str]] = {"random": [], "hard": []}
    for qid, pair in groups.items():
        strata[pair[0]["paired_c_neg_type"]].append(qid)
    if any(len(qids) < n // 2 for qids in strata.values()):
        raise ValueError("Paired C assignment cannot provide a balanced pilot subset.")
    rng = random.Random(seed)
    selected: set[str] = set()
    for key in ("random", "hard"):
        selected.update(rng.sample(sorted(strata[key]), n // 2))
    result = [row for row in rows if row["query_id"] in selected]
    group_training_rows(result, condition)
    return result


def training_counts(rows: list[dict]) -> dict[str, Any]:
    return {
        "queries": len({r["query_id"] for r in rows}),
        "examples": len(rows),
        "labels": dict(Counter(r["label"] for r in rows)),
        "negative_types": dict(Counter(r["neg_type"] for r in rows if r["label"] == "No")),
        "unverified_negatives": sum(r["label"] == "No" and r.get("verified") is not True for r in rows),
    }


def validate_training_settings(config: dict, condition: str) -> None:
    if config.get("prompt", {}).get("mask_prompt_in_loss", True) is not True:
        raise ValueError("prompt.mask_prompt_in_loss must be true for answer-only supervision.")
    expected = {"B": (1.0, 0.0), "C": (0.5, 0.5)}[condition]
    fractions = config.get("negatives", {})
    if fractions and (
        float(fractions.get("random_frac", -1)), float(fractions.get("hard_frac", -1))
    ) != expected:
        raise ValueError(f"Condition {condition} configuration has the wrong negative fractions.")
    if int(config.get("data", {}).get("negatives_per_query", 1)) != 1:
        raise ValueError("The paired experiment requires exactly one selected negative per query.")
    train = config.get("train", {})
    for key, default in (("per_device_batch_size", 1), ("grad_accum_steps", 16)):
        value = train.get(key, default)
        if isinstance(value, bool) or int(value) != float(value) or int(value) < 1:
            raise ValueError(f"train.{key} must be a positive integer.")
    if not math.isfinite(float(train.get("lr", 2e-4))) or float(train.get("lr", 2e-4)) <= 0:
        raise ValueError("train.lr must be finite and positive.")
    if not math.isfinite(float(train.get("epochs", 2))) or float(train.get("epochs", 2)) <= 0:
        raise ValueError("train.epochs must be finite and positive.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=Path, help="Override the selected condition's paired manifest.")
    parser.add_argument("--val", type=Path, help="Override validation manifest used for leakage checks.")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--max-steps", type=int, help="Positive optimizer-step limit for a real pilot run.")
    parser.add_argument("--limit-queries", type=int, help="Even paired query limit; never slices individual examples.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-unverified", action="store_true", help="Explicit preliminary-data exception; recorded in run metadata.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite-output-dir", action="store_true")
    parser.add_argument(
        "--device", choices=("cuda:0", "cpu"), default="cuda:0",
        help="Single-process device. Select a physical GPU with CUDA_VISIBLE_DEVICES; it appears as cuda:0.",
    )
    return parser


def _cli_path(value: Path | None, configured: str, resolve_path) -> Path:
    return value.expanduser().resolve() if value is not None else resolve_path(configured)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive.")
    if args.limit_queries is not None and (args.limit_queries < 2 or args.limit_queries % 2):
        parser.error("--limit-queries must be even and at least 2.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This implementation runs one GPU/process at a time; launch each paired seed separately.")

    from src.common import (
        assert_disjoint, check_images, check_split_image_pools, load_config, manifest_sha256,
        read_manifest, resolve_path, runtime_versions, write_json,
    )

    config = load_config(args.config)
    condition = str(config.get("condition", "")).upper()
    if condition not in {"B", "C"}:
        parser.error("Select configs/cond_b.yaml or configs/cond_c.yaml; only B/C are trainable.")
    validate_training_settings(config, condition)
    data = config.get("data", {})
    train_path = _cli_path(args.train, data.get(f"train_{condition.lower()}_manifest", f"examples/train_{condition.lower()}.jsonl"), resolve_path)
    val_path = _cli_path(args.val, data.get("val_manifest", "examples/val.jsonl"), resolve_path)
    image_dir = _cli_path(args.images, data.get("images", "data/fashioniq/images"), resolve_path)
    full_rows = read_manifest(train_path, allow_unverified=args.allow_unverified)
    group_training_rows(full_rows, condition)
    val_rows = read_manifest(val_path, allow_unverified=args.allow_unverified)
    assert_disjoint(full_rows, val_rows)
    checked_splits = {"val": str(val_path)}
    pool_rows = {"train": full_rows, "val": val_rows}
    test_path = resolve_path(data["test_manifest"]) if data.get("test_manifest") else None
    if test_path is not None and test_path.is_file():
        test_rows = read_manifest(test_path, allow_unverified=args.allow_unverified)
        assert_disjoint(full_rows, test_rows)
        assert_disjoint(val_rows, test_rows)
        checked_splits["test"] = str(test_path)
        pool_rows["test"] = test_rows
    checked_pools = check_split_image_pools(pool_rows, resolve_path(data["split_images_dir"])) if data.get("split_images_dir") else None
    rows = select_training_queries(full_rows, condition, args.limit_queries, args.seed)
    check_images(rows, image_dir)

    out = args.output_dir.expanduser().resolve() if args.output_dir else resolve_path(config.get("output_dir", f"outputs/cond_{condition.lower()}")) / f"seed_{args.seed}"
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output path is a file, not a directory: {out}")
    if out.exists() and any(out.iterdir()) and not args.overwrite_output_dir:
        raise ValueError(f"Output directory is not empty: {out}. Use a new path or --overwrite-output-dir.")
    train = config.get("train", {})
    configured_steps = int(train.get("max_steps", -1))
    max_steps = args.max_steps if args.max_steps is not None else configured_steps
    if max_steps == 0 or max_steps < -1:
        raise ValueError("train.max_steps must be -1 (epochs) or a positive integer.")
    # Store the actual CLI overrides, not just the original YAML placeholders.
    config.setdefault("train", {})["max_steps"] = max_steps
    config.setdefault("data", {}).update({
        f"train_{condition.lower()}_manifest": str(train_path),
        "val_manifest": str(val_path), "images": str(image_dir),
    })
    config["output_dir"] = str(out)
    config["seed"] = args.seed
    metadata: dict[str, Any] = {
        "condition": condition, "seed": args.seed,
        "model": config.get("model"), "model_revision": config.get("model_revision"),
        "processor_revision": config.get("processor_revision", config.get("model_revision")),
        "processor_use_fast": config.get("processor_use_fast", True),
        "image": config.get("image", {}), "lora": config.get("lora", {}),
        "train_config": config["train"], "config_file": str(args.config.resolve()),
        "train_manifest": str(train_path), "train_manifest_sha256": manifest_sha256(train_path),
        "val_manifest": str(val_path), "val_manifest_sha256": manifest_sha256(val_path),
        "checked_splits": checked_splits, "checked_image_pools": checked_pools, "images": str(image_dir),
        "allow_unverified": args.allow_unverified, "limit_queries": args.limit_queries,
        "data": training_counts(rows), "full_training_queries": len({r["query_id"] for r in full_rows}),
        "output_dir": str(out), "adapter_path": str(out / "adapter"),
        "max_steps_requested": max_steps, "versions": runtime_versions(),
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        print(json.dumps(metadata, indent=2, sort_keys=True))
        return 0

    import torch
    cuda = str(args.device).startswith("cuda")
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. --dry-run validates data without GPU dependencies.")
    if cuda and torch.cuda.device_count() != 1:
        parser.error(
            "Exactly one CUDA GPU must be visible for the paired training budget and "
            "Qwen image batching. Set CUDA_VISIBLE_DEVICES=<one physical GPU> before "
            "launching this command; that device will appear as cuda:0."
        )

    from transformers import Trainer, TrainingArguments, set_seed
    from src.modeling import (
        MatchingCollator, PROMPT, assert_trainable_parameters, load_runtime,
    )

    if cuda:
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        metadata["gpu"] = torch.cuda.get_device_name(device)
    else:
        metadata["gpu"] = None
    set_seed(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "effective_config.json", config)
    metadata["prompt_template"] = PROMPT
    metadata["device"] = args.device
    metadata["completed"] = False
    write_json(out / "run_metadata.json", metadata)
    if (out / "adapter").is_dir():
        # An explicit overwrite must not leave an old adapter looking like a
        # successfully completed new run when this run fails partway through.
        write_json(out / "adapter" / "run_metadata.json", metadata)
    started = perf_counter()
    try:
        model, processor = load_runtime(config, training=True, device=args.device)
        metadata["processor_class"] = type(processor).__name__
        metadata["image_processor_class"] = type(processor.image_processor).__name__
        metadata["trainable_parameters"] = assert_trainable_parameters(model)
        metadata["resolved_model_revision"] = getattr(model.config, "_commit_hash", None)
        collator = MatchingCollator(
            processor, image_dir, max_text_tokens=int(config.get("prompt", {}).get("max_text_tokens", 128)),
        )
        training_args = TrainingArguments(
            output_dir=str(out), overwrite_output_dir=args.overwrite_output_dir,
            per_device_train_batch_size=int(train.get("per_device_batch_size", 1)),
            gradient_accumulation_steps=int(train.get("grad_accum_steps", 16)),
            learning_rate=float(train.get("lr", 2e-4)),
            num_train_epochs=float(train.get("epochs", 2)), max_steps=max_steps,
            weight_decay=float(train.get("weight_decay", 0.0)),
            warmup_ratio=float(train.get("warmup_ratio", 0.0)),
            lr_scheduler_type=train.get("lr_scheduler_type", "linear"),
            optim=train.get("optimizer", "adamw_torch"),
            bf16=bool(train.get("bf16", True)) and cuda,
            fp16=False, use_cpu=not cuda,
            gradient_checkpointing=bool(train.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False, label_names=["labels"],
            eval_strategy="no", save_strategy="steps",
            save_steps=int(train.get("save_steps", 100)), save_total_limit=2,
            logging_steps=int(train.get("logging_steps", 1)), logging_first_step=True,
            seed=args.seed, data_seed=args.seed, report_to="none",
            dataloader_num_workers=0, dataloader_pin_memory=cuda,
            save_safetensors=True,
        )
        trainer = Trainer(
            model=model, args=training_args, train_dataset=rows,
            data_collator=collator, processing_class=processor,
        )
        metadata["model_setup_seconds"] = perf_counter() - started
        training_started = perf_counter()
        result = trainer.train()
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        training_seconds = perf_counter() - training_started
        steps = int(trainer.state.global_step)
        if steps < 1:
            raise RuntimeError("Training did not perform an optimizer step.")
        if max_steps > 0 and steps != max_steps:
            raise RuntimeError(f"Training stopped at {steps} optimizer steps; expected {max_steps}.")
        if not math.isfinite(float(result.training_loss)):
            raise RuntimeError("Training loss is not finite; no completed adapter was recorded.")
        adapter = out / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        processor.save_pretrained(adapter)
        trainer.save_state()
        metadata.update({
            "optimizer_steps": steps, "elapsed_seconds": round(elapsed, 4),
            "training_seconds": training_seconds,
            "seconds_per_optimizer_step": training_seconds / steps,
            "training_metrics": result.metrics,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3 if cuda else None,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3 if cuda else None,
            "completed": True,
        })
        # The adapter remains self-describing when copied to the evaluation host.
        write_json(out / "run_metadata.json", metadata)
        write_json(adapter / "run_metadata.json", metadata)
        print(json.dumps(metadata, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        metadata.update({"completed": False, "error_type": type(error).__name__, "error": str(error)})
        if cuda:
            metadata["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
        write_json(out / "failed_run.json", metadata)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
