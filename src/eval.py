"""Evaluate A/B/C with validation-only calibration and a locked test threshold.

The default score is the next-token, full-vocabulary P(Yes), matching the
Baseline A handoff. Use --scores-csv to recompute metrics without a GPU.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (
    check_images,
    check_split_image_pools,
    load_config,
    manifest_sha256,
    read_manifest,
    resolve_path,
    runtime_versions,
    validate_manifest,
    write_json,
)
from src.metrics import compute_metrics, fit_threshold, predictions_at_threshold, query_bootstrap_ci


IDENTITY_FIELDS = (
    "example_id", "query_id", "ref", "candidate", "text", "label", "neg_type",
    "contradiction_type", "verified",
)


def _hash_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def canonical_manifest_hash(rows: list[dict]) -> str:
    return _hash_json([
        {key: row.get(key) for key in IDENTITY_FIELDS}
        for row in sorted(rows, key=lambda row: row["example_id"])
    ])


def adapter_fingerprint(path: Path | None, config: dict) -> str | None:
    if path is None:
        return None
    path = path.resolve()
    config_file = path / "adapter_config.json"
    weights = sorted(path.glob("adapter_model*"))
    weights = [weight for weight in weights if weight.is_file()]
    if not config_file.is_file() or not weights:
        raise ValueError("Adapter directory needs adapter_config.json and adapter_model weights.")
    metadata_file = path / "run_metadata.json"
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("completed") is False:
            raise ValueError("Adapter training run is incomplete; refusing leftover weights.")
        if metadata.get("model_revision") and metadata["model_revision"] != config.get("model_revision"):
            raise ValueError("Adapter training metadata uses a different model revision.")
    adapter_config = json.loads(config_file.read_text(encoding="utf-8"))
    base_model = adapter_config.get("base_model_name_or_path")
    if base_model and base_model != config["model"]:
        raise ValueError("Adapter base model does not match the evaluation config.")
    revision = adapter_config.get("revision")
    if revision and revision != config.get("model_revision"):
        raise ValueError("Adapter base revision does not match the evaluation config.")
    digest = hashlib.sha256()
    for file in [config_file, *weights]:
        digest.update(file.name.encode("utf-8"))
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def scoring_identity(
    config: dict, condition: str, adapter: Path | None, score_mode: str, device: str = "cuda:0"
) -> dict:
    # modeling has no heavy imports until a real model is loaded.
    from src.modeling import PROMPT, prompt_sha256

    if not config.get("model_revision"):
        raise ValueError("model_revision must be pinned before calibration or evaluation.")

    if adapter is not None and (adapter / "run_metadata.json").is_file():
        metadata = json.loads((adapter / "run_metadata.json").read_text(encoding="utf-8"))
        if metadata.get("condition") and metadata["condition"] != condition:
            raise ValueError("Adapter was trained for a different condition.")
        if metadata.get("prompt_template") and metadata["prompt_template"] != PROMPT:
            raise ValueError("Adapter training used a different matching prompt.")

    return {
        "model": config["model"],
        "model_revision": config.get("model_revision"),
        "processor_revision": config.get("processor_revision") or config.get("model_revision"),
        "processor_use_fast": config.get("processor_use_fast", True),
        "max_pixels_per_image": config.get("image", {}).get("max_pixels", 200704),
        "max_text_tokens": config.get("prompt", {}).get("max_text_tokens", 128),
        "prompt_sha256": prompt_sha256(),
        "score_mode": score_mode,
        "runtime_dtype": "bfloat16" if str(device).startswith("cuda") and config.get("train", {}).get("bf16", True) else "float32",
        "load_in_4bit": bool(config.get("train", {}).get("load_in_4bit", False)),
        "attention_implementation": "sdpa",
        "condition": condition,
        "adapter_sha256": adapter_fingerprint(adapter, config),
    }


def validate_evaluation_groups(rows: list[dict]) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["query_id"]].append(row)
    for query_id, examples in grouped.items():
        counts = Counter(row["neg_type"] for row in examples)
        if counts != {"pos": 1, "random": 1, "hard": 1}:
            raise ValueError(
                f"Evaluation query {query_id} needs one positive, one random and one hard example; "
                f"found {dict(counts)}. Build the shared evaluation manifest first."
            )


def load_scored_csv(path: Path, score_mode: str, allow_unverified: bool = False) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        # Predictions belong to a particular threshold and must be recomputed.
        row.pop("prediction", None)
        verified = row.get("verified")
        if isinstance(verified, str):
            if verified.lower() not in {"true", "false"}:
                raise ValueError("CSV verified values must be True or False.")
            row["verified"] = verified.lower() == "true"
        if score_mode == "raw" and row.get("p_yes") not in {None, ""}:
            score = row["p_yes"]
        elif score_mode == "yes-no" and row.get("p_yes_given_yes_no") not in {None, ""}:
            score = row["p_yes_given_yes_no"]
        elif score_mode == "yes-no" and row.get("p_yes") and row.get("p_no"):
            yes, no = float(row["p_yes"]), float(row["p_no"])
            if yes + no <= 0:
                raise ValueError("P(Yes) + P(No) must be positive.")
            score = yes / (yes + no)
        else:
            score = row.get("score")
        try:
            row["score"] = float(score)
        except (ValueError, TypeError) as error:
            raise ValueError("CSV needs a numeric score or probability columns for the score mode.") from error
        for name in ("p_yes", "p_no", "p_yes_given_yes_no"):
            if row.get(name) not in {None, ""}:
                row[name] = float(row[name])
    rows = validate_manifest(rows, allow_unverified=allow_unverified)
    # Validate finite probabilities before any calibration/output is attempted.
    compute_metrics(rows, 0.5)
    return rows


def align_scores_with_manifest(scored: list[dict], manifest: list[dict]) -> list[dict]:
    by_id = {row["example_id"]: row for row in scored}
    if len(by_id) != len(scored):
        raise ValueError("Scores CSV contains duplicate example IDs.")
    expected = {row["example_id"] for row in manifest}
    if set(by_id) != expected:
        raise ValueError("Scores CSV and manifest must have exactly the same example IDs.")
    aligned = []
    for row in manifest:
        score_row = by_id[row["example_id"]]
        for field in IDENTITY_FIELDS:
            # Empty contradiction strings are equivalent to omitted optional strings.
            if field == "contradiction_type":
                equal = (score_row.get(field) or "") == (row.get(field) or "")
            else:
                equal = score_row.get(field) == row.get(field)
            if not equal:
                raise ValueError(f"Scores CSV does not match manifest: {row['example_id']} / {field}.")
        aligned.append({**row, **{
            key: value for key, value in score_row.items()
            if key in {"score", "p_yes", "p_no", "p_yes_given_yes_no"}
        }})
    return aligned


def calibration_artifact(rows: list[dict], threshold: float, identity: dict, source_hash: str) -> dict:
    return {
        "schema_version": 1,
        "source_split": "val",
        "fit_method": "val_macro_f1_higher_threshold_tie",
        "threshold": float(threshold),
        "scoring_identity": identity,
        "calibration_manifest_sha256": canonical_manifest_hash(rows),
        "calibration_source_sha256": source_hash,
        "calibration_n_examples": len(rows),
        "unverified_negative_examples": sum(row["label"] == "No" and row.get("verified") is not True for row in rows),
        "calibration_query_ids": sorted({row["query_id"] for row in rows}),
        "calibration_image_ids": sorted({row[key] for row in rows for key in ("ref", "candidate")}),
    }


def validate_calibration(artifact: dict, identity: dict, test_rows: list[dict]) -> float:
    if (
        not isinstance(artifact, dict)
        or artifact.get("schema_version") != 1
        or artifact.get("source_split") != "val"
        or artifact.get("fit_method") != "val_macro_f1_higher_threshold_tie"
    ):
        raise ValueError("Test requires a threshold artifact fitted on the full validation split.")
    if artifact.get("scoring_identity") != identity:
        raise ValueError("Threshold scoring identity differs from this model/adapter/prompt/score mode.")
    try:
        threshold = float(artifact["threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Threshold artifact needs a finite numeric threshold.") from error
    if not math.isfinite(threshold):
        raise ValueError("Threshold artifact needs a finite numeric threshold.")
    val_queries = set(artifact.get("calibration_query_ids", []))
    val_images = set(artifact.get("calibration_image_ids", []))
    if not val_queries or not val_images or not artifact.get("calibration_manifest_sha256"):
        raise ValueError("Threshold artifact is missing validation split provenance.")
    if val_queries & {row["query_id"] for row in test_rows}:
        raise ValueError("Test queries overlap the threshold-calibration validation split.")
    if val_images & {row[key] for row in test_rows for key in ("ref", "candidate")}:
        raise ValueError("Test image IDs overlap the threshold-calibration validation split.")
    if canonical_manifest_hash(test_rows) == artifact["calibration_manifest_sha256"]:
        raise ValueError("The test data is the threshold-calibration validation data.")
    return threshold


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/common.yaml"))
    parser.add_argument("--condition", choices=("A", "B", "C"))
    parser.add_argument("--adapter", type=Path, help="Saved local PEFT adapter directory; required for B/C.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, help="Smoke test only; no fitting or formal metrics.")
    parser.add_argument("--scores-csv", type=Path, help="Recompute recorded scores without loading a model.")
    parser.add_argument("--score-mode", choices=("raw", "yes-no"))
    threshold = parser.add_mutually_exclusive_group()
    threshold.add_argument("--threshold", type=float, help="Fixed-threshold validation check, not test calibration.")
    threshold.add_argument("--threshold-file", type=Path, help="Validation-fitted artifact; mandatory for test.")
    parser.add_argument("--bootstrap-samples", type=int)
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed.")
    parser.add_argument("--allow-unverified", action="store_true", help="Explicit preliminary-data override; recorded in metrics.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and configuration without model/GPU or writes.")
    parser.add_argument("--overwrite-output-dir", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    return parser


def prepare_run(args: argparse.Namespace) -> dict:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")
    if args.threshold is not None and not math.isfinite(args.threshold):
        raise ValueError("--threshold must be finite.")
    if args.split == "test" and args.threshold_file is None:
        raise ValueError("Test requires --threshold-file from a complete validation run; test never fits thresholds.")
    if args.split == "val" and args.threshold_file is not None:
        raise ValueError("--threshold-file is for locked test evaluation; use --threshold for a fixed val check.")
    config = load_config(args.config)
    condition = args.condition or config.get("condition", "A")
    if condition not in {"A", "B", "C"}:
        raise ValueError("Evaluation condition must be A, B or C.")
    if condition in {"B", "C"} and args.adapter is None:
        raise ValueError("B/C evaluation requires --adapter.")
    if condition == "A" and args.adapter is not None:
        raise ValueError("Condition A evaluates the untuned base model and cannot use --adapter.")
    score_mode = args.score_mode or config.get("eval", {}).get("score_mode", "raw")
    if score_mode not in {"raw", "yes-no"}:
        raise ValueError("eval.score_mode must be raw or yes-no.")
    samples = args.bootstrap_samples
    if samples is None:
        samples = config.get("eval", {}).get("bootstrap_samples", 1000)
    if not isinstance(samples, int) or samples < 0:
        raise ValueError("--bootstrap-samples must be a nonnegative integer.")
    data = config.get("data", {})
    manifest_path = args.manifest
    if manifest_path is None and args.scores_csv is None:
        key = f"{args.split}_manifest"
        if not data.get(key):
            raise ValueError(f"Config needs data.{key}, or pass --manifest.")
        manifest_path = resolve_path(data[key])
    if manifest_path is not None:
        manifest_path = manifest_path.resolve()
        configured_test = resolve_path(data["test_manifest"]) if data.get("test_manifest") else None
        if args.split == "val" and configured_test is not None and manifest_path == configured_test.resolve():
            raise ValueError("Configured test manifest cannot be used to fit a validation threshold.")
        rows = read_manifest(manifest_path, allow_unverified=args.allow_unverified)
    else:
        rows = None
    if args.scores_csv is not None:
        scored = load_scored_csv(args.scores_csv, score_mode, args.allow_unverified)
        rows = align_scores_with_manifest(scored, rows) if rows is not None else scored
        source_hash = manifest_sha256(args.scores_csv)
    else:
        source_hash = manifest_sha256(manifest_path)
    validate_evaluation_groups(rows)
    split_image_pools = None
    if data.get("split_images_dir"):
        split_image_pools = check_split_image_pools(
            {args.split: rows}, resolve_path(data["split_images_dir"])
        )
    identity = scoring_identity(config, condition, args.adapter, score_mode, args.device)
    threshold = args.threshold
    threshold_metadata = None
    if args.threshold_file is not None:
        threshold_metadata = json.loads(args.threshold_file.read_text(encoding="utf-8"))
        threshold = validate_calibration(threshold_metadata, identity, rows)
        if threshold_metadata.get("unverified_negative_examples", 0) and not args.allow_unverified:
            raise ValueError("Calibration used unverified negatives; pass --allow-unverified only for preliminary work.")
    image_dir = args.images or resolve_path(data.get("images", "data/fashioniq/images"))
    if args.scores_csv is None:
        check_images(rows, image_dir)
    selected_rows = rows[:args.limit] if args.limit is not None else rows
    output = args.out or resolve_path(f"results/cond_{condition.lower()}/{args.split}")
    for input_path, output_name in ((args.scores_csv, "scores.csv"), (args.threshold_file, "threshold.json")):
        if input_path is not None and input_path.resolve() == (output / output_name).resolve():
            raise ValueError("Evaluation output would overwrite an input scores/calibration artifact; choose a new --out.")
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"Output path is not a directory: {output}.")
        if any(output.iterdir()) and not args.overwrite_output_dir:
            raise ValueError(f"Output directory is nonempty: {output}; choose a new --out.")
    return {
        "config": config, "condition": condition, "score_mode": score_mode,
        "rows": selected_rows, "full_manifest_rows": rows,
        "manifest_path": manifest_path, "source_hash": source_hash,
        "identity": identity, "threshold": threshold,
        "threshold_metadata": threshold_metadata, "image_dir": image_dir,
        "output": output, "bootstrap_samples": samples,
        "split_image_pools": split_image_pools,
    }


def _write_scores(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict:
    prepared = prepare_run(args)
    config = prepared["config"]
    rows = prepared["rows"]
    summary = {
        "condition": prepared["condition"], "split": args.split,
        "n_examples": len(rows), "n_queries": len({row["query_id"] for row in rows}),
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "score_mode": prepared["score_mode"], "smoke_test": args.limit is not None,
        "allow_unverified": args.allow_unverified,
        "unverified_negative_examples": sum(row["label"] == "No" and row.get("verified") is not True for row in rows),
        "manifest_file": str(prepared["manifest_path"]) if prepared["manifest_path"] else None,
        "manifest_sha256": canonical_manifest_hash(prepared["full_manifest_rows"]),
        "source_sha256": prepared["source_hash"],
        "scores_file": str(args.scores_csv) if args.scores_csv else None,
        "scoring_identity": prepared["identity"], "versions": runtime_versions(),
        "split_image_pools": prepared["split_image_pools"],
    }
    if args.dry_run:
        return {**summary, "dry_run": True, "output": str(prepared["output"])}
    runtime = {"scoring_source": "offline_csv", "gpu": None}
    started = perf_counter()
    if args.scores_csv is None:
        from src.modeling import load_runtime, score_examples

        model, processor = load_runtime(
            config, adapter=args.adapter, training=False, device=args.device
        )
        import torch

        if str(args.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(args.device)
        started = perf_counter()  # Separate scoring time from model-load time, as in baseline A.
        rows = score_examples(
            model, processor, rows, prepared["image_dir"],
            score_mode=prepared["score_mode"],
            max_text_tokens=config.get("prompt", {}).get("max_text_tokens", 128),
        )
        runtime = {
            "scoring_source": "model", "device": args.device,
            "processor_class": type(processor).__name__,
            "image_processor_class": type(processor.image_processor).__name__,
            "gpu": torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else None,
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated(args.device) / 1024**3
                if str(args.device).startswith("cuda") else None
            ),
            "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        }
    measured = {**summary, **runtime, "scoring_seconds": perf_counter() - started, "completed": True}
    # --limit is explicitly a smoke test, even if the limit exceeds the dataset size.
    if args.limit is not None:
        measured["threshold_source"] = None
    else:
        threshold = prepared["threshold"]
        if args.split == "val" and threshold is None:
            threshold, calculated, predictions = fit_threshold(rows)
            threshold_source = "val_fitted"
        else:
            calculated = compute_metrics(rows, threshold)
            predictions = predictions_at_threshold(rows, threshold)
            threshold_source = "val_artifact" if args.split == "test" else "explicit_val"
        measured.update(calculated)
        measured["threshold_source"] = threshold_source
        if args.threshold_file is not None:
            measured["threshold_file"] = str(args.threshold_file)
            measured["threshold_file_sha256"] = manifest_sha256(args.threshold_file)
            measured["calibration_manifest_sha256"] = prepared["threshold_metadata"]["calibration_manifest_sha256"]
        for row, prediction in zip(rows, predictions):
            row["prediction"] = prediction
        if prepared["bootstrap_samples"]:
            measured["bootstrap"] = query_bootstrap_ci(
                rows, threshold, samples=prepared["bootstrap_samples"], seed=args.seed
            )
    output = prepared["output"]
    output.mkdir(parents=True, exist_ok=True)
    # A successful smoke/fixed-threshold rerun must not leave an old calibration file behind.
    (output / "threshold.json").unlink(missing_ok=True)
    _write_scores(output / "scores.csv", rows)
    write_json(output / "metrics.json", measured)
    if args.limit is None and measured["threshold_source"] == "val_fitted":
        artifact = calibration_artifact(
            rows, measured["threshold"], prepared["identity"], prepared["source_hash"]
        )
        artifact["allow_unverified"] = args.allow_unverified
        artifact["unverified_negative_examples"] = summary["unverified_negative_examples"]
        write_json(output / "threshold.json", artifact)
    return measured


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
