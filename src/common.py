"""Shared configuration, manifest validation, and provenance utilities.

This module deliberately has no torch/transformers dependency: data preflights
and CLI dry runs must work before a GPU environment is installed.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
LABELS = {"Yes", "No"}
NEG_TYPES = {"pos", "random", "hard"}


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path, _stack: tuple[Path, ...] = ()) -> dict:
    """Recursively merge includes, resolving each include beside its YAML."""
    import yaml

    path = Path(path).expanduser().resolve()
    if path in _stack:
        raise ValueError("Cyclic config include: " + " -> ".join(map(str, (*_stack, path))))
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    if not isinstance(content, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    includes = content.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(isinstance(x, str) for x in includes):
        raise ValueError("include must be a filename or list of filenames")
    result: dict = {}
    for include in includes:
        result = _merge(result, load_config(path.parent / include, (*_stack, path)))
    return _merge(result, content)


def resolve_path(value: str | Path) -> Path:
    """Resolve configuration data/output paths from the repository root."""
    value = Path(value).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def validate_manifest(rows: Iterable[dict], allow_unverified: bool = False) -> list[dict]:
    rows = list(rows)
    if not rows:
        raise ValueError("Manifest is empty")
    seen: set[str] = set()
    queries: dict[str, tuple[str, str]] = {}
    required = ("example_id", "query_id", "ref", "candidate", "text", "label", "neg_type")
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {index} is not an object")
        missing = [key for key in required if not isinstance(row.get(key), str) or not row[key].strip()]
        if missing:
            raise ValueError(f"Manifest row {index}: missing/non-string fields {missing}")
        if row["example_id"] in seen:
            raise ValueError(f"Duplicate example_id: {row['example_id']}")
        seen.add(row["example_id"])
        if row["label"] not in LABELS or row["neg_type"] not in NEG_TYPES:
            raise ValueError(f"Invalid label/neg_type in {row['example_id']}")
        if (row["label"] == "Yes") != (row["neg_type"] == "pos"):
            raise ValueError(f"Inconsistent label/neg_type in {row['example_id']}")
        for key in ("ref", "candidate"):
            if not IMAGE_ID.fullmatch(row[key]):
                raise ValueError(f"Unsafe image ID in {row['example_id']}: {key}")
        if row["label"] == "No":
            if row["ref"] == row["candidate"]:
                raise ValueError(f"Reference cannot be its own negative: {row['example_id']}")
            if row.get("verified") is not True and not allow_unverified:
                raise ValueError(
                    f"Unverified negative {row['example_id']}; finish review or use "
                    "--allow-unverified for explicitly preliminary work"
                )
        identity = (row["ref"], row["text"])
        if row["query_id"] in queries and queries[row["query_id"]] != identity:
            raise ValueError(f"Inconsistent reference/text within query {row['query_id']}")
        queries[row["query_id"]] = identity
    return rows


def read_manifest(path: str | Path, allow_unverified: bool = False) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}") from error
    return validate_manifest(rows, allow_unverified=allow_unverified)


def image_ids(rows: Iterable[dict]) -> set[str]:
    return {row[key] for row in rows for key in ("ref", "candidate")}


def check_images(rows: Iterable[dict], image_dir: str | Path) -> None:
    """Check real image availability and decode validity before loading weights."""
    from PIL import Image

    root = Path(image_dir)
    missing, corrupt = [], []
    for image_id in sorted(image_ids(rows)):
        path = root / f"{image_id}.jpg"
        if not path.is_file():
            missing.append(str(path))
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError):
            corrupt.append(str(path))
    if missing or corrupt:
        raise ValueError(
            f"Image preflight failed: {len(missing)} missing, {len(corrupt)} corrupt; "
            f"examples: {(missing + corrupt)[:5]}"
        )


def assert_disjoint(left: Iterable[dict], right: Iterable[dict]) -> None:
    left, right = list(left), list(right)
    queries = {r["query_id"] for r in left} & {r["query_id"] for r in right}
    images = image_ids(left) & image_ids(right)
    if queries or images:
        raise ValueError(
            f"Split leakage: {len(queries)} shared query IDs, {len(images)} shared image IDs; "
            f"queries={sorted(queries)[:3]}, images={sorted(images)[:3]}"
        )


def manifest_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse NaN/Infinity artifacts: they are not portable JSON.
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def runtime_versions() -> dict[str, str | None]:
    versions = {}
    for distribution in ("torch", "torchvision", "transformers", "peft", "accelerate", "bitsandbytes", "Pillow", "PyYAML"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def check_split_image_pools(rows_by_split: dict[str, list[dict]], directory: str | Path) -> dict:
    """Enforce reserved identity pools even before reviewed test labels exist."""
    directory = Path(directory)
    pools, metadata = {}, {}
    for split in ("train", "val", "test"):
        path = directory / f"{split}_images.txt"
        if not path.is_file():
            raise ValueError(f"Missing split image-ID whitelist: {path}")
        ids = {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        if not ids or any(not IMAGE_ID.fullmatch(image_id) for image_id in ids):
            raise ValueError(f"Invalid/empty split image-ID whitelist: {path}")
        pools[split] = ids
        metadata[split] = {"path": str(path), "sha256": manifest_sha256(path), "images": len(ids)}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if pools[left] & pools[right]:
            raise ValueError(f"Split image pools overlap: {left}/{right}")
    for split, rows in rows_by_split.items():
        if split not in pools:
            raise ValueError(f"Unknown split image pool: {split}")
        outside = image_ids(rows) - pools[split]
        if outside:
            raise ValueError(f"{split} examples contain images outside their reserved pool: {sorted(outside)[:5]}")
    return metadata
