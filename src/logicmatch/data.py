"""Strict, reproducible loading and sampling for Logic-LM datasets."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, cast

from .errors import LogicMatchError
from .types import DatasetName, Example, MixedManifest, MixedManifestEntry


DATASET_ORDER: Final[tuple[DatasetName, ...]] = (
    "PrOntoQA",
    "ProofWriter",
    "LogicalDeduction",
)
DEV_DATASET_SIZES: Final[dict[DatasetName, int]] = {
    "PrOntoQA": 500,
    "ProofWriter": 600,
    "LogicalDeduction": 300,
}
DEFAULT_MIXED_SEED: Final[int] = 20260813
DEFAULT_SAMPLE_SIZE_PER_DATASET: Final[int] = 100
MIXED_MANIFEST_SCHEMA_VERSION: Final[int] = 1

_REQUIRED_EXAMPLE_FIELDS: Final[frozenset[str]] = frozenset(
    {"id", "context", "question", "options", "answer"}
)
_MANIFEST_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "seed",
        "sample_size_per_dataset",
        "dataset_order",
        "samples",
    }
)
_MANIFEST_ENTRY_FIELDS: Final[frozenset[str]] = frozenset(
    {"source_dataset", "id", "source_sha256"}
)


class DataValidationError(LogicMatchError, ValueError):
    """Raised when a dataset or mixed manifest is not reproducible and valid."""


def _dataset_name(value: object, *, where: str = "dataset") -> DatasetName:
    if value not in DATASET_ORDER:
        raise DataValidationError(
            f"{where} must be one of {list(DATASET_ORDER)}, got {value!r}"
        )
    return cast(DatasetName, value)


def _non_empty_string(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(f"{where} must be a non-empty string")
    return value


def _strict_int(value: object, *, where: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DataValidationError(f"{where} must be an integer")
    if minimum is not None and value < minimum:
        raise DataValidationError(f"{where} must be at least {minimum}")
    return value


def sha256_file(path: str | Path) -> str:
    """Return a lowercase SHA-256 digest of a file's exact source bytes."""

    source = Path(path)
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DataValidationError(f"Cannot hash dataset {source}: {exc}") from exc
    return digest.hexdigest()


def _parse_example(
    item: object, *, dataset_name: DatasetName, index: int, source: Path
) -> Example:
    where = f"{source} item {index}"
    if not isinstance(item, dict):
        raise DataValidationError(f"{where} must be a JSON object")

    missing = _REQUIRED_EXAMPLE_FIELDS.difference(item)
    if missing:
        raise DataValidationError(f"{where} is missing fields {sorted(missing)}")

    example_id = _non_empty_string(item["id"], where=f"{where}.id")
    context = _non_empty_string(item["context"], where=f"{where}.context")
    question = _non_empty_string(item["question"], where=f"{where}.question")

    raw_options = item["options"]
    if (
        not isinstance(raw_options, Sequence)
        or isinstance(raw_options, (str, bytes, bytearray))
        or not 2 <= len(raw_options) <= 26
    ):
        raise DataValidationError(
            f"{where}.options must be an array containing 2 to 26 choices"
        )
    options = tuple(
        _non_empty_string(option, where=f"{where}.options[{option_index}]")
        for option_index, option in enumerate(raw_options)
    )

    answer = _non_empty_string(item["answer"], where=f"{where}.answer")
    valid_answers = tuple(chr(ord("A") + offset) for offset in range(len(options)))
    if answer not in valid_answers:
        raise DataValidationError(
            f"{where}.answer must be one of {list(valid_answers)}, got {answer!r}"
        )

    return Example(
        id=example_id,
        context=context,
        question=question,
        options=options,
        answer=answer,
        source_dataset=dataset_name,
    )


def load_dataset(
    path: str | Path,
    dataset_name: str,
    *,
    expected_size: int | None = None,
) -> tuple[Example, ...]:
    """Load and strictly validate a Logic-LM JSON dataset.

    Extra per-example fields (for example PrOntoQA's ``explanation``) are
    retained in the source file but intentionally ignored. Pass
    ``expected_size`` when loading a particular benchmark split. The mixed
    benchmark builder does this automatically for all three paper dev sets.
    """

    name = _dataset_name(dataset_name)
    source = Path(path)
    if expected_size is not None:
        _strict_int(expected_size, where="expected_size", minimum=0)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Cannot load dataset {source}: {exc}") from exc

    if not isinstance(payload, list):
        raise DataValidationError(f"Dataset {source} must contain a top-level JSON array")
    if expected_size is not None and len(payload) != expected_size:
        raise DataValidationError(
            f"Dataset {name} must contain {expected_size} examples, found {len(payload)}"
        )

    examples: list[Example] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(payload):
        example = _parse_example(
            item, dataset_name=name, index=index, source=source
        )
        if example.id in seen_ids:
            raise DataValidationError(
                f"Dataset {name} has duplicate id {example.id!r} at item {index}"
            )
        seen_ids.add(example.id)
        examples.append(example)
    return tuple(examples)


def _validated_dataset_paths(
    dataset_paths: Mapping[str, str | Path],
) -> dict[DatasetName, Path]:
    if not isinstance(dataset_paths, Mapping):
        raise DataValidationError("dataset_paths must be a mapping")
    supplied = set(dataset_paths)
    expected = set(DATASET_ORDER)
    if supplied != expected:
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        raise DataValidationError(
            f"dataset_paths must contain exactly {list(DATASET_ORDER)}; "
            f"missing={missing}, extra={extra}"
        )
    return {name: Path(dataset_paths[name]) for name in DATASET_ORDER}


def build_mixed_manifest(
    dataset_paths: Mapping[str, str | Path],
    output_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_MIXED_SEED,
    sample_size_per_dataset: int = DEFAULT_SAMPLE_SIZE_PER_DATASET,
    enforce_paper_split_sizes: bool = True,
) -> MixedManifest:
    """Sample without replacement and optionally write a mixed manifest.

    Sampling and final shuffling both use a private seeded PRNG, so global
    random state cannot affect the result. Datasets are always visited in
    :data:`DATASET_ORDER`, independent of mapping insertion order.
    """

    _strict_int(seed, where="seed")
    _strict_int(
        sample_size_per_dataset,
        where="sample_size_per_dataset",
        minimum=1,
    )
    if not isinstance(enforce_paper_split_sizes, bool):
        raise DataValidationError("enforce_paper_split_sizes must be a boolean")
    paths = _validated_dataset_paths(dataset_paths)
    rng = random.Random(seed)
    samples: list[MixedManifestEntry] = []

    for name in DATASET_ORDER:
        expected_size = DEV_DATASET_SIZES[name] if enforce_paper_split_sizes else None
        examples = load_dataset(paths[name], name, expected_size=expected_size)
        if sample_size_per_dataset > len(examples):
            raise DataValidationError(
                f"Cannot sample {sample_size_per_dataset} examples from {name}; "
                f"only {len(examples)} are available"
            )
        source_sha256 = sha256_file(paths[name])
        for example in rng.sample(examples, sample_size_per_dataset):
            samples.append(
                MixedManifestEntry(
                    source_dataset=name,
                    id=example.id,
                    source_sha256=source_sha256,
                )
            )

    # A final seeded shuffle prevents grouping by source while remaining fully
    # reproducible. Manifest order is the evaluation order.
    rng.shuffle(samples)
    manifest = MixedManifest(
        schema_version=MIXED_MANIFEST_SCHEMA_VERSION,
        seed=seed,
        sample_size_per_dataset=sample_size_per_dataset,
        dataset_order=DATASET_ORDER,
        samples=tuple(samples),
    )
    if output_path is not None:
        write_mixed_manifest(manifest, output_path)
    return manifest


def write_mixed_manifest(manifest: MixedManifest, path: str | Path) -> None:
    """Atomically write a mixed manifest as stable UTF-8 JSON."""

    if not isinstance(manifest, MixedManifest):
        raise DataValidationError("manifest must be a MixedManifest")
    destination = Path(path)
    serialized = json.dumps(
        manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=False
    ) + "\n"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except (OSError, UnboundLocalError):
            pass
        raise DataValidationError(f"Cannot write manifest {destination}: {exc}") from exc


def _manifest_entry(item: object, *, index: int) -> MixedManifestEntry:
    where = f"manifest.samples[{index}]"
    if not isinstance(item, dict):
        raise DataValidationError(f"{where} must be an object")
    fields = set(item)
    if fields != _MANIFEST_ENTRY_FIELDS:
        raise DataValidationError(
            f"{where} fields must be exactly {sorted(_MANIFEST_ENTRY_FIELDS)}"
        )
    dataset_name = _dataset_name(item["source_dataset"], where=f"{where}.source_dataset")
    example_id = _non_empty_string(item["id"], where=f"{where}.id")
    source_sha256 = item["source_sha256"]
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise DataValidationError(
            f"{where}.source_sha256 must be a 64-character lowercase hex digest"
        )
    return MixedManifestEntry(dataset_name, example_id, source_sha256)


def load_mixed_manifest(path: str | Path) -> MixedManifest:
    """Read and strictly validate a version-1 mixed manifest JSON file."""

    source = Path(path)
    try:
        payload: Any = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Cannot load manifest {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataValidationError("Mixed manifest must contain a top-level object")
    if set(payload) != _MANIFEST_FIELDS:
        raise DataValidationError(
            f"Manifest fields must be exactly {sorted(_MANIFEST_FIELDS)}"
        )

    schema_version = _strict_int(payload["schema_version"], where="schema_version")
    if schema_version != MIXED_MANIFEST_SCHEMA_VERSION:
        raise DataValidationError(
            f"Only mixed manifest schema_version={MIXED_MANIFEST_SCHEMA_VERSION} "
            f"is supported, got {schema_version}"
        )
    seed = _strict_int(payload["seed"], where="seed")
    sample_size = _strict_int(
        payload["sample_size_per_dataset"],
        where="sample_size_per_dataset",
        minimum=1,
    )

    raw_order = payload["dataset_order"]
    if not isinstance(raw_order, list):
        raise DataValidationError("dataset_order must be an array")
    dataset_order = tuple(
        _dataset_name(value, where=f"dataset_order[{index}]")
        for index, value in enumerate(raw_order)
    )
    if dataset_order != DATASET_ORDER:
        raise DataValidationError(f"dataset_order must be exactly {list(DATASET_ORDER)}")

    raw_samples = payload["samples"]
    if not isinstance(raw_samples, list):
        raise DataValidationError("samples must be an array")
    samples = tuple(
        _manifest_entry(item, index=index)
        for index, item in enumerate(raw_samples)
    )
    expected_total = sample_size * len(DATASET_ORDER)
    if len(samples) != expected_total:
        raise DataValidationError(
            f"Manifest must contain {expected_total} samples, found {len(samples)}"
        )

    pairs = [(sample.source_dataset, sample.id) for sample in samples]
    if len(set(pairs)) != len(pairs):
        raise DataValidationError("Manifest contains a duplicate source_dataset/id pair")
    counts = Counter(sample.source_dataset for sample in samples)
    wrong_counts = {
        name: counts[name]
        for name in DATASET_ORDER
        if counts[name] != sample_size
    }
    if wrong_counts:
        raise DataValidationError(
            f"Manifest must contain {sample_size} samples per dataset; "
            f"found {wrong_counts}"
        )
    for name in DATASET_ORDER:
        hashes = {
            sample.source_sha256
            for sample in samples
            if sample.source_dataset == name
        }
        if len(hashes) != 1:
            raise DataValidationError(
                f"Manifest contains inconsistent source_sha256 values for {name}"
            )

    return MixedManifest(
        schema_version=schema_version,
        seed=seed,
        sample_size_per_dataset=sample_size,
        dataset_order=dataset_order,
        samples=samples,
    )


def materialize_mixed_dataset(
    manifest: MixedManifest | str | Path,
    dataset_paths: Mapping[str, str | Path],
    *,
    enforce_paper_split_sizes: bool = True,
) -> tuple[Example, ...]:
    """Resolve a manifest to examples, verifying source bytes and IDs."""

    loaded_manifest = (
        load_mixed_manifest(manifest)
        if isinstance(manifest, (str, Path))
        else manifest
    )
    if not isinstance(loaded_manifest, MixedManifest):
        raise DataValidationError("manifest must be a MixedManifest or a path")
    if not isinstance(enforce_paper_split_sizes, bool):
        raise DataValidationError("enforce_paper_split_sizes must be a boolean")
    paths = _validated_dataset_paths(dataset_paths)
    by_dataset: dict[DatasetName, dict[str, Example]] = {}

    for name in DATASET_ORDER:
        expected_hashes = {
            sample.source_sha256
            for sample in loaded_manifest.samples
            if sample.source_dataset == name
        }
        if len(expected_hashes) != 1:
            raise DataValidationError(
                f"Manifest must contain one source_sha256 for {name}"
            )
        actual_hash = sha256_file(paths[name])
        expected_hash = next(iter(expected_hashes))
        if actual_hash != expected_hash:
            raise DataValidationError(
                f"Source SHA-256 mismatch for {name}: expected {expected_hash}, "
                f"found {actual_hash}"
            )
        expected_size = DEV_DATASET_SIZES[name] if enforce_paper_split_sizes else None
        examples = load_dataset(paths[name], name, expected_size=expected_size)
        by_dataset[name] = {example.id: example for example in examples}

    result: list[Example] = []
    for entry in loaded_manifest.samples:
        try:
            result.append(by_dataset[entry.source_dataset][entry.id])
        except KeyError as exc:
            raise DataValidationError(
                f"Manifest id {entry.id!r} does not exist in "
                f"{entry.source_dataset}"
            ) from exc
    return tuple(result)
