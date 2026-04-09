from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest

from logicmatch.data import (
    DATASET_ORDER,
    DEFAULT_MIXED_SEED,
    DataValidationError,
    build_mixed_manifest,
    load_dataset,
    load_mixed_manifest,
    materialize_mixed_dataset,
    sha256_file,
)


def _example(dataset: str, index: int, *, answer: str = "A") -> dict[str, object]:
    options = ["A) yes", "B) no", "C) unknown"]
    return {
        "id": f"{dataset}_{index}",
        "context": f"context {index}",
        "question": f"question {index}?",
        "options": options,
        "answer": answer,
    }


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _dataset_files(root: Path, count: int = 120) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name in DATASET_ORDER:
        path = root / name / "dev.json"
        _write(path, [_example(name, index) for index in range(count)])
        paths[name] = path
    return paths


def test_load_dataset_accepts_logic_lm_and_ignores_extra_fields(tmp_path: Path) -> None:
    source = tmp_path / "dev.json"
    item = _example("PrOntoQA", 0, answer="C")
    item["explanation"] = ["not part of the five-field interchange format"]
    _write(source, [item])

    examples = load_dataset(source, "PrOntoQA", expected_size=1)

    assert len(examples) == 1
    assert examples[0].options == ("A) yes", "B) no", "C) unknown")
    assert examples[0].source_dataset == "PrOntoQA"
    assert examples[0].to_logic_lm_dict() == {
        key: item[key] for key in ("id", "context", "question", "options", "answer")
    }


def test_load_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    source = tmp_path / "duplicate.json"
    _write(source, [_example("ProofWriter", 1), _example("ProofWriter", 1)])

    with pytest.raises(DataValidationError, match="duplicate id"):
        load_dataset(source, "ProofWriter")


@pytest.mark.parametrize("answer", ["D", "a", "A) True", ""])
def test_load_dataset_rejects_answer_outside_option_letters(
    tmp_path: Path, answer: str
) -> None:
    source = tmp_path / f"bad-{answer!r}.json"
    _write(source, [_example("ProofWriter", 0, answer=answer)])

    with pytest.raises(DataValidationError, match="answer"):
        load_dataset(source, "ProofWriter")


def test_load_dataset_validates_expected_split_size(tmp_path: Path) -> None:
    source = tmp_path / "short.json"
    _write(source, [_example("LogicalDeduction", 0)])

    with pytest.raises(DataValidationError, match="must contain 300"):
        load_dataset(source, "LogicalDeduction", expected_size=300)


def test_build_manifest_is_deterministic_balanced_and_does_not_touch_global_rng(
    tmp_path: Path,
) -> None:
    paths = _dataset_files(tmp_path)
    manifest_path = tmp_path / "manifests" / "mixed.json"
    random.seed(982451653)
    before = random.getstate()

    first = build_mixed_manifest(
        paths, manifest_path, enforce_paper_split_sizes=False
    )
    after = random.getstate()
    second = build_mixed_manifest(paths, enforce_paper_split_sizes=False)
    reversed_paths = dict(reversed(list(paths.items())))
    third = build_mixed_manifest(reversed_paths, enforce_paper_split_sizes=False)

    assert before == after
    assert first == second == third
    assert first.seed == DEFAULT_MIXED_SEED
    assert len(first.samples) == 300
    assert Counter(item.source_dataset for item in first.samples) == {
        name: 100 for name in DATASET_ORDER
    }
    assert len({(item.source_dataset, item.id) for item in first.samples}) == 300
    assert {item.source_dataset for item in first.samples[:25]} != {
        first.samples[0].source_dataset
    }
    for item in first.samples:
        assert item.source_sha256 == sha256_file(paths[item.source_dataset])

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(raw_manifest["samples"][0]) == {
        "source_dataset",
        "id",
        "source_sha256",
    }


def test_manifest_round_trip_preserves_order_and_examples(tmp_path: Path) -> None:
    paths = _dataset_files(tmp_path)
    manifest_path = tmp_path / "mixed.json"
    expected = build_mixed_manifest(
        paths,
        manifest_path,
        seed=17,
        enforce_paper_split_sizes=False,
    )

    loaded = load_mixed_manifest(manifest_path)
    examples = materialize_mixed_dataset(
        loaded, paths, enforce_paper_split_sizes=False
    )

    assert loaded == expected
    assert [(item.source_dataset, item.id) for item in examples] == [
        (item.source_dataset, item.id) for item in expected.samples
    ]


def test_materialization_detects_source_file_drift(tmp_path: Path) -> None:
    paths = _dataset_files(tmp_path)
    manifest = build_mixed_manifest(paths, enforce_paper_split_sizes=False)
    proofwriter = json.loads(paths["ProofWriter"].read_text(encoding="utf-8"))
    proofwriter[0]["context"] = "changed after manifest creation"
    _write(paths["ProofWriter"], proofwriter)

    with pytest.raises(DataValidationError, match="SHA-256 mismatch for ProofWriter"):
        materialize_mixed_dataset(
            manifest, paths, enforce_paper_split_sizes=False
        )


def test_load_manifest_rejects_duplicate_source_ids(tmp_path: Path) -> None:
    paths = _dataset_files(tmp_path)
    manifest_path = tmp_path / "mixed.json"
    build_mixed_manifest(
        paths, manifest_path, enforce_paper_split_sizes=False
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["samples"][1] = payload["samples"][0]
    _write(manifest_path, payload)

    with pytest.raises(DataValidationError, match="duplicate source_dataset/id"):
        load_mixed_manifest(manifest_path)


def test_build_manifest_defaults_enforce_paper_split_sizes(tmp_path: Path) -> None:
    paths = _dataset_files(tmp_path)

    with pytest.raises(DataValidationError, match="must contain 500"):
        build_mixed_manifest(paths)
