from __future__ import annotations

import pytest

from logicmatch.evaluation import (
    PredictionRecord,
    aggregate,
    answer_label,
    deterministic_random_solver,
    example_sha256,
    sanity_checks,
    validate_complete,
)
from logicmatch.types import Example


def example(dataset: str = "ProofWriter") -> Example:
    return Example("x", "c", "q", ("A) True", "B) False", "C) Unknown"), "A", dataset)  # type: ignore[arg-type]


def record(*, executable: bool, correct: bool) -> PredictionRecord:
    return PredictionRecord(
        experiment_name="e", model="m", dataset="d", source_dataset="ProofWriter",
        example_id=str((executable, correct)),
        example_sha256="example-hash",
        strategy="s", selected_solver="z3", selection_valid=True, selection_response_id=None,
        translation_response_id=None, executable=executable, solver_status="success" if executable else "error",
        solver_answer="true" if executable else None, predicted_answer="A" if correct else None,
        gold_answer="A", correct=correct, elapsed_seconds=0.1, error="",
    )


def test_answer_mapping_is_deterministic() -> None:
    item = example()
    assert answer_label(item, "true") == "A"
    assert answer_label(item, "false") == "B"
    assert answer_label(item, "unknown") == "C"


def test_statement_answer_may_name_the_option_letter() -> None:
    item = example()
    assert answer_label(item, "B") == "B"
    assert answer_label(item, "D") is None


def test_random_solver_is_stable() -> None:
    item = example()
    assert deterministic_random_solver(item, 17) == deterministic_random_solver(item, 17)
    assert deterministic_random_solver(item, 17) in {"prolog", "prover9", "z3"}


def test_example_hash_is_stable_and_content_sensitive() -> None:
    item = example()
    equivalent = Example(
        id=item.id,
        context=item.context,
        question=item.question,
        options=tuple(item.options),
        answer=item.answer,
        source_dataset=item.source_dataset,
    )
    changed = Example(
        id=item.id,
        context=item.context + " changed",
        question=item.question,
        options=item.options,
        answer=item.answer,
        source_dataset=item.source_dataset,
    )

    assert example_sha256(item) == example_sha256(equivalent)
    assert len(example_sha256(item)) == 64
    assert example_sha256(item) != example_sha256(changed)


def test_strict_metrics_and_sanity_check() -> None:
    rows = aggregate([record(executable=True, correct=True), record(executable=False, correct=False)])
    assert rows[0].overll_acc == 0.5
    assert rows[0].exec_rate == 0.5
    assert rows[0].conditional_accuracy == 1.0
    assert sanity_checks(rows) == []


def test_detects_impossible_accuracy() -> None:
    rows = aggregate([record(executable=False, correct=True)])
    assert sanity_checks(rows)


def test_validate_complete_distinguishes_benchmark_and_source() -> None:
    item = example("PrOntoQA")
    mixed = record(executable=True, correct=True)
    mixed = PredictionRecord(
        **{
            **mixed.to_dict(),
            "dataset": "Mixed",
            "source_dataset": "PrOntoQA",
            "example_id": item.id,
            "example_sha256": example_sha256(item),
        }
    )

    validate_complete(
        [mixed], examples=[item], models=["m"], strategies=["s"], benchmark="Mixed"
    )
    with pytest.raises(ValueError, match="Incomplete"):
        validate_complete(
            [mixed],
            examples=[item],
            models=["m"],
            strategies=["s"],
            benchmark="PrOntoQA",
        )
