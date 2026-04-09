from __future__ import annotations

from pathlib import Path

import pytest

from logicmatch.config import ExperimentConfig
from logicmatch.errors import LLMError
from logicmatch.evaluation import PredictionRecord
from logicmatch.llm import ResponseArtifactError
from logicmatch.runner import (
    ExperimentRunner,
    SelectionOutcome,
    TranslationOutcome,
    record_is_retryable,
)
from logicmatch.solvers import SolverResult
from logicmatch.types import Example


class StubRunner(ExperimentRunner):
    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__(config, client=object(), workers=1)  # type: ignore[arg-type]
        self.example_runs = 0

    def _translate_and_solve(
        self, model: str, example: Example, solver: str
    ) -> TranslationOutcome:
        return TranslationOutcome(
            solver,
            f"translation-{solver}",
            SolverResult(solver, True, "true", "success", 0.01),
        )

    def _select(self, model: str, example: Example) -> SelectionOutcome:
        self.example_runs += 1
        return SelectionOutcome("prover9", True, "selection")


def config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test",
        seed=17,
        datasets={
            "PrOntoQA": "unused",
            "ProofWriter": "unused",
            "LogicalDeduction": "unused",
        },
        mixed_manifest="unused",
        models=("model",),
        strategies=(
            "fixed_prolog",
            "fixed_prover9",
            "fixed_z3",
            "uniform_random",
            "llm_task_matched",
        ),
        temperature=0.0,
        max_translation_tokens=10,
        max_selection_tokens=10,
        request_timeout_seconds=10,
        solver_timeout_seconds={"prolog": 10, "prover9": 10, "z3": 10},
        max_retries=0,
        random_matching_seed=17,
        raw_response_dir=str(tmp_path / "raw"),
        results_dir=str(tmp_path / "results"),
    )


def test_mixed_and_source_benchmarks_have_distinct_resume_keys(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    runner = StubRunner(config(tmp_path))

    source_records = runner.run([example], benchmark="PrOntoQA")
    mixed_records = runner.run([example], benchmark="Mixed")
    resumed_records = runner.run([example], benchmark="Mixed")

    assert len(source_records) == 5
    assert len(mixed_records) == 10
    assert len(resumed_records) == 10
    assert runner.example_runs == 2
    assert {record.dataset for record in mixed_records} == {"PrOntoQA", "Mixed"}
    assert {record.source_dataset for record in mixed_records} == {"PrOntoQA"}


def test_changed_example_content_gets_a_new_resume_key(tmp_path: Path) -> None:
    original = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    changed = Example(
        id=original.id,
        context="Alex is not red.",
        question=original.question,
        options=original.options,
        answer="B",
        source_dataset=original.source_dataset,
    )
    runner = StubRunner(config(tmp_path))

    original_records = runner.run([original], benchmark="PrOntoQA")
    changed_records = runner.run([changed], benchmark="PrOntoQA")
    resumed_records = runner.run([changed], benchmark="PrOntoQA")

    assert len(original_records) == 5
    assert len(changed_records) == 10
    assert len(resumed_records) == 10
    assert runner.example_runs == 2
    assert len({record.example_sha256 for record in changed_records}) == 2


class CountingRunner(StubRunner):
    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__(config)
        self.translation_calls = 0

    def _translate_and_solve(
        self, model: str, example: Example, solver: str
    ) -> TranslationOutcome:
        self.translation_calls += 1
        return TranslationOutcome(
            solver,
            f"translation-{self.translation_calls}",
            SolverResult(solver, True, "true", "success", 0.01),
        )


def test_no_translation_is_shared_between_strategies(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    runner = CountingRunner(config(tmp_path))

    records = runner.run([example], benchmark="PrOntoQA")

    # The stub selects prover9, which fixed_prover9 also uses; the two must
    # still hold separate translations.
    assert len(records) == 5
    assert runner.translation_calls == 5
    assert len({record.translation_response_id for record in records}) == 5


def test_a_fixed_cell_runs_and_resumes_without_a_selection(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    runner = CountingRunner(config(tmp_path))

    first = runner.run([example], benchmark="PrOntoQA", strategies=["fixed_z3"])
    resumed = runner.run([example], benchmark="PrOntoQA", strategies=["fixed_z3"])

    assert [record.strategy for record in first] == ["fixed_z3"]
    assert [record.strategy for record in resumed] == ["fixed_z3"]
    assert runner.translation_calls == 1
    assert runner.example_runs == 0


def test_matched_cell_alone_selects_then_translates_once(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    runner = CountingRunner(config(tmp_path))

    records = runner.run([example], benchmark="PrOntoQA", strategies=["llm_task_matched"])

    assert [record.strategy for record in records] == ["llm_task_matched"]
    assert [record.selected_solver for record in records] == ["prover9"]
    assert runner.translation_calls == 1
    assert runner.example_runs == 1


def _failed_record(status: str, *, selection_id: str | None = None, translation_id: str | None = None) -> PredictionRecord:
    return PredictionRecord(
        experiment_name="test",
        model="model",
        dataset="PrOntoQA",
        source_dataset="PrOntoQA",
        example_id="x",
        example_sha256="hash",
        strategy="llm_task_matched",
        selected_solver=None,
        selection_valid=False,
        selection_response_id=selection_id,
        translation_response_id=translation_id,
        executable=False,
        solver_status=status,
        solver_answer=None,
        predicted_answer=None,
        gold_answer="A",
        correct=False,
        elapsed_seconds=0.0,
        error="failed",
    )


def test_paid_invalid_outputs_are_not_fake_retried() -> None:
    assert record_is_retryable(_failed_record("selection_error")) is True
    assert record_is_retryable(
        _failed_record("selection_error", selection_id="paid-selection")
    ) is False
    assert record_is_retryable(_failed_record("translation_error")) is True
    assert record_is_retryable(
        _failed_record("translation_error", translation_id="paid-translation")
    ) is False


def test_solver_timeout_is_terminal_but_unavailability_is_recoverable() -> None:
    assert record_is_retryable(_failed_record("timeout")) is False
    assert record_is_retryable(
        _failed_record("timeout", translation_id="timeout-translation")
    ) is False
    assert record_is_retryable(_failed_record("solver_unavailable")) is True
    assert record_is_retryable(
        _failed_record("execution_error", translation_id="killed-translation")
    ) is False


class TimeoutRunner(StubRunner):
    def _translate_and_solve(
        self, model: str, example: Example, solver: str
    ) -> TranslationOutcome:
        return TranslationOutcome(
            solver,
            f"translation-{solver}",
            SolverResult(
                solver,
                False,
                None,
                "timeout",
                self.config.solver_timeout_seconds[solver],
                error=f"{solver} timeout",
            ),
        )


def test_solver_timeouts_are_not_retried_on_resume(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    runner = TimeoutRunner(config(tmp_path))

    first = runner.run([example], benchmark="PrOntoQA")
    resumed = runner.run([example], benchmark="PrOntoQA")

    assert len(first) == 5
    assert len(resumed) == 5
    assert runner.example_runs == 1
    assert all(record.solver_status == "timeout" for record in first)
    assert all(not record_is_retryable(record) for record in first)
    prediction_lines = (
        Path(runner.config.results_dir) / "predictions.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(prediction_lines) == 5


class ArtifactFailingClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat_json(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        schema_name = kwargs["schema_name"]
        raise ResponseArtifactError(
            "saved provider response is unusable",
            f"artifact-{schema_name}",
        )

    def chat_text(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        raise ResponseArtifactError(
            "saved provider response is unusable",
            "artifact-translation",
        )


def test_artifact_backed_failures_are_terminal_on_resume(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    client = ArtifactFailingClient()
    runner = ExperimentRunner(config(tmp_path), client=client, workers=1)  # type: ignore[arg-type]

    first = runner.run([example], benchmark="PrOntoQA")
    resumed = runner.run([example], benchmark="PrOntoQA")

    assert len(first) == 5
    assert len(resumed) == 5
    assert client.calls == 5
    assert all(not record_is_retryable(record) for record in first)
    assert all(
        record.selection_response_id or record.translation_response_id
        for record in first
    )
    prediction_lines = (
        Path(runner.config.results_dir) / "predictions.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(prediction_lines) == 5


class NetworkFailingClient:
    def chat_json(self, **kwargs):  # type: ignore[no-untyped-def]
        raise LLMError("network failed before any response artifact existed")

    def chat_text(self, **kwargs):  # type: ignore[no-untyped-def]
        raise LLMError("network failed before any response artifact existed")


def test_network_failures_without_artifacts_remain_retryable(tmp_path: Path) -> None:
    example = Example(
        id="ProntoQA_1",
        context="Alex is red.",
        question="Is Alex red?",
        options=("A) True", "B) False"),
        answer="A",
        source_dataset="PrOntoQA",
    )
    runner = ExperimentRunner(
        config(tmp_path), client=NetworkFailingClient(), workers=1  # type: ignore[arg-type]
    )

    records = runner._run_example("model", example, "PrOntoQA")

    assert len(records) == 5
    assert all(record_is_retryable(record) for record in records)
    assert all(
        record.selection_response_id is None
        and record.translation_response_id is None
        for record in records
    )


