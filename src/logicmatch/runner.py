from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import ExperimentConfig
from .evaluation import (
    PredictionRecord,
    answer_label,
    append_jsonl,
    deterministic_random_solver,
    example_sha256,
    load_jsonl,
)
from .llm import (
    LLMResponse,
    OpenRouterClient,
    ResponseArtifactError,
)
from .prompts import SELECTION_SCHEMA, selection_messages, translation_messages
from .solvers import SolverResult, create_backend
from .types import Example


SOLVERS = ("prolog", "prover9", "z3")

# gpt-oss-120b requires reasoning, so we set its reasoning effort to low for
# a fairer comparison with Qwen3-14B, which runs with reasoning disabled.
# CoreWeave is excluded for gpt-oss-120b because it returned unusable
# responses to test requests.
MODEL_REQUEST_OPTIONS: dict[str, dict[str, Any]] = {
    "openai/gpt-oss-120b": {
        "provider_preferences": {
            "order": ["deepinfra/bf16"],
            "allow_fallbacks": True,
            "require_parameters": True,
            "ignore": ["coreweave"],
        },
        "reasoning": {"effort": "low", "exclude": True},
    },
    "qwen/qwen3-14b": {
        "provider_preferences": {
            "order": ["deepinfra/fp8"],
            "allow_fallbacks": True,
            "require_parameters": True,
        },
        "reasoning": {"enabled": False},
    },
}


def model_request_options(model: str) -> dict[str, Any]:
    return MODEL_REQUEST_OPTIONS.get(
        model,
        {"provider_preferences": {"require_parameters": True}},
    )


def record_is_retryable(record: PredictionRecord) -> bool:
    """Retry only solver unavailability or selection and translation errors without a saved response.
    """

    if record.solver_status == "solver_unavailable":
        return True
    if record.solver_status == "selection_error":
        return record.selection_response_id is None
    if record.solver_status == "translation_error":
        return record.translation_response_id is None
    return False


@dataclass(frozen=True)
class TranslationOutcome:
    solver: str
    response_id: str | None
    result: SolverResult


@dataclass(frozen=True)
class SelectionOutcome:
    solver: str | None
    valid: bool
    response_id: str | None
    error: str = ""


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, client: OpenRouterClient, *, workers: int = 4) -> None:
        self.config = config
        self.client = client
        self.workers = workers
        self._write_lock = threading.Lock()

    def _translate_and_solve(self, model: str, example: Example, solver: str) -> TranslationOutcome:
        started = time.monotonic()
        response: LLMResponse | None = None
        try:
            source, response = self.client.chat_text(
                model=model,
                messages=translation_messages(example, solver),
                max_tokens=self.config.max_translation_tokens,
                temperature=self.config.temperature,
                seed=self.config.seed,
                **model_request_options(model),
            )
            result = create_backend(solver, self.config.solver_timeout_seconds[solver]).solve(source)
            return TranslationOutcome(solver, response.response_id, result)
        except ResponseArtifactError as exc:
            return TranslationOutcome(
                solver,
                exc.response_id,
                SolverResult(
                    solver=solver,
                    executable=False,
                    answer=None,
                    status="translation_error",
                    elapsed_seconds=time.monotonic() - started,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
        except Exception as exc:
            return TranslationOutcome(
                solver,
                response.response_id if response is not None else None,
                SolverResult(
                    solver=solver,
                    executable=False,
                    answer=None,
                    status="translation_error",
                    elapsed_seconds=time.monotonic() - started,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )

    def _select(self, model: str, example: Example) -> SelectionOutcome:
        try:
            payload, response = self.client.chat_json(
                model=model,
                messages=selection_messages(example),
                max_tokens=self.config.max_selection_tokens,
                temperature=self.config.temperature,
                seed=self.config.seed,
                schema_name="solver_selection",
                schema=SELECTION_SCHEMA,
                **model_request_options(model),
            )
            expected_keys = {"task_type", "solver", "reason"}
            if set(payload) != expected_keys:
                return SelectionOutcome(
                    None, False, response.response_id,
                    f"Invalid selection keys: {sorted(payload)}",
                )
            solver = payload.get("solver")
            if isinstance(solver, str):
                solver = solver.lower()
            if solver not in SOLVERS:
                return SelectionOutcome(None, False, response.response_id, f"Invalid solver: {solver!r}")
            # ``solver`` is the only field the pipeline consumes. The rest of
            # the schema explains the routing decision, so a disagreement there
            # is recorded as a diagnostic and does not void an otherwise usable
            # choice: voiding it would score the answer wrong over a field the
            # answer never depended on. ``task_type`` in particular is checked
            # against a label derived from the dataset name, which grades the
            # model's description of the task rather than its routing decision.
            notes: list[str] = []
            expected_type = "satisfiability" if example.source_dataset == "LogicalDeduction" else "statement_proving"
            if payload.get("task_type") != expected_type:
                notes.append(f"task_type={payload.get('task_type')!r} (expected {expected_type!r})")
            reason = payload.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                notes.append("reason is empty")
            error = f"Selection diagnostics: {'; '.join(notes)}" if notes else ""
            return SelectionOutcome(solver, True, response.response_id, error)
        except ResponseArtifactError as exc:
            return SelectionOutcome(
                None,
                False,
                exc.response_id,
                f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:
            return SelectionOutcome(None, False, None, f"{type(exc).__name__}: {exc}")

    def run(
        self,
        examples: Sequence[Example],
        *,
        benchmark: str,
        models: Sequence[str] | None = None,
        strategies: Sequence[str] | None = None,
    ) -> list[PredictionRecord]:
        models = tuple(models or self.config.models)
        strategies = tuple(strategies or self.config.strategies)
        output = Path(self.config.results_dir) / "predictions.jsonl"
        existing = load_jsonl(output)
        completed = {
            (
                x.model, x.dataset, x.source_dataset, x.example_id, x.example_sha256,
                x.strategy,
            )
            for x in existing
            if not record_is_retryable(x)
        }
        records_by_key = {
            (
                x.model, x.dataset, x.source_dataset, x.example_id, x.example_sha256,
                x.strategy,
            ): x
            for x in existing
        }

        for model in models:
            pending_examples = [
                example for example in examples
                if any(
                    (
                        model, benchmark, example.source_dataset, example.id,
                        example_sha256(example), strategy,
                    ) not in completed
                    for strategy in strategies
                )
            ]
            if not pending_examples:
                continue
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = {
                    pool.submit(self._run_example, model, example, benchmark, strategies): example
                    for example in pending_examples
                }
                for future in concurrent.futures.as_completed(futures):
                    example_records = future.result()
                    with self._write_lock:
                        for record in example_records:
                            key = (
                                record.model, record.dataset, record.source_dataset,
                                record.example_id, record.example_sha256,
                                record.strategy,
                            )
                            if key not in completed:
                                append_jsonl(output, record)
                                if not record_is_retryable(record):
                                    completed.add(key)
                                records_by_key[key] = record
        return list(records_by_key.values())

    def _run_example(
        self,
        model: str,
        example: Example,
        benchmark: str,
        strategies: Sequence[str] | None = None,
    ) -> list[PredictionRecord]:
        strategies = tuple(strategies or self.config.strategies)
        # Every strategy translates for itself. Only the matched strategy has
        # to wait for the selection response to learn which solver to use.
        solvers: dict[str, str] = {}
        for strategy in strategies:
            if strategy.startswith("fixed_"):
                solvers[strategy] = strategy.removeprefix("fixed_")
            elif strategy == "uniform_random":
                solvers[strategy] = deterministic_random_solver(
                    example, self.config.random_matching_seed
                )
            elif strategy != "llm_task_matched":
                raise ValueError(f"Unsupported strategy: {strategy}")

        needs_selection = "llm_task_matched" in strategies
        workers = max(1, len(solvers) + (1 if needs_selection else 0))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            selection_future = (
                pool.submit(self._select, model, example) if needs_selection else None
            )
            translation_futures = {
                strategy: pool.submit(self._translate_and_solve, model, example, solver)
                for strategy, solver in solvers.items()
            }
            selection = (
                selection_future.result() if selection_future is not None else None
            )
            translations = {
                strategy: future.result()
                for strategy, future in translation_futures.items()
            }

        if selection is not None and selection.valid and selection.solver is not None:
            translations["llm_task_matched"] = self._translate_and_solve(
                model, example, selection.solver
            )

        records: list[PredictionRecord] = []
        for strategy in strategies:
            if strategy == "llm_task_matched" and selection is not None:
                selected_solver = selection.solver
                selection_valid, selection_id, selection_error = selection.valid, selection.response_id, selection.error
            else:
                selected_solver = solvers[strategy]
                selection_valid, selection_id, selection_error = True, None, ""

            if selected_solver is None or not selection_valid:
                solver_result = SolverResult(
                    solver=selected_solver or "none", executable=False, answer=None,
                    status="selection_error", elapsed_seconds=0.0, error=selection_error,
                )
                translation_id = None
            else:
                outcome = translations[strategy]
                solver_result, translation_id = outcome.result, outcome.response_id
            predicted = answer_label(example, solver_result.answer) if solver_result.executable else None
            # A usable selection can still carry explanation-field diagnostics;
            # keep them on the record so the routing choice stays auditable.
            error = solver_result.error
            if selection_valid and selection_error:
                error = f"{error} | {selection_error}" if error else selection_error
            records.append(
                PredictionRecord(
                    experiment_name=self.config.experiment_name,
                    model=model,
                    dataset=benchmark,
                    source_dataset=example.source_dataset,
                    example_id=example.id,
                    example_sha256=example_sha256(example),
                    strategy=strategy,
                    selected_solver=selected_solver,
                    selection_valid=selection_valid,
                    selection_response_id=selection_id,
                    translation_response_id=translation_id,
                    executable=solver_result.executable,
                    solver_status=(
                        "answer_mapping_error"
                        if solver_result.executable and predicted is None
                        else solver_result.status
                    ),
                    solver_answer=solver_result.answer,
                    predicted_answer=predicted,
                    gold_answer=example.answer,
                    correct=predicted == example.answer,
                    elapsed_seconds=solver_result.elapsed_seconds,
                    error=error,
                    solver_evidence=solver_result.evidence,
                )
            )
        return records
