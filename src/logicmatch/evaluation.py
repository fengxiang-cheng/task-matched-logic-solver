from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .solvers import SolverResult
from .types import Example


def example_sha256(example: Example) -> str:
    """Return a stable content identity for one source example.

    The benchmark label is intentionally absent, so one source example keeps a
    single content identity in both its native benchmark and Mixed, while the
    prediction/resume key still distinguishes those benchmarks.
    """
    payload = {
        "source_dataset": example.source_dataset,
        "id": example.id,
        "context": example.context,
        "question": example.question,
        "options": list(example.options),
        "answer": example.answer,
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def answer_label(example: Example, solver_answer: str | None) -> str | None:
    if solver_answer is None:
        return None
    if solver_answer in {chr(65 + i) for i in range(len(example.options))}:
        return solver_answer
    if example.source_dataset == "LogicalDeduction":
        return None
    normalized = solver_answer.strip().lower()
    targets = {"true": ("true",), "false": ("false",), "unknown": ("unknown", "uncertain")}
    for index, option in enumerate(example.options):
        text = option.lower()
        if any(token in text for token in targets.get(normalized, ())):
            return chr(65 + index)
    return None


def deterministic_random_solver(example: Example, seed: int) -> str:
    material = f"{seed}\0{example.source_dataset}\0{example.id}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return ("prolog", "prover9", "z3")[value % 3]


@dataclass(frozen=True)
class PredictionRecord:
    experiment_name: str
    model: str
    dataset: str
    source_dataset: str
    example_id: str
    example_sha256: str
    strategy: str
    selected_solver: str | None
    selection_valid: bool
    selection_response_id: str | None
    translation_response_id: str | None
    executable: bool
    solver_status: str
    solver_answer: str | None
    predicted_answer: str | None
    gold_answer: str
    correct: bool
    elapsed_seconds: float
    error: str
    solver_evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricRow:
    model: str
    dataset: str
    strategy: str
    n: int
    correct: int
    executable: int
    overll_acc: float
    exec_rate: float
    conditional_accuracy: float | None
    wilson_low: float
    wilson_high: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    proportion = correct / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def aggregate(records: Iterable[PredictionRecord]) -> list[MetricRow]:
    grouped: dict[tuple[str, str, str], list[PredictionRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.model, record.dataset, record.strategy)].append(record)
    rows: list[MetricRow] = []
    for (model, dataset, strategy), values in sorted(grouped.items()):
        n = len(values)
        correct = sum(item.correct for item in values)
        executable = sum(item.executable for item in values)
        conditional_correct = sum(item.correct for item in values if item.executable)
        low, high = wilson_interval(correct, n)
        rows.append(
            MetricRow(
                model=model,
                dataset=dataset,
                strategy=strategy,
                n=n,
                correct=correct,
                executable=executable,
                overll_acc=correct / n if n else 0.0,
                exec_rate=executable / n if n else 0.0,
                conditional_accuracy=conditional_correct / executable if executable else None,
                wilson_low=low,
                wilson_high=high,
            )
        )
    return rows


def validate_complete(
    records: Sequence[PredictionRecord],
    *,
    examples: Sequence[Example],
    models: Sequence[str],
    strategies: Sequence[str],
    benchmark: str,
) -> None:
    expected = {
        (
            model,
            benchmark,
            example.source_dataset,
            example.id,
            example_sha256(example),
            strategy,
        )
        for model in models
        for example in examples
        for strategy in strategies
    }
    observed = {
        (
            x.model,
            x.dataset,
            x.source_dataset,
            x.example_id,
            x.example_sha256,
            x.strategy,
        )
        for x in records
    }
    if len(observed) != len(records):
        raise ValueError("Prediction records contain duplicate experiment keys")
    missing, extra = expected - observed, observed - expected
    if missing or extra:
        raise ValueError(f"Incomplete results: missing={len(missing)}, extra={len(extra)}")


def sanity_checks(rows: Sequence[MetricRow]) -> list[str]:
    warnings: list[str] = []
    for row in rows:
        if row.overll_acc > row.exec_rate + 1e-12:
            warnings.append(
                f"Impossible strict metric: {row.model}/{row.dataset}/{row.strategy} "
                f"overll_acc={row.overll_acc:.4f} > exec_rate={row.exec_rate:.4f}"
            )
    return warnings


def load_jsonl(path: str | Path) -> list[PredictionRecord]:
    source = Path(path)
    if not source.exists():
        return []
    records: list[PredictionRecord] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                records.append(PredictionRecord(**payload))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"Invalid result line {source}:{line_number}: {exc}") from exc
    return records


def append_jsonl(path: str | Path, record: PredictionRecord) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
