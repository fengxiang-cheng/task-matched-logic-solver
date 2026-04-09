from __future__ import annotations

import json
from pathlib import Path

from logicmatch.evaluation import PredictionRecord
from logicmatch.report import (
    referenced_response_ids,
    select_active_records,
    write_api_usage,
)


def record(
    *,
    source_dataset: str = "ProofWriter",
    example_hash: str = "example-v1",
    translation_id: str | None = "translation-a",
    selection_id: str | None = "selection-a",
    correct: bool = True,
) -> PredictionRecord:
    return PredictionRecord(
        experiment_name="experiment",
        model="model",
        dataset="Mixed",
        source_dataset=source_dataset,
        example_id="1",
        example_sha256=example_hash,
        strategy="llm_task_matched",
        selected_solver="z3",
        selection_valid=True,
        selection_response_id=selection_id,
        translation_response_id=translation_id,
        executable=True,
        solver_status="success",
        solver_answer="true",
        predicted_answer="A" if correct else "B",
        gold_answer="A",
        correct=correct,
        elapsed_seconds=0.1,
        error="",
    )


def test_active_records_keep_last_record_per_full_source_key() -> None:
    first_attempt = record(correct=False)
    retried = record(correct=True)
    other_source = record(source_dataset="PrOntoQA")
    changed_content = record(example_hash="example-v2")

    active = select_active_records([first_attempt, retried, other_source, changed_content])

    assert len(active) == 3
    assert retried in active
    assert first_attempt not in active
    assert {item.source_dataset for item in active} == {"ProofWriter", "PrOntoQA"}
    assert {item.example_sha256 for item in active} == {"example-v1", "example-v2"}


def test_api_usage_counts_only_referenced_unique_ids(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    payloads = {
        "translation-a": {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "cost": 0.01,
            }
        },
        "selection-a": {
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "total_tokens": 4,
                "cost": 0.02,
            }
        },
        "unrelated": {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 1000,
                "total_tokens": 2000,
                "cost": 99.0,
            }
        },
    }
    for response_id, payload in payloads.items():
        (raw / f"{response_id}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    records = [record(), record()]
    ids = referenced_response_ids(records)
    totals = write_api_usage(raw, tmp_path / "usage.json", response_ids=ids)

    assert ids == {"translation-a", "selection-a"}
    assert totals == {
        "requests": 2,
        "requests_with_complete_usage": 2,
        "requests_missing_usage": 0,
        "prompt_tokens": 13,
        "completion_tokens": 3,
        "total_tokens": 16,
        "prompt_tokens_known": 13,
        "completion_tokens_known": 3,
        "total_tokens_known": 16,
        "cost_usd": 0.03,
        "known_cost_usd": 0.03,
        "cost_lower_bound_usd": 0.03,
        "usage_complete": True,
        "cost_complete": True,
    }


def test_api_usage_marks_missing_usage_as_unknown_not_zero(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "known.json").write_text(
        json.dumps(
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                    "cost": 0.01,
                }
            }
        ),
        encoding="utf-8",
    )
    (raw / "missing.json").write_text(
        json.dumps({"choices": [{"message": {"content": None}}]}),
        encoding="utf-8",
    )

    output = tmp_path / "usage.json"
    totals = write_api_usage(
        raw,
        output,
        response_ids={"known", "missing"},
    )

    assert totals == {
        "requests": 2,
        "requests_with_complete_usage": 1,
        "requests_missing_usage": 1,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "prompt_tokens_known": 10,
        "completion_tokens_known": 2,
        "total_tokens_known": 12,
        "cost_usd": None,
        "known_cost_usd": 0.01,
        "cost_lower_bound_usd": 0.01,
        "usage_complete": False,
        "cost_complete": False,
    }
    assert json.loads(output.read_text(encoding="utf-8")) == totals
