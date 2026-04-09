from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Collection, Sequence

from .evaluation import MetricRow, PredictionRecord, aggregate, sanity_checks


def write_metrics(rows: Sequence[MetricRow], output_dir: str | Path) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].to_dict()) if rows else [
        "model", "dataset", "strategy", "n", "correct", "executable", "overll_acc",
        "exec_rate", "conditional_accuracy", "wilson_low", "wilson_high",
    ]
    with (destination / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row.to_dict() for row in rows)
    (destination / "metrics.json").write_text(
        json.dumps([row.to_dict() for row in rows], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (destination / "sanity_checks.txt").write_text("\n".join(sanity_checks(rows)) + "\n", encoding="utf-8")


def write_api_usage(
    raw_response_dir: str | Path,
    output_path: str | Path,
    response_ids: Collection[str] | None = None,
) -> dict[str, object]:
    """Sum each selected unique raw API response exactly once.

    Passing ``response_ids`` scopes the audit to responses referenced by the
    active prediction records. ``None`` retains the diagnostic all-files mode.
    """
    token_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    known_tokens = {field: 0 for field in token_fields}
    missing_fields = {field: 0 for field in (*token_fields, "cost")}
    known_cost = 0.0
    paths = sorted(Path(raw_response_dir).glob("*.json"))
    missing_raw_responses = 0
    if response_ids is not None:
        wanted = set(response_ids)
        # Filter existing directory entries instead of interpolating IDs
        # into paths, so even a malformed result file cannot escape the raw
        # response directory.
        paths = [path for path in paths if path.stem in wanted]
        missing_raw_responses = len(wanted - {path.stem for path in paths})
    requests = len(paths) + missing_raw_responses
    requests_missing_usage = missing_raw_responses
    for field in missing_fields:
        missing_fields[field] += missing_raw_responses
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            usage_payload = payload.get("usage")
            usage = usage_payload if isinstance(usage_payload, dict) else {}
        except (OSError, UnicodeError, AttributeError, json.JSONDecodeError, TypeError):
            requests_missing_usage += 1
            for field in missing_fields:
                missing_fields[field] += 1
            continue
        complete = True
        for field in token_fields:
            value = usage.get(field)
            if isinstance(value, int):
                known_tokens[field] += value
            else:
                missing_fields[field] += 1
                complete = False
        cost = usage.get("cost")
        if isinstance(cost, (int, float)):
            known_cost += float(cost)
        else:
            missing_fields["cost"] += 1
            complete = False
        if not complete:
            requests_missing_usage += 1
    usage_complete = requests_missing_usage == 0
    cost_complete = missing_fields["cost"] == 0
    totals: dict[str, object] = {
        "requests": requests,
        "requests_with_complete_usage": requests - requests_missing_usage,
        "requests_missing_usage": requests_missing_usage,
        "prompt_tokens": known_tokens["prompt_tokens"] if missing_fields["prompt_tokens"] == 0 else None,
        "completion_tokens": known_tokens["completion_tokens"] if missing_fields["completion_tokens"] == 0 else None,
        "total_tokens": known_tokens["total_tokens"] if missing_fields["total_tokens"] == 0 else None,
        "prompt_tokens_known": known_tokens["prompt_tokens"],
        "completion_tokens_known": known_tokens["completion_tokens"],
        "total_tokens_known": known_tokens["total_tokens"],
        "cost_usd": known_cost if cost_complete else None,
        "known_cost_usd": known_cost,
        "cost_lower_bound_usd": known_cost,
        "usage_complete": usage_complete,
        "cost_complete": cost_complete,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(totals, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return totals


def select_active_records(records: Sequence[PredictionRecord]) -> list[PredictionRecord]:
    """Keep the last appended record for each experiment key."""
    latest = {
        (
            record.model,
            record.dataset,
            record.source_dataset,
            record.example_id,
            record.example_sha256,
            record.strategy,
        ): record
        for record in records
    }
    return list(latest.values())


def referenced_response_ids(records: Sequence[PredictionRecord]) -> set[str]:
    """Return the unique response identities used by records."""
    return {
        response_id
        for record in records
        for response_id in (
            record.selection_response_id,
            record.translation_response_id,
        )
        if response_id
    }


def summarize_records(records: Sequence[PredictionRecord], output_dir: str | Path) -> list[MetricRow]:
    # JSONL is append-only so interrupted retry attempts remain auditable; the
    # last entry for an exact experiment key is the active result.
    rows = aggregate(select_active_records(records))
    write_metrics(rows, output_dir)
    return rows
