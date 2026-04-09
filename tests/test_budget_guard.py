from __future__ import annotations

import io
import subprocess
from decimal import Decimal

import pytest

from scripts.run_with_budget_guard import (
    EXIT_BUDGET_BLOCKED,
    EXIT_CREDIT_CHECK_FAILED,
    CreditCheckError,
    CreditSnapshot,
    parse_credit_response,
    run_guarded,
)


def test_parse_credit_response_calculates_remaining_exactly() -> None:
    snapshot = parse_credit_response(
        {"data": {"total_credits": 18, "total_usage": "11.417986472"}}
    )
    assert snapshot.remaining == Decimal("6.582013528")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"data": {}},
        {"data": {"total_credits": "NaN", "total_usage": 0}},
        {"data": {"total_credits": -1, "total_usage": 0}},
    ],
)
def test_parse_credit_response_rejects_invalid_payloads(payload: dict[str, object]) -> None:
    with pytest.raises(CreditCheckError):
        parse_credit_response(payload)


def test_preflight_threshold_blocks_without_starting_process() -> None:
    started = False

    def process_factory(*args: object, **kwargs: object) -> object:
        nonlocal started
        started = True
        raise AssertionError("process should not start")

    status = run_guarded(
        ["never-started"],
        reserve_usd=Decimal("2.5"),
        poll_seconds=15,
        environ={"OPENROUTER_API_KEY": "test-secret"},
        fetcher=lambda _key, _timeout: CreditSnapshot(Decimal("3"), Decimal("0.5")),
        process_factory=process_factory,
        output=io.StringIO(),
    )

    assert status == EXIT_BUDGET_BLOCKED
    assert started is False


class _WaitingProcess:
    pid = 12345

    def wait(self, timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired("fake-child", timeout)


def test_runtime_threshold_stops_child_and_never_prints_key() -> None:
    snapshots = iter(
        [
            CreditSnapshot(Decimal("10"), Decimal("1")),
            CreditSnapshot(Decimal("10"), Decimal("8")),
        ]
    )
    stopped: list[object] = []
    output = io.StringIO()

    status = run_guarded(
        ["fake-child"],
        reserve_usd=Decimal("2"),
        poll_seconds=15,
        environ={"OPENROUTER_API_KEY": "private-test-key"},
        fetcher=lambda _key, _timeout: next(snapshots),
        process_factory=lambda *args, **kwargs: _WaitingProcess(),
        stopper=lambda process, _grace: stopped.append(process),
        output=output,
    )

    assert status == EXIT_BUDGET_BLOCKED
    assert len(stopped) == 1
    assert "private-test-key" not in output.getvalue()


def test_runtime_check_failure_stops_child_and_redacts_secret() -> None:
    calls = 0
    stopped: list[object] = []
    output = io.StringIO()

    def fetcher(key: str, _timeout: float) -> CreditSnapshot:
        nonlocal calls
        calls += 1
        if calls == 1:
            return CreditSnapshot(Decimal("10"), Decimal("1"))
        raise CreditCheckError(f"accidental secret {key}")

    status = run_guarded(
        ["fake-child"],
        reserve_usd=Decimal("2"),
        poll_seconds=15,
        environ={"OPENROUTER_API_KEY": "private-test-key"},
        fetcher=fetcher,
        process_factory=lambda *args, **kwargs: _WaitingProcess(),
        stopper=lambda process, _grace: stopped.append(process),
        max_consecutive_check_failures=1,
        output=output,
    )

    assert status == EXIT_CREDIT_CHECK_FAILED
    assert len(stopped) == 1
    assert "private-test-key" not in output.getvalue()
    assert "[REDACTED]" in output.getvalue()


class _EventuallyDoneProcess:
    pid = 12346

    def __init__(self) -> None:
        self.wait_calls = 0

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.wait_calls < 4:
            raise subprocess.TimeoutExpired("fake-child", timeout)
        return 0


def test_single_runtime_check_failure_is_tolerated() -> None:
    calls = 0
    process = _EventuallyDoneProcess()

    def fetcher(_key: str, _timeout: float) -> CreditSnapshot:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise CreditCheckError("temporary network error")
        return CreditSnapshot(Decimal("10"), Decimal("1"))

    status = run_guarded(
        ["fake-child"],
        reserve_usd=Decimal("2"),
        poll_seconds=15,
        environ={"OPENROUTER_API_KEY": "private-test-key"},
        fetcher=fetcher,
        process_factory=lambda *args, **kwargs: process,
        stopper=lambda _process, _grace: pytest.fail("child should not be stopped"),
        output=io.StringIO(),
    )

    assert status == 0
