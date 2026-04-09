#!/usr/bin/env python3
"""Run a command while enforcing a minimum OpenRouter credit balance.

The API key is read exclusively from ``OPENROUTER_API_KEY``. The guard checks
the free credits before starting the child and periodically while it runs.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Callable, Mapping, Sequence, TextIO


CREDITS_URL = "https://openrouter.ai/api/v1/credits"
EXIT_BUDGET_BLOCKED = 3
EXIT_CREDIT_CHECK_FAILED = 4
MIN_POLL_SECONDS = 15.0
MAX_POLL_SECONDS = 30.0


class CreditCheckError(RuntimeError):
    """Raised when the credit balance cannot be established safely."""


@dataclass(frozen=True)
class CreditSnapshot:
    total_credits: Decimal
    total_usage: Decimal

    @property
    def remaining(self) -> Decimal:
        return self.total_credits - self.total_usage


def parse_credit_response(payload: Mapping[str, object]) -> CreditSnapshot:
    """Parse the documented OpenRouter credits response without using floats."""

    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise CreditCheckError("credits response is missing the data object")

    try:
        total_credits = Decimal(str(data["total_credits"]))
        total_usage = Decimal(str(data["total_usage"]))
    except (KeyError, InvalidOperation, TypeError, ValueError) as exc:
        raise CreditCheckError("credits response contains invalid totals") from exc

    if not total_credits.is_finite() or not total_usage.is_finite():
        raise CreditCheckError("credits response contains non-finite totals")
    if total_credits < 0 or total_usage < 0:
        raise CreditCheckError("credits response contains negative totals")
    return CreditSnapshot(total_credits=total_credits, total_usage=total_usage)


def fetch_credit_snapshot(api_key: str, timeout_seconds: float) -> CreditSnapshot:
    """Fetch one credit snapshot from OpenRouter's non-generation endpoint."""

    request = urllib.request.Request(
        CREDITS_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "LogicMatch budget guard/0.1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise CreditCheckError(f"credits endpoint returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
        raise CreditCheckError("credits endpoint could not be reached") from exc
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise CreditCheckError("credits endpoint returned invalid JSON") from exc

    if not isinstance(payload, Mapping):
        raise CreditCheckError("credits response is not a JSON object")
    return parse_credit_response(payload)


def stop_child(process: subprocess.Popen[object], grace_seconds: float) -> None:
    """Stop only the guarded child process group, escalating after a grace period."""

    if process.poll() is not None:
        return

    def send(sig: signal.Signals) -> None:
        if os.name == "posix":
            os.killpg(process.pid, sig)
        else:  # pragma: no cover - the experiment environment is POSIX
            process.send_signal(sig)

    send(signal.SIGINT)
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    send(signal.SIGTERM)
    try:
        process.wait(timeout=max(1.0, grace_seconds / 2))
        return
    except subprocess.TimeoutExpired:
        pass

    if os.name == "posix":
        os.killpg(process.pid, signal.SIGKILL)
    else:  # pragma: no cover - the experiment environment is POSIX
        process.kill()
    process.wait()


FetchCredits = Callable[[str, float], CreditSnapshot]
StartProcess = Callable[..., subprocess.Popen[object]]
StopProcess = Callable[[subprocess.Popen[object], float], None]


def run_guarded(
    command: Sequence[str],
    *,
    reserve_usd: Decimal,
    poll_seconds: float = 20.0,
    request_timeout_seconds: float = 10.0,
    grace_seconds: float = 10.0,
    max_consecutive_check_failures: int = 3,
    environ: Mapping[str, str] | None = None,
    fetcher: FetchCredits = fetch_credit_snapshot,
    process_factory: StartProcess = subprocess.Popen,
    stopper: StopProcess = stop_child,
    output: TextIO = sys.stderr,
) -> int:
    """Run ``command`` and stop it if a check finds remaining credits at or below the reserve."""

    if not command:
        raise ValueError("a child command is required")
    if reserve_usd < 0:
        raise ValueError("reserve_usd must be non-negative")
    if not MIN_POLL_SECONDS <= poll_seconds <= MAX_POLL_SECONDS:
        raise ValueError(
            f"poll_seconds must be between {MIN_POLL_SECONDS:g} and {MAX_POLL_SECONDS:g}"
        )
    if request_timeout_seconds <= 0 or grace_seconds <= 0:
        raise ValueError("timeouts must be positive")
    if max_consecutive_check_failures <= 0:
        raise ValueError("max_consecutive_check_failures must be positive")

    environment = os.environ if environ is None else environ
    api_key = environment.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print("Budget guard: OPENROUTER_API_KEY is not set; command was not started.", file=output)
        return EXIT_CREDIT_CHECK_FAILED

    consecutive_check_failures = 0
    try:
        snapshot = fetcher(api_key, request_timeout_seconds)
    except CreditCheckError as exc:
        safe_message = str(exc).replace(api_key, "[REDACTED]")
        print(f"Budget guard: preflight credit check failed ({safe_message}); command was not started.", file=output)
        return EXIT_CREDIT_CHECK_FAILED

    print(
        f"Budget guard: available ${snapshot.remaining:.6f}; reserved ${reserve_usd:.6f}.",
        file=output,
        flush=True,
    )
    if snapshot.remaining <= reserve_usd:
        print("Budget guard: reserve threshold reached; command was not started.", file=output)
        return EXIT_BUDGET_BLOCKED

    popen_kwargs: dict[str, object] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    process = process_factory(list(command), **popen_kwargs)

    try:
        while True:
            try:
                return process.wait(timeout=poll_seconds)
            except subprocess.TimeoutExpired:
                pass

            try:
                snapshot = fetcher(api_key, request_timeout_seconds)
            except CreditCheckError as exc:
                consecutive_check_failures += 1
                safe_message = str(exc).replace(api_key, "[REDACTED]")
                print(
                    "Budget guard: credit check failed "
                    f"({safe_message}); failure {consecutive_check_failures}/"
                    f"{max_consecutive_check_failures}.",
                    file=output,
                    flush=True,
                )
                if consecutive_check_failures >= max_consecutive_check_failures:
                    print(
                        "Budget guard: repeated credit checks failed; stopping the batch.",
                        file=output,
                        flush=True,
                    )
                    stopper(process, grace_seconds)
                    return EXIT_CREDIT_CHECK_FAILED
                continue

            consecutive_check_failures = 0
            print(
                f"Budget guard: available ${snapshot.remaining:.6f}; reserved ${reserve_usd:.6f}.",
                file=output,
                flush=True,
            )
            if snapshot.remaining <= reserve_usd:
                print("Budget guard: reserve threshold reached; stopping the batch.", file=output, flush=True)
                stopper(process, grace_seconds)
                return EXIT_BUDGET_BLOCKED
    except KeyboardInterrupt:
        print("Budget guard: interrupted; stopping the batch.", file=output, flush=True)
        stopper(process, grace_seconds)
        return 130


def _decimal_argument(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("must be a decimal number") from exc
    if not parsed.is_finite() or parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative finite amount")
    return parsed


def _poll_argument(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not MIN_POLL_SECONDS <= parsed <= MAX_POLL_SECONDS:
        raise argparse.ArgumentTypeError(
            f"must be between {MIN_POLL_SECONDS:g} and {MAX_POLL_SECONDS:g} seconds"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a command while preserving a minimum OpenRouter credit balance."
    )
    parser.add_argument("--reserve-usd", required=True, type=_decimal_argument)
    parser.add_argument("--poll-seconds", type=_poll_argument, default=20.0)
    parser.add_argument("--request-timeout-seconds", type=float, default=10.0)
    parser.add_argument("--grace-seconds", type=float, default=10.0)
    parser.add_argument("--max-credit-check-failures", type=int, default=3)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        build_parser().error("a child command is required after --")
    return run_guarded(
        command,
        reserve_usd=args.reserve_usd,
        poll_seconds=args.poll_seconds,
        request_timeout_seconds=args.request_timeout_seconds,
        grace_seconds=args.grace_seconds,
        max_consecutive_check_failures=args.max_credit_check_failures,
    )


if __name__ == "__main__":
    sys.exit(main())
