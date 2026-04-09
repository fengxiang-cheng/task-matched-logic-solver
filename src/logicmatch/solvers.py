from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .errors import SolverError


# Every backend reports its verdict on one line of standard output. Prolog and
# Z3 programs print it themselves; the Prover9 driver derives it from which
# labeled goal was proved.
ANSWER_PATTERN = re.compile(r"^ANSWER:[ \t]*(\S+)[ \t]*$", re.MULTILINE)
STATEMENT_ANSWERS = ("true", "false", "unknown")
OPTION_LABELS = frozenset(chr(ord("A") + offset) for offset in range(26))
VALID_ANSWERS = frozenset(STATEMENT_ANSWERS) | OPTION_LABELS


def canonical_answer(value: str) -> str | None:
    """Return the protocol spelling of a verdict, ignoring letter case."""

    if value.lower() in STATEMENT_ANSWERS:
        return value.lower()
    if value.upper() in OPTION_LABELS:
        return value.upper()
    return None


# A model asked for bare source still occasionally wraps it in a Markdown
# fence. That is an artifact of the chat channel rather than a property of the
# translation, so strip it instead of scoring the example non-executable.
FENCE_PATTERN = re.compile(r"^\s*```[^\n]*\n(.*?)\n\s*```\s*$", re.DOTALL)


@dataclass(frozen=True)
class SolverResult:
    solver: str
    executable: bool
    answer: str | None
    status: str
    elapsed_seconds: float
    evidence: str = ""
    error: str = ""


def _resolve_binary(
    candidates: Iterable[str], *, relative_to: Path | None = Path(__file__).resolve().parents[2]
) -> str | None:
    for candidate in candidates:
        path = str(relative_to / candidate) if relative_to is not None else candidate
        resolved = shutil.which(path)
        if resolved:
            return str(Path(resolved).absolute())
    return None


def strip_fence(source: str) -> str:
    match = FENCE_PATTERN.match(source)
    return match.group(1) if match else source.strip()


def read_answer(output: str) -> str:
    answers = ANSWER_PATTERN.findall(output)
    if not answers:
        raise SolverError(f"No ANSWER line in output: {output[-800:]}")
    distinct = {canonical_answer(answer) or answer for answer in answers}
    if len(distinct) != 1:
        raise SolverError(f"Conflicting ANSWER lines: {sorted(distinct)}")
    answer = distinct.pop()
    if answer not in VALID_ANSWERS:
        raise SolverError(f"Unrecognized answer {answer!r}")
    return answer


def _subprocess_environment() -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}


# ---------------------------------------------------------------------------
# Z3: the translation is a Python program, so it runs in a restricted child
# interpreter rather than in this process.
# ---------------------------------------------------------------------------

# Imports are limited to z3 and modules that only compute, the interpreter runs
# isolated from the environment, and the resource limits below cap CPU, address
# space and file size. This constrains an ordinary generated program to the job
# it was asked to do; it is not a security boundary against code written to
# escape it, which would need OS-level sandboxing.
Z3_SANDBOX_RUNNER = '''
import builtins
import resource
import sys

ALLOWED_MODULES = frozenset({
    "z3", "math", "cmath", "itertools", "functools", "operator", "fractions",
    "decimal", "collections", "string", "re", "copy", "heapq", "bisect",
    "typing", "dataclasses", "enum", "numbers", "abc", "random", "statistics",
})

import z3  # imported eagerly before imports are restricted

program = open(sys.argv[1], encoding="utf-8").read()
cpu_seconds = int(sys.argv[2])

MEGABYTE = 1024 * 1024


def limit(kind, value):
    # Which limits an operating system enforces varies, and a hard limit below
    # the requested value must be respected rather than raised. Lower what can
    # be lowered and leave the rest to the parent's wall-clock timeout.
    try:
        soft, hard = resource.getrlimit(kind)
    except (ValueError, OSError):
        return
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    try:
        resource.setrlimit(kind, (value, hard))
    except (ValueError, OSError):
        pass


limit(resource.RLIMIT_FSIZE, 0)
limit(resource.RLIMIT_AS, 4096 * MEGABYTE)
limit(resource.RLIMIT_CPU, cpu_seconds)

real_import = builtins.__import__


def guarded_import(name, *arguments, **keywords):
    if name.partition(".")[0] not in ALLOWED_MODULES:
        raise ImportError("module %r is not available in this sandbox" % name)
    return real_import(name, *arguments, **keywords)


builtins.__import__ = guarded_import

WITHHELD = {"open", "exec", "eval", "compile", "input", "breakpoint", "help"}
sandbox_builtins = {
    name: getattr(builtins, name) for name in dir(builtins) if name not in WITHHELD
}
sandbox_builtins["__import__"] = guarded_import

exec(
    compile(program, "<translation>", "exec"),
    {"__name__": "__main__", "__builtins__": sandbox_builtins},
)
'''


class Z3Backend:
    name = "z3"

    def __init__(self, timeout_seconds: int = 30) -> None:
        self.timeout_seconds = timeout_seconds

    def solve(self, source: str) -> SolverResult:
        started = time.monotonic()
        try:
            program = strip_fence(source)
            with tempfile.TemporaryDirectory(prefix="logicmatch-z3-") as temporary:
                directory = Path(temporary)
                runner = directory / "runner.py"
                runner.write_text(Z3_SANDBOX_RUNNER, encoding="utf-8")
                path = directory / "program.py"
                path.write_text(program, encoding="utf-8")
                completed = subprocess.run(
                    [
                        sys.executable, "-I", str(runner),
                        str(path), str(self.timeout_seconds),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds + 5,
                    check=False,
                    cwd=temporary,
                    env=_subprocess_environment(),
                )
            combined = f"{completed.stdout}\n{completed.stderr}".strip()
            if completed.returncode != 0:
                raise SolverError(f"Z3 exit={completed.returncode}; output={combined[-800:]}")
            answer = read_answer(combined)
            return SolverResult(
                self.name, True, answer, "success", time.monotonic() - started, combined[-2000:]
            )
        except subprocess.TimeoutExpired:
            return SolverResult(self.name, False, None, "timeout", time.monotonic() - started, error="Z3 timeout")
        except Exception as exc:
            return SolverResult(
                self.name, False, None, "execution_error", time.monotonic() - started, error=f"{type(exc).__name__}: {exc}"
            )


# ---------------------------------------------------------------------------
# Prolog
# ---------------------------------------------------------------------------

# The harness query driver: SLD resolution under a depth bound.
PROLOG_DRIVER = """:- set_prolog_flag(unknown, fail).

solve(A) :-
    call_with_depth_limit((answer(A), A \\== unknown), 40, Result),
    Result \\== depth_limit_exceeded,
    !.
main :- ( solve(A) -> true ; A = unknown ), format("ANSWER: ~w~n", [A]), halt."""
PROLOG_MAIN_CLAUSE = re.compile(r"^main\s*(?::-|\.)", re.MULTILINE)
PROLOG_ANSWER_CLAUSE = re.compile(r"^answer\s*\(", re.MULTILINE)


def drop_main_clause(program: str) -> str:
    """Remove any `main` clause the model wrote, so only the harness driver runs it."""

    kept: list[str] = []
    in_main = False
    for line in program.splitlines():
        if not in_main and PROLOG_MAIN_CLAUSE.match(line):
            in_main = not line.rstrip().endswith(".")
            continue
        if in_main:
            in_main = not line.rstrip().endswith(".")
            continue
        kept.append(line)
    return "\n".join(kept)


class PrologBackend:
    name = "prolog"

    def __init__(self, timeout_seconds: int = 30, binary: str | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.binary = binary
        if not self.binary:
            configured = os.environ.get("LOGICMATCH_PROLOG_BIN")
            if configured:
                self.binary = _resolve_binary((str(Path(configured).expanduser()),))
            else:
                self.binary = _resolve_binary(("swipl",), relative_to=None)

    def solve(self, source: str) -> SolverResult:
        started = time.monotonic()
        if not self.binary:
            return SolverResult(self.name, False, None, "solver_unavailable", 0.0, error="No Prolog binary found")
        try:
            program = drop_main_clause(strip_fence(source))
            if PROLOG_ANSWER_CLAUSE.search(program):
                program = f"{program}\n{PROLOG_DRIVER}"
            with tempfile.TemporaryDirectory(prefix="logicmatch-prolog-") as temporary:
                path = Path(temporary) / "program.pl"
                path.write_text(program + "\n", encoding="utf-8")
                # SWI-Prolog's ``-f`` takes an argument, so the init file must
                # be disabled explicitly with ``-f none``; passing a bare
                # ``-f`` makes it read the next token as a file name.
                command = [
                    self.binary, "-q", "-f", "none", "-g", "main", "-t", "halt", str(path)
                ]
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                    cwd=temporary,
                    env=_subprocess_environment(),
                )
            combined = f"{completed.stdout}\n{completed.stderr}".strip()
            if completed.returncode != 0:
                raise SolverError(f"Prolog exit={completed.returncode}; output={combined[-800:]}")
            answer = read_answer(combined)
            return SolverResult(
                self.name, True, answer, "success", time.monotonic() - started, combined[-2000:]
            )
        except subprocess.TimeoutExpired:
            return SolverResult(self.name, False, None, "timeout", time.monotonic() - started, error="Prolog timeout")
        except Exception as exc:
            return SolverResult(
                self.name, False, None, "execution_error", time.monotonic() - started, error=f"{type(exc).__name__}: {exc}"
            )


# ---------------------------------------------------------------------------
# Prover9
# ---------------------------------------------------------------------------


class _Cancelled(Exception):
    """Raised in a goal whose outcome no longer matters because an earlier goal was proved."""


class _GoalRun:
    """The live Prover9 process of one goal, so it can be stopped from another thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self.cancelled = False

    def track(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._process = process
            if self.cancelled:
                process.kill()

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            if self._process is not None and self._process.poll() is None:
                self._process.kill()


class Prover9Backend:
    name = "prover9"

    # A translation states its theory once and lists one labeled goal per
    # candidate answer, such as `Dull(Bea) # label(true).`, in `formulas(goals)`.
    GOALS_LIST = re.compile(r"formulas\(goals\)\.(.*?)end_of_list\.", re.DOTALL)
    GOAL_LABEL = re.compile(r"#\s*label\(\s*\"?([^)\"\s]+)\"?\s*\)")

    def __init__(self, timeout_seconds: int = 30, binary: str | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.binary = binary or _resolve_binary((".tools/bin/prover9",))

    @classmethod
    def split_goals(cls, source: str) -> tuple[str, list[tuple[str, str]]]:
        """Split a translation into its theory and one single-goal block per labeled goal."""

        theory = cls.GOALS_LIST.sub("", source).strip()
        formulas = [
            formula.strip()
            for block in cls.GOALS_LIST.findall(source)
            for formula in re.split(r"\.(?=\s|$)", re.sub(r"%[^\n]*", "", block))
            if formula.strip()
        ]
        if not formulas:
            raise SolverError("Translation contains no goal in a formulas(goals) list")
        goals = []
        for formula in formulas:
            match = cls.GOAL_LABEL.search(formula)
            if match is None:
                raise SolverError(f"Goal has no label: {formula}")
            label = canonical_answer(match.group(1)) or match.group(1)
            goals.append((label, f"formulas(goals).\n  {formula}.\nend_of_list."))
        labels = [label for label, _ in goals]
        if len(set(labels)) != len(labels):
            raise SolverError(f"Duplicate goal labels: {labels}")
        return theory, goals

    def solve(self, source: str) -> SolverResult:
        started = time.monotonic()
        if not self.binary:
            return SolverResult(self.name, False, None, "solver_unavailable", 0.0, error="No Prover9 binary found")
        try:
            theory, goals = self.split_goals(strip_fence(source))
            outcomes, proved_index = self._prove_all(theory, goals, started + self.timeout_seconds)
            evidence = [
                f"[{label}] {outcome[1][-1200:] if isinstance(outcome, tuple) else type(outcome).__name__}"
                for (label, _), outcome in zip(goals, outcomes)
            ]
            answer: str | None = None
            if proved_index is not None:
                answer = goals[proved_index][0]
            else:
                # With no goal proved, a failed search outranks an unfinished one.
                for outcome in outcomes:
                    if isinstance(outcome, Exception) and not isinstance(outcome, subprocess.TimeoutExpired):
                        raise outcome
                if any(isinstance(outcome, subprocess.TimeoutExpired) for outcome in outcomes):
                    raise subprocess.TimeoutExpired(cmd=[self.binary], timeout=self.timeout_seconds)
                labels = {label for label, _ in goals}
                # A true/false/unknown question states only the two provable
                # verdicts as goals; neither proving is the third verdict.
                if labels == {"true", "false"}:
                    answer = "unknown"
                else:
                    raise SolverError(f"No goal was proved among {sorted(labels)}")
            if answer not in VALID_ANSWERS:
                raise SolverError(f"Unrecognized goal label {answer!r}")
            return SolverResult(
                self.name, True, answer, "success", time.monotonic() - started, "\n".join(evidence)[-4000:]
            )
        except subprocess.TimeoutExpired:
            return SolverResult(self.name, False, None, "timeout", time.monotonic() - started, error="Prover9 timeout")
        except Exception as exc:
            return SolverResult(
                self.name, False, None, "execution_error", time.monotonic() - started, error=f"{type(exc).__name__}: {exc}"
            )

    def _prove_all(
        self, theory: str, goals: list[tuple[str, str]], deadline: float
    ) -> tuple[list[tuple[bool, str] | Exception], int | None]:
        """Prove every goal concurrently; the first proof stops the others."""

        runs = [_GoalRun() for _ in goals]
        outcomes: list[tuple[bool, str] | Exception] = [_Cancelled() for _ in goals]
        proved_index: int | None = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(goals)) as pool:
            futures = {
                pool.submit(self._prove, theory, block, deadline, run): index
                for index, ((_, block), run) in enumerate(zip(goals, runs))
            }
            for future in concurrent.futures.as_completed(futures):
                index = futures[future]
                try:
                    outcomes[index] = future.result()
                except Exception as exc:
                    outcomes[index] = exc
                if proved_index is None and isinstance(outcomes[index], tuple) and outcomes[index][0]:
                    proved_index = index
                    for run in runs:
                        run.cancel()
        return outcomes, proved_index

    def _prove(
        self, theory: str, goal_block: str, deadline: float, run: _GoalRun | None = None
    ) -> tuple[bool, str]:
        """Prove one goal block from ``theory`` within the remaining time."""

        budget = int(deadline - time.monotonic())
        if budget < 1:
            raise subprocess.TimeoutExpired(cmd=[self.binary], timeout=budget)
        return self._attempt(theory, goal_block, budget, run)

    def _attempt(
        self, theory: str, goal_block: str, budget: int, run: _GoalRun | None = None
    ) -> tuple[bool, str]:
        if run is not None and run.cancelled:
            raise _Cancelled()
        source = (
            # Otherwise Horn inputs with several negative clauses keep searching past the first proof.
            "clear(auto_denials).\n"
            + f"assign(max_seconds,{budget}).\n"
            + theory
            + "\n"
            + goal_block
            + "\n"
        )
        process = subprocess.Popen(
            [self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C"},
        )
        if run is not None:
            run.track(process)
        try:
            stdout, stderr = process.communicate(source, timeout=budget + 2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        if run is not None and run.cancelled:
            raise _Cancelled()
        return self._classify(process.returncode, stdout, stderr, budget)

    def _classify(self, returncode: int, stdout: str, stderr: str, budget: int) -> tuple[bool, str]:
        output = f"{stdout}\n{stderr}"
        if returncode == 0 and "THEOREM PROVED" in output:
            return True, output
        # Prover9's documented exit statuses distinguish an exhausted search
        # (2) from a fatal parse/runtime error (1) and resource limits (3--7).
        # Do not inspect loose output substrings here: every run echoes the
        # input's ``assign(max_seconds, ...)`` and many fatal errors contain
        # generic failure wording.
        if returncode == 2:
            return False, output
        if returncode == 0:
            raise SolverError(
                "Prover9 exited after finding a proof but emitted no "
                f"THEOREM PROVED marker: {output[-1000:]}"
            )
        if returncode == 4:
            raise subprocess.TimeoutExpired(
                cmd=[self.binary], timeout=budget, output=stdout, stderr=stderr,
            )
        reason = {
            1: "fatal error",
            3: "memory limit exceeded",
            5: "given-clause limit exceeded",
            6: "kept-clause limit exceeded",
            7: "search terminated by action",
            101: "interrupted",
            102: "segmentation fault",
        }.get(returncode, "unexpected termination")
        raise SolverError(
            f"Prover9 {reason} (exit={returncode}): {output[-1000:]}"
        )


def create_backend(name: str, timeout_seconds: int = 30):
    if name == "z3":
        return Z3Backend(timeout_seconds)
    if name == "prolog":
        return PrologBackend(timeout_seconds)
    if name == "prover9":
        return Prover9Backend(timeout_seconds)
    raise ValueError(f"Unknown solver: {name}")
