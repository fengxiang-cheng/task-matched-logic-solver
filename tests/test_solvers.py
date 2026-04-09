from __future__ import annotations

import concurrent.futures
import subprocess
import time
from types import SimpleNamespace

import pytest

from logicmatch.errors import SolverError
from logicmatch.prompts import (
    PROLOG_RULES,
    PROLOG_SATISFIABILITY_EXEMPLAR,
    PROLOG_STATEMENT_PROVING_EXEMPLAR,
    PROVER9_SATISFIABILITY_EXEMPLAR,
    PROVER9_STATEMENT_PROVING_EXEMPLAR,
    Z3_SATISFIABILITY_EXEMPLAR,
    Z3_STATEMENT_PROVING_EXEMPLAR,
)
from logicmatch.solvers import (
    PrologBackend,
    Prover9Backend,
    Z3Backend,
    read_answer,
    strip_fence,
)


STATEMENT_EXEMPLARS = {
    "prolog": (PrologBackend, PROLOG_STATEMENT_PROVING_EXEMPLAR),
    "prover9": (Prover9Backend, PROVER9_STATEMENT_PROVING_EXEMPLAR),
    "z3": (Z3Backend, Z3_STATEMENT_PROVING_EXEMPLAR),
}

SATISFIABILITY_EXEMPLARS = {
    "prolog": (PrologBackend, PROLOG_SATISFIABILITY_EXEMPLAR),
    "prover9": (Prover9Backend, PROVER9_SATISFIABILITY_EXEMPLAR),
    "z3": (Z3Backend, Z3_SATISFIABILITY_EXEMPLAR),
}


@pytest.mark.parametrize("solver", sorted(STATEMENT_EXEMPLARS))
def test_statement_exemplar_is_executable_and_agrees(solver: str) -> None:
    """Every prompt exemplar must run and reach the answer it demonstrates.

    The exemplars are the only worked translations the models ever see, so a
    silently broken one would teach a pattern the backend cannot execute.
    """

    backend, source = STATEMENT_EXEMPLARS[solver]
    result = backend().solve(source)
    assert result.executable, result.error
    assert result.answer == "unknown"


@pytest.mark.parametrize("solver", sorted(SATISFIABILITY_EXEMPLARS))
def test_satisfiability_exemplar_is_executable_and_agrees(solver: str) -> None:
    backend, source = SATISFIABILITY_EXEMPLARS[solver]
    result = backend().solve(source)
    assert result.executable, result.error
    assert result.answer == "B"


@pytest.mark.parametrize("solver", sorted(STATEMENT_EXEMPLARS))
def test_markdown_fences_are_not_scored_as_translation_failures(solver: str) -> None:
    backend, source = STATEMENT_EXEMPLARS[solver]
    fenced = f"```\n{source}\n```"
    result = backend().solve(fenced)
    assert result.executable, result.error
    assert result.answer == "unknown"


def test_prolog_driver_is_supplied_by_the_harness() -> None:
    assert "main" not in PROLOG_RULES
    assert "main" not in PROLOG_STATEMENT_PROVING_EXEMPLAR
    assert "main" not in PROLOG_SATISFIABILITY_EXEMPLAR


def test_prolog_main_clause_written_by_the_model_is_replaced() -> None:
    written = PROLOG_STATEMENT_PROVING_EXEMPLAR + (
        '\nmain :- once(answer(A)),\n    format("ANSWER: wrong~n", [A]),\n    halt.'
    )
    result = PrologBackend().solve(written)
    assert result.executable, result.error
    assert result.answer == "unknown"


def test_prolog_clause_order_decides_within_the_depth_bound() -> None:
    """The first clause succeeding within the bound wins, even if a later one is shallower."""

    rules = "deep(0).\ndeep(N) :- N > 0, M is N - 1, deep(M).\n"
    shallower_later = rules + "answer(true) :- deep(12).\nanswer(false).\n"
    deeper_first = rules + "answer(true) :- deep(400).\nanswer(false).\n"

    assert PrologBackend().solve(shallower_later).answer == "true"
    assert PrologBackend().solve(deeper_first).answer == "false"


def test_prolog_program_without_answer_clauses_gets_no_driver() -> None:
    result = PrologBackend().solve("p(a).\n")
    assert not result.executable


def test_strip_fence_keeps_unfenced_source_intact() -> None:
    source = "wumpus(alex).\njompus(X) :- wumpus(X)."
    assert strip_fence(source) == source
    assert strip_fence(f"```prolog\n{source}\n```") == source


def test_read_answer_rejects_output_without_a_verdict() -> None:
    with pytest.raises(SolverError, match="No ANSWER line"):
        read_answer("Warning: singleton variables\n")


def test_read_answer_rejects_contradictory_verdicts() -> None:
    with pytest.raises(SolverError, match="Conflicting ANSWER lines"):
        read_answer("ANSWER: true\nANSWER: false\n")


def test_read_answer_rejects_a_value_outside_the_protocol() -> None:
    with pytest.raises(SolverError, match="Unrecognized answer"):
        read_answer("ANSWER: maybe\n")


@pytest.mark.parametrize(
    ("printed", "expected"),
    [("True", "true"), ("FALSE", "false"), ("Unknown", "unknown"), ("b", "B")],
)
def test_read_answer_ignores_letter_case(printed: str, expected: str) -> None:
    assert read_answer(f"ANSWER: {printed}\n") == expected


def test_read_answer_does_not_count_case_variants_as_conflicting() -> None:
    assert read_answer("ANSWER: True\nANSWER: true\n") == "true"


def test_z3_program_printing_a_capitalized_verdict_is_executable() -> None:
    source = Z3_STATEMENT_PROVING_EXEMPLAR.replace('"ANSWER: unknown"', '"ANSWER: Unknown"')
    result = Z3Backend().solve(source)
    assert result.executable, result.error
    assert result.answer == "unknown"


def test_prover9_goal_labels_ignore_letter_case() -> None:
    source = PROVER9_SATISFIABILITY_EXEMPLAR.replace("# label(B)", "# label(b)")
    _, goals = Prover9Backend.split_goals(source)
    assert [label for label, _ in goals] == ["A", "B", "C"]
    result = Prover9Backend().solve(source)
    assert result.executable, result.error
    assert result.answer == "B"


def test_prover9_reports_unknown_when_neither_verdict_is_proved() -> None:
    result = Prover9Backend().solve(PROVER9_STATEMENT_PROVING_EXEMPLAR)
    assert result.answer == "unknown"


def test_prover9_stops_at_the_first_proved_goal() -> None:
    theory, goals = Prover9Backend.split_goals(PROVER9_SATISFIABILITY_EXEMPLAR)
    assert [label for label, _ in goals] == ["A", "B", "C"]
    assert theory.startswith("formulas(assumptions).")
    assert theory.endswith("end_of_list.")
    assert all(block.count("# label(") == 1 for _, block in goals)


def test_prover9_rejects_a_translation_with_no_goal_block() -> None:
    with pytest.raises(SolverError, match="no goal"):
        Prover9Backend.split_goals("formulas(assumptions).\nP(A).\nend_of_list.")


def test_prover9_rejects_an_unlabeled_goal() -> None:
    with pytest.raises(SolverError, match="no label"):
        Prover9Backend.split_goals("formulas(assumptions).\nP(A).\nend_of_list.\nformulas(goals).\n  P(A).\nend_of_list.")


def test_prover9_rejects_duplicate_goal_labels() -> None:
    source = (
        "formulas(assumptions).\n  P(A).\nend_of_list.\n"
        "formulas(goals).\n  P(A) # label(A).\n  Q(A) # label(A).\nend_of_list.\n"
    )
    with pytest.raises(SolverError, match="Duplicate goal labels"):
        Prover9Backend.split_goals(source)


def test_prover9_fatal_error_is_not_silently_treated_as_unproved() -> None:
    with pytest.raises(SolverError, match="fatal error"):
        Prover9Backend(binary="/bin/true")._classify(
            1, "assign(max_seconds,30).\nFATAL ERROR: parse error\n", "", 30
        )


def test_prover9_internal_timeout_is_reported_as_timeout() -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        Prover9Backend(binary="/bin/true")._classify(
            4, "Exiting because max_seconds was exceeded", "", 30
        )


# The Robbins problem keeps Prover9 searching until its time limit, while
# commutativity follows from the same axioms at once.
ROBBINS_THEORY = (
    "formulas(assumptions).\n"
    "  x + y = y + x.\n"
    "  (x + y) + z = x + (y + z).\n"
    "  n(n(x + y) + n(x + n(y))) = x.\n"
    "end_of_list."
)
ENDLESS_GOAL = "n(n(x)) = x"
QUICK_GOAL = "a + b = b + a"


def two_goal_translation(first: str, second: str) -> str:
    return f"{ROBBINS_THEORY}\nformulas(goals).\n  {first} # label(A).\n  {second} # label(B).\nend_of_list.\n"


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(ENDLESS_GOAL, QUICK_GOAL, "B"), (QUICK_GOAL, ENDLESS_GOAL, "A")],
)
def test_prover9_answers_with_the_proved_goal_and_stops_the_other_search(
    first: str, second: str, expected: str
) -> None:
    result = Prover9Backend(timeout_seconds=20).solve(two_goal_translation(first, second))
    assert result.executable, result.error
    assert result.answer == expected
    assert result.elapsed_seconds < 10


def test_prover9_reports_timeout_when_no_goal_is_proved_and_one_ran_out_of_time() -> None:
    result = Prover9Backend(timeout_seconds=2).solve(two_goal_translation(ENDLESS_GOAL, ENDLESS_GOAL.replace("n(n(x))", "n(n(y))")))
    assert result.status == "timeout"


def test_prover9_takes_the_goal_proved_first(monkeypatch: pytest.MonkeyPatch) -> None:
    def prove(theory: str, block: str, deadline: float, run: object = None) -> tuple[bool, str]:
        if "slow" in block:
            time.sleep(0.3)
        return True, block

    backend = Prover9Backend(binary="/bin/true")
    monkeypatch.setattr(backend, "_prove", prove)
    result = backend.solve("theory\nformulas(goals).\n  slow # label(A).\n  fast # label(B).\nend_of_list.\n")
    assert result.answer == "B"


def test_prolog_sigkill_is_an_execution_error(monkeypatch: pytest.MonkeyPatch) -> None:
    completed = SimpleNamespace(stdout="", stderr="", returncode=-9)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    result = PrologBackend(binary="/bin/true").solve(PROLOG_STATEMENT_PROVING_EXEMPLAR)

    assert result.executable is False
    assert result.status == "execution_error"
    assert "Prolog exit=-9" in result.error


def test_z3_sandbox_refuses_imports_outside_the_allowed_set() -> None:
    result = Z3Backend().solve('import os\nprint("ANSWER: true")')
    assert result.executable is False
    assert result.status == "execution_error"
    assert "not available in this sandbox" in result.error


def test_z3_sandbox_refuses_to_write_files() -> None:
    program = 'open("escape.txt", "w").write("x")\nprint("ANSWER: true")'
    result = Z3Backend().solve(program)
    assert result.executable is False
    assert result.status == "execution_error"


def test_z3_backend_is_safe_under_threaded_runner_load() -> None:
    jobs = [Z3_STATEMENT_PROVING_EXEMPLAR, Z3_SATISFIABILITY_EXEMPLAR] * 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda source: Z3Backend().solve(source), jobs))
    assert all(result.executable for result in results), [r.error for r in results]
    assert [result.answer for result in results] == ["unknown", "B"] * 4
