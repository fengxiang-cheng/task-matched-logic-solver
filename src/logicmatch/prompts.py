from __future__ import annotations

from typing import Any

from .types import Example


SELECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["task_type", "solver", "reason"],
    "properties": {
        "task_type": {"type": "string", "enum": ["statement_proving", "satisfiability"]},
        "solver": {"type": "string", "enum": ["prolog", "prover9", "z3"]},
        "reason": {"type": "string", "maxLength": 300},
    },
}


STATEMENT_PROVING_DATASETS = frozenset({"PrOntoQA", "ProofWriter"})


def format_example(example: Example) -> str:
    return f"Premises:\n{example.context}\n\nQuestion:\n{example.question}\n\nOptions:\n" + "\n".join(example.options)


SELECTION_SYSTEM = """You choose which logic solver will carry out the reasoning for a logical question-answering problem, after the problem is formalized in that solver's language. You do not need to answer the question. Decide from the form of the problem alone, in two steps.

Step 1: identify the problem type. Decide from the form of the premises and the options. The problem type is one of the following.
- `satisfiability`: the premises state constraints on a fixed set of objects, such as their order, ranks, or assignments, and the options are candidate statements about those objects. The task is to select the option that is consistent with all of the constraints.
- `statement_proving`: the premises are general rules and facts about individuals, and the options are truth values, such as true, false, and unknown.

Step 2: choose the solver that matches the problem type.
- Z3, an SMT solver, checks whether a set of constraints can all be satisfied at once. It supports many-sorted first-order logic with common background theories, such as integer arithmetic, and matches `satisfiability`.
- Prover9, a theorem prover based on resolution and paramodulation, proves statements from premises written in first-order logic with equality. It matches `statement_proving` but has no built-in arithmetic.
- (Pure) Prolog proves goals from facts and rules written in Horn clauses by SLD resolution. It also matches `statement_proving` but has lower expressivity and efficiency than Prover9, and no built-in arithmetic.

Return one JSON object with these keys:
- `task_type`: `satisfiability` or `statement_proving`.
- `solver`: `z3`, `prover9`, or `prolog`.
- `reason`: one sentence naming the features of the problem's form that decide its type."""


def selection_messages(example: Example) -> list[dict[str, str]]:
    user = format_example(example) + "\n\nReturn a single valid JSON object with exactly these keys: task_type, solver, reason."
    return [{"role": "system", "content": SELECTION_SYSTEM}, {"role": "user", "content": user}]


STATEMENT_PROVING_EXEMPLAR_PROBLEM = """Premises:
Every wumpus is a jompus. No jompus is quiet. Every jompus that is rough is dull. Alex is a wumpus. Bea is rough.

Question:
Is the following statement true, false, or unknown? Bea is dull.

Options:
A) True
B) False
C) Unknown"""


SATISFIABILITY_EXEMPLAR_PROBLEM = """Premises:
A fruit stand sells three fruits: plums, apples, and peaches. The apples are less expensive than the peaches. The plums are the cheapest.

Question:
Which kind of fruit is the second-most expensive?

Options:
A) Plums.
B) Apples.
C) Peaches."""


# --------------------------------------------------------------------------
# Prolog (SWI-Prolog, plain SLD resolution, pure Prolog only)
# --------------------------------------------------------------------------

PROLOG_RULES = """Write one self-contained SWI-Prolog program in pure Prolog.

Language and style:
- Write plain Horn clauses in the style of the worked example.
- A rule's conclusion is its head, so `All A are B` is written `b(X) :- a(X).`
- Predicates and constants are lowercase atoms; variables start with a capital letter.
- Prolog has no classical negation. Encode an explicitly negated property P as a separate predicate not_p/1.

Answer protocol:
- Define one `answer/1` clause per candidate answer. The harness queries them in the order written and reports the first whose body succeeds.
- For a true/false/unknown question, define exactly two clauses, `answer(true)` and `answer(false)`, whose bodies are the queried statement and its negation. Derive each from the premises rather than with `\\+`, and when neither succeeds the harness reports `unknown`.
- For a multiple-choice question, define one clause per option label, for example `answer('B')`."""

PROLOG_STATEMENT_PROVING_EXEMPLAR = """wumpus(alex).
rough(bea).

jompus(X) :- wumpus(X).
not_quiet(X) :- jompus(X).
dull(X) :- jompus(X), rough(X).

answer(true) :- dull(bea).
answer(false) :- not_dull(bea)."""

PROLOG_SATISFIABILITY_EXEMPLAR = """rank(r1).  rank(r2).  rank(r3).

pricier(r1, r2).  pricier(r2, r3).  pricier(r1, r3).

diff(r1, r2).  diff(r2, r1).
diff(r1, r3).  diff(r3, r1).
diff(r2, r3).  diff(r3, r2).

assign(Plums, Apples, Peaches) :-
    rank(Plums), rank(Apples), rank(Peaches),
    diff(Plums, Apples), diff(Plums, Peaches), diff(Apples, Peaches),
    pricier(Peaches, Apples),
    Plums = r3.

answer('A') :- assign(r2, _, _).
answer('B') :- assign(_, r2, _).
answer('C') :- assign(_, _, r2)."""


# --------------------------------------------------------------------------
# Prover9 (LADR-2009-11A, first-order logic with equality)
# --------------------------------------------------------------------------

PROVER9_RULES = """Write one Prover9 input file in first-order logic with equality.

Language and style:
- Put the whole theory in a single `formulas(assumptions). ... end_of_list.` block, one formula per line, each terminated by a period.
- Prover9's default convention makes an identifier a variable when it starts with u, v, w, x, y, or z, and a constant otherwise. Capitalize every predicate, function, and constant name (`Wumpus`, `Alex`, `R2`) and leave rule variables as bare `x`, `y`, `z`.
- Free variables are implicitly universally quantified, so a universal rule is written `Wumpus(x) -> Jompus(x).` with no explicit quantifier. Use `all` and `exists` only where an explicit quantifier is needed.
- Connectives are `-` (not), `&`, `|`, `->`, and `<->`. Prover9 reasons classically and open-world, so state negative information explicitly.

Answer protocol:
- After the assumptions, emit a single `formulas(goals)` list containing one labeled goal per candidate answer:

  formulas(goals).
    <goal formula> # label(<label>).
  end_of_list.

- The harness proves all labeled goals at the same time and reports the label of the first goal that is proved.
- For a true/false/unknown question, emit exactly two goals labeled `true` and `false`, the second being the negation of the first; when neither is proved the harness reports `unknown`.
- For a multiple-choice question, emit one goal per option label, for example `A`, `B`, `C`."""

PROVER9_STATEMENT_PROVING_EXEMPLAR = """formulas(assumptions).
  Wumpus(x) -> Jompus(x).
  Jompus(x) -> -Quiet(x).
  Jompus(x) & Rough(x) -> Dull(x).
  Wumpus(Alex).
  Rough(Bea).
end_of_list.

formulas(goals).
  Dull(Bea) # label(true).
  -Dull(Bea) # label(false).
end_of_list."""

PROVER9_SATISFIABILITY_EXEMPLAR = """formulas(assumptions).
  Rank(R1).  Rank(R2).  Rank(R3).
  Pricier(R1,R2).  Pricier(R2,R3).  Pricier(R1,R3).
  Diff(R1,R2).  Diff(R2,R1).
  Diff(R1,R3).  Diff(R3,R1).
  Diff(R2,R3).  Diff(R3,R2).
  all x all y all z (Assign(x,y,z) <->
      (Rank(x) & Rank(y) & Rank(z) &
       Diff(x,y) & Diff(x,z) & Diff(y,z) &
       Pricier(z,y) & x = R3)).
end_of_list.

formulas(goals).
  exists y exists z Assign(R2,y,z) # label(A).
  exists x exists z Assign(x,R2,z) # label(B).
  exists x exists y Assign(x,y,R2) # label(C).
end_of_list."""


# --------------------------------------------------------------------------
# Z3 (SMT, Python API)
# --------------------------------------------------------------------------

Z3_RULES = """Write one self-contained Python program that uses the Z3 Python API.

Language and style:
- Import only from `z3`. The program runs in a sandbox with no filesystem, network, or other imports available.
- Model a proving problem with an uninterpreted sort: `DeclareSort` for the domain, `Const` for each named individual, `Function(..., BoolSort())` for each predicate, and `ForAll` over a `Const` variable for each universal rule.
- Model a finite ordering or assignment problem in the Int theory: one integer variable per object, explicit interval bounds, and `Distinct` for mutual exclusion.
- Z3 is open-world for uninterpreted symbols: an unproved statement is not false. Decide a claim by checking whether its negation is unsatisfiable together with the axioms.

Answer protocol:
- The program prints exactly one line `ANSWER: <value>` and nothing else.
- For a true/false/unknown question, print `true`, `false`, or `unknown`.
- For a multiple-choice question, check satisfiability once, read a single model, evaluate the option conditions against that model in label order, and print the first label that holds."""

Z3_STATEMENT_PROVING_EXEMPLAR = '''from z3 import *

Entity = DeclareSort("Entity")
alex = Const("alex", Entity)
bea = Const("bea", Entity)

wumpus = Function("wumpus", Entity, BoolSort())
jompus = Function("jompus", Entity, BoolSort())
quiet = Function("quiet", Entity, BoolSort())
rough = Function("rough", Entity, BoolSort())
dull = Function("dull", Entity, BoolSort())

x = Const("x", Entity)
axioms = [
    ForAll([x], Implies(wumpus(x), jompus(x))),
    ForAll([x], Implies(jompus(x), Not(quiet(x)))),
    ForAll([x], Implies(And(jompus(x), rough(x)), dull(x))),
    wumpus(alex),
    rough(bea),
]

s = Solver()
s.add(axioms)

def entailed(claim):
    s.push()
    s.add(Not(claim))
    result = s.check()
    s.pop()
    return result == unsat

goal = dull(bea)
if entailed(goal):
    print("ANSWER: true")
elif entailed(Not(goal)):
    print("ANSWER: false")
else:
    print("ANSWER: unknown")'''

Z3_SATISFIABILITY_EXEMPLAR = '''from z3 import *

plums, apples, peaches = Ints("plums apples peaches")
fruits = [plums, apples, peaches]
constraints = [And(x >= 1, x <= 3) for x in fruits] + [
    Distinct(fruits),
    apples > peaches,
    plums == 3]

options = [("A", plums == 2), ("B", apples == 2), ("C", peaches == 2)]

s = Solver()
s.add(constraints)
if s.check() == sat:
    m = s.model()
    for label, condition in options:
        if is_true(m.evaluate(condition, model_completion=True)):
            print("ANSWER: " + label)
            break'''


SOLVER_RULES: dict[str, str] = {
    "prolog": PROLOG_RULES,
    "prover9": PROVER9_RULES,
    "z3": Z3_RULES,
}

STATEMENT_PROVING_EXEMPLARS: dict[str, str] = {
    "prolog": PROLOG_STATEMENT_PROVING_EXEMPLAR,
    "prover9": PROVER9_STATEMENT_PROVING_EXEMPLAR,
    "z3": Z3_STATEMENT_PROVING_EXEMPLAR,
}

SATISFIABILITY_EXEMPLARS: dict[str, str] = {
    "prolog": PROLOG_SATISFIABILITY_EXEMPLAR,
    "prover9": PROVER9_SATISFIABILITY_EXEMPLAR,
    "z3": Z3_SATISFIABILITY_EXEMPLAR,
}


STATEMENT_PROVING_TASK = """Translate the problem into a symbolic theory and a query that decide whether the queried statement is true, false, or unknown.

Translation rules you must follow:
- A sentence about a named individual becomes a ground fact: "Alex is a wumpus" applies the predicate wumpus to the individual Alex.
- A sentence with "Every", "Each", "All", or a bare plural subject becomes a universally quantified rule over the domain, not a fact about a class object. "Every wumpus is a jompus" relates the two predicates under one variable.
- Conjoined conditions stay separate conjuncts, and argument order is preserved in relations such as sees(x, bear).
- Keep explicit negation explicit. Never encode "false" as "not derivable", and never add closed-world assumptions.
- Translate all and only the stated facts and rules. Never add commonsense knowledge, contrapositives, or invented rules.
- The query is exactly the final statement being asked about, including any negation it contains.
- Use one consistent identifier per entity and per predicate throughout."""

SATISFIABILITY_TASK = """Translate the problem into a symbolic theory and option conditions that decide which of the offered answers holds.

Translation rules you must follow:
- A listed object becomes one integer variable holding its rank in the ordering: "the apples" becomes a variable whose value is the rank of the apples.
- A comparative or an ordinal becomes a constraint on those ranks: "X is more expensive than Y" gives X the smaller rank, and "the k-th cheapest" of N objects is rank N-k+1.
- Rank 1 is the leading object — leftmost, highest, most expensive, oldest, or any comparable superlative — rank N is the trailing one, and the N ranks are distinct. Apply the same direction to the premises and to every option.
- Translate all and only the stated constraints. Never add commonsense knowledge, or constraints the premises do not state.
- Each option condition is exactly the statement that option makes, under its own label.
- Use one consistent identifier per object throughout."""


def translation_messages(example: Example, solver: str) -> list[dict[str, str]]:
    if example.source_dataset in STATEMENT_PROVING_DATASETS:
        task, exemplar = STATEMENT_PROVING_TASK, STATEMENT_PROVING_EXEMPLARS[solver]
        problem = STATEMENT_PROVING_EXEMPLAR_PROBLEM
    else:
        task, exemplar = SATISFIABILITY_TASK, SATISFIABILITY_EXEMPLARS[solver]
        problem = SATISFIABILITY_EXEMPLAR_PROBLEM

    system = f"""You are a rigorous natural-language-to-logic translator. You write the symbolic language of the {solver} solver directly.

{task}

{SOLVER_RULES[solver]}

Worked example:

{problem}

Translation:
{exemplar}

Return only the symbolic source, with no prose, commentary, or Markdown fences."""
    user = format_example(example) + f"\n\nReturn only the {solver} source for this problem."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
