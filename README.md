# LogicMatch

This repository contains the experimental code for [*Task-Matched Logic Solvers for LLMs: Toward Explainable AI*](https://doi.org/10.1007/s11245-026-10431-4) by Fengxiang Cheng and Wei Wang, published in *Topoi* 45 (4):1045-1057 (2026).

## Introduction

Large Language Models (LLMs) have demonstrated impressive capabilities in natural language processing, but still struggle with complex logical reasoning. Previous work translates logical question-answering (QA) problems in natural language (NL) into a symbolic language (SL), and then employs an external logic solver to perform reasoning, in order to ensure the rigor and explainability of the inference. However, these neuro-symbolic methods usually rely on a fixed logic solver to handle all logical QA tasks, overlooking the selection of the most appropriate logic solver for each task.

In light of empirical observations and theoretical analysis in terms of the SLs and algorithms of the solvers—Prolog, Prover9, and Z3—our paper proposes a hypothesis regarding the optimal match between logical QA tasks and solvers: proof-search-based solvers (such as Prover9) are optimal for statement proving problems, whereas satisfiability modulo theories (SMT) solvers (such as Z3) excel at satisfiability problems.

Based on this hypothesis, we designed an optimal problem–solver matching method, which adds an LLM-aided optimal solver selection stage before the classical translation-and-reasoning pipeline. Experimental results on multiple logical QA benchmarks demonstrate that our approach significantly outperforms single-solver baselines, achieving both performance improvements and better explainability.

Please see below for a detailed description of our method and instructions on reproducing our experiments.

## Optimal problem–solver matching method

In the initial stage, we prompt LLMs to identify the type of the problem and then determine the most suitable logic solver based on our optimal matching hypothesis. The prompt we designed provides the LLM with a comparative analysis of the candidate solvers (Prolog, Prover9, and Z3), detailing their matching tasks, advantages, and disadvantages according to our hypothesis. Given a logical QA problem in NL, the LLM utilizes this information to autonomously determine which solver is best suited for the task (e.g., choosing Prover9 for statement proving and Z3 for satisfiability checking), thereby aligning the problem with the most fitting reasoning engine.

Once the optimal solver is determined, the translation-and-reasoning pipeline is executed. First, the LLM translates the QA problem in NL to the SL corresponding to the target solver. The generated symbolic formulations are then fed into the solver to perform rigorous reasoning. The solver solves the logical decision problem (e.g., to determine logical consequences or check satisfiability) encoded by the SL formulations, and the result is finally parsed and transformed into the required answer format (e.g., true, false, or unknown). The entire process ensures that the final answer is grounded in solid logical theories.

## Experimental setup

All experiments are carried out using gpt-oss-120b and Qwen3-14B. Our approach is assessed on three logical QA benchmarks, two for statement-proving problems (PrOntoQA and ProofWriter) and one for satisfiability problems (LogicalDeduction). The [default configuration](configs/experiment.json) uses `openai/gpt-oss-120b` and `qwen/qwen3-14b` through OpenRouter. The bootstrap script downloads the three benchmark development splits (`dev.json`) from commit `d29f1e5e7203e8826cb9c41ba3003e43dc0b9d34` of the `teacherpeterpan/Logic-LLM` repository.

To examine the effectiveness of the proposed problem–solver matching strategy, we compare it with several baseline methods, including approaches that rely on a single fixed solver (Prolog, Prover9, or Z3) for all inputs, as well as a random solver selection baseline. In addition, we construct a mixed benchmark by randomly sampling 100 instances from each of the three datasets. The implementation samples without replacement using seed `20260813`.

| Benchmark | Instances per model and strategy |
| --- | ---: |
| PrOntoQA | 500 |
| ProofWriter | 600 |
| LogicalDeduction | 300 |
| Mixed | 300 |

### Experimental environment

| Solver | Version | Timeout in the default configuration |
| --- | --- | ---: |
| SWI-Prolog | 9.2.9 (x86-64 macOS build recorded at bootstrap) | 60 s |
| Prover9 | 2009-11A (built from LADR-2009-11A) | 60 s |
| Z3 | `z3-solver==4.15.3.0` | 30 s |

The default configuration sets the model temperature to `0.0`. The [bootstrap script](scripts/bootstrap.py) records the installed SWI-Prolog and Prover9 versions and the dataset checksums in `bootstrap-lock.json`. The Z3 package version is pinned in [pyproject.toml](pyproject.toml).

## Installation

Setup requires Python 3.10 or newer, SWI-Prolog, `make`, a C compiler, and internet access. SWI-Prolog is available as `swi-prolog` on Homebrew or `swi-prolog-nox` on Debian and Ubuntu. A custom SWI-Prolog executable can be specified with the environment variable `LOGICMATCH_PROLOG_BIN`.

To install, run the following commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/bootstrap.py
logicmatch prepare
python -m pytest
```

Bootstrap downloads the benchmark inputs and builds Prover9 locally. The Python package installs the pinned Z3 dependency. `logicmatch prepare` validates the downloaded datasets and writes the Mixed manifest. Preparation and tests can run without an OpenRouter key.

## Running the experiments

Live runs use `OPENROUTER_API_KEY` from the shell environment and incur API charges. A one-example run is a way to verify the pipeline and inspect its API usage before running the full benchmarks.

```bash
logicmatch run --dataset PrOntoQA --models openai/gpt-oss-120b --limit 1 --workers 1
```

The loop below evaluates both configured models with all five strategies on every example in each benchmark.

```bash
for dataset in PrOntoQA ProofWriter LogicalDeduction Mixed; do
  logicmatch run --dataset "$dataset" --workers 1 || break
done
```

An interrupted run can be resumed with the same command and configuration. When resuming after a safe interruption, the runner skips completed examples, whereas unfinished examples trigger new API requests and incur charges again. For a new experimental configuration, a separate `results_dir` keeps the predictions separate.

In order to control the budget, you can use the optional [budget guard](scripts/run_with_budget_guard.py), which checks the OpenRouter credit balance before and during a run. In the following example, `--reserve-usd 5` sets a \$5 reserve. The guard starts the command after `--` only if the balance is above \$5, and stops it if a later check shows a balance of \$5 or less.

```bash
python scripts/run_with_budget_guard.py --reserve-usd 5 -- logicmatch run --dataset PrOntoQA --workers 1
```

### `logicmatch run` options

| Option | Explanation | Default |
| --- | --- | --- |
| `--dataset NAME` | Benchmark to run. Choices are `PrOntoQA`, `ProofWriter`, `LogicalDeduction`, and `Mixed`. | Required |
| `--models ID [ID ...]` | One or more space-separated OpenRouter model IDs. | All models in the configuration |
| `--strategies NAME [NAME ...]` | One or more space-separated strategy names. Choices are `fixed_prolog`, `fixed_prover9`, `fixed_z3`, `uniform_random`, and `llm_task_matched`. | All strategies in the configuration |
| `--limit N` | Uses the first `N` examples in the selected benchmark when `N` is non-negative, otherwise excludes the last `-N` examples. | All examples |
| `--workers N` | Maximum number of examples processed concurrently. | `4` |
| `--config PATH` | Path to the experiment configuration file. | [`configs/experiment.json`](configs/experiment.json) |
| `-h`, `--help` | Shows the command-line help. | |

## Reading the results

After a run, the following command regenerates the metrics and API usage summaries from the saved predictions and responses without making model calls.

```bash
logicmatch report
```

By default, `logicmatch report` reads [`configs/experiment.json`](configs/experiment.json), including any edits to that file. If the run used a different configuration file, that file can be specified with `logicmatch report --config PATH`.

The `results_dir` field in the configuration file specifies the directory containing append-only predictions in `predictions.jsonl`, aggregate metrics in `metrics.csv` and `metrics.json`, and API usage for the responses referenced by the active predictions in `api_usage.json`. Raw model responses are stored under `artifacts/`.

The report uses the following two metrics.

- **Overall Accuracy** (`overll_acc`) is the proportion of evaluated instances with a correct final answer. Failed selections, failed translations, timeouts, and answers that cannot be mapped to a benchmark label count as incorrect.
- **Execution Rate** (`exec_rate`) is the proportion of instances for which the logic solver is able to successfully read and execute the translations by the LLM.

The manuscript reports the results in Tables 1, 3, and 4.
