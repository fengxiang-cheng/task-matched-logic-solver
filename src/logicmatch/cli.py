from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ExperimentConfig
from .data import build_mixed_manifest, load_dataset, materialize_mixed_dataset
from .evaluation import load_jsonl
from .llm import OpenRouterClient
from .report import (
    referenced_response_ids,
    select_active_records,
    summarize_records,
    write_api_usage,
)
from .runner import ExperimentRunner


def dataset_paths(config: ExperimentConfig) -> dict[str, Path]:
    return {name: Path(path) for name, path in config.datasets.items()}


def cmd_prepare(args: argparse.Namespace) -> int:
    config = ExperimentConfig.load(args.config)
    paths = dataset_paths(config)
    manifest = build_mixed_manifest(paths, config.mixed_manifest, seed=config.seed)
    print(json.dumps({"mixed_samples": len(manifest.samples), "manifest": config.mixed_manifest}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = ExperimentConfig.load(args.config)
    paths = dataset_paths(config)
    if args.dataset == "Mixed":
        if not Path(config.mixed_manifest).exists():
            build_mixed_manifest(paths, config.mixed_manifest, seed=config.seed)
        examples = materialize_mixed_dataset(config.mixed_manifest, paths)
    else:
        expected = {"PrOntoQA": 500, "ProofWriter": 600, "LogicalDeduction": 300}[args.dataset]
        examples = load_dataset(paths[args.dataset], args.dataset, expected_size=expected)
    if args.limit is not None:
        examples = examples[: args.limit]
    client = OpenRouterClient(
        raw_response_dir=config.raw_response_dir,
        timeout_seconds=config.request_timeout_seconds,
        max_retries=config.max_retries,
    )
    runner = ExperimentRunner(config, client, workers=args.workers)
    records = runner.run(
        examples,
        benchmark=args.dataset,
        models=args.models,
        strategies=args.strategies,
    )
    active_records = select_active_records(records)
    rows = summarize_records(records, config.results_dir)
    usage = write_api_usage(
        config.raw_response_dir,
        Path(config.results_dir) / "api_usage.json",
        response_ids=referenced_response_ids(active_records),
    )
    print(json.dumps([row.to_dict() for row in rows], indent=2))
    print(json.dumps({"api_usage": usage}, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    config = ExperimentConfig.load(args.config)
    records = load_jsonl(Path(config.results_dir) / "predictions.jsonl")
    active_records = select_active_records(records)
    rows = summarize_records(records, config.results_dir)
    write_api_usage(
        config.raw_response_dir,
        Path(config.results_dir) / "api_usage.json",
        response_ids=referenced_response_ids(active_records),
    )
    print(
        f"Wrote {len(rows)} metric rows from {len(active_records)} active "
        f"predictions ({len(records)} append-only rows inspected)"
    )
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="logicmatch")
    subparsers = result.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="validate data and build the 300-example Mixed manifest")
    prepare.add_argument("--config", default="configs/experiment.json")
    prepare.set_defaults(function=cmd_prepare)
    run = subparsers.add_parser("run", help="run solver experiments")
    run.add_argument("--config", default="configs/experiment.json")
    run.add_argument("--dataset", choices=["PrOntoQA", "ProofWriter", "LogicalDeduction", "Mixed"], required=True)
    run.add_argument("--models", nargs="+", default=None)
    run.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        choices=["fixed_prolog", "fixed_prover9", "fixed_z3", "uniform_random", "llm_task_matched"],
    )
    run.add_argument("--limit", type=int, help="use the first LIMIT examples in the selected benchmark when LIMIT is non-negative, otherwise exclude the last -LIMIT examples")
    run.add_argument("--workers", type=int, default=4, help="maximum number of examples processed concurrently (defaults to 4)")
    run.set_defaults(function=cmd_run)
    report = subparsers.add_parser("report", help="regenerate metrics and API usage summaries")
    report.add_argument("--config", default="configs/experiment.json")
    report.set_defaults(function=cmd_report)
    return result


def main() -> None:
    arguments = parser().parse_args()
    try:
        sys.exit(arguments.function(arguments))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
