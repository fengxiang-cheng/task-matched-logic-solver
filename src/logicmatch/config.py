from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigError


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    seed: int
    datasets: dict[str, str]
    mixed_manifest: str
    models: tuple[str, ...]
    strategies: tuple[str, ...]
    temperature: float
    max_translation_tokens: int
    max_selection_tokens: int
    request_timeout_seconds: int
    solver_timeout_seconds: dict[str, int]
    max_retries: int
    random_matching_seed: int
    raw_response_dir: str
    results_dir: str
    schema_version: int = 1

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        source = Path(path)
        try:
            payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load config {source}: {exc}") from exc
        if payload.get("schema_version") != 1:
            raise ConfigError("Only config schema_version=1 is supported")
        try:
            config = cls(
                **{
                    **payload,
                    "models": tuple(payload["models"]),
                    "strategies": tuple(payload["strategies"]),
                }
            )
        except (KeyError, TypeError) as exc:
            raise ConfigError(f"Invalid experiment config: {exc}") from exc
        config.validate()
        return config

    def validate(self) -> None:
        required_datasets = {"PrOntoQA", "ProofWriter", "LogicalDeduction"}
        if set(self.datasets) != required_datasets:
            raise ConfigError(f"datasets must be exactly {sorted(required_datasets)}")
        if not self.models:
            raise ConfigError("At least one model is required")
        if self.temperature < 0:
            raise ConfigError("temperature must be non-negative")
        if set(self.solver_timeout_seconds) != {"prolog", "prover9", "z3"}:
            raise ConfigError("solver_timeout_seconds must give exactly prolog, prover9, and z3")
        if min(self.solver_timeout_seconds.values()) <= 0 or self.request_timeout_seconds <= 0:
            raise ConfigError("timeouts must be positive")
