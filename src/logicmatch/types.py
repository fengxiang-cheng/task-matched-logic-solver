"""Small immutable data types used by the experiment data layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias


DatasetName: TypeAlias = Literal["PrOntoQA", "ProofWriter", "LogicalDeduction"]


@dataclass(frozen=True, slots=True)
class Example:
    """One Logic-LM logical-QA example.

    ``source_dataset`` is provenance metadata and is deliberately omitted from
    :meth:`to_logic_lm_dict`, whose output follows the original five-field JSON
    format exactly.
    """

    id: str
    context: str
    question: str
    options: tuple[str, ...]
    answer: str
    source_dataset: DatasetName

    def to_logic_lm_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible representation used by Logic-LM."""

        return {
            "id": self.id,
            "context": self.context,
            "question": self.question,
            "options": list(self.options),
            "answer": self.answer,
        }


@dataclass(frozen=True, slots=True)
class MixedManifestEntry:
    """A reference to one source example in a mixed benchmark."""

    source_dataset: DatasetName
    id: str
    source_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_dataset": self.source_dataset,
            "id": self.id,
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True, slots=True)
class MixedManifest:
    """Reproducibility record for the paper's 300-example mixed benchmark."""

    schema_version: int
    seed: int
    sample_size_per_dataset: int
    dataset_order: tuple[DatasetName, ...]
    samples: tuple[MixedManifestEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "sample_size_per_dataset": self.sample_size_per_dataset,
            "dataset_order": list(self.dataset_order),
            "samples": [sample.to_dict() for sample in self.samples],
        }
