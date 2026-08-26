"""Failure-mode specifications: the authored input a Diagnostic Network is built from.

A spec is the engineering artefact that already exists in the EHM backlog: a description of a
failure mode, the parameters that carry evidence for it, the symptoms an engineer would look for
and how those symptoms combine into a diagnosis. Everything downstream (features, symptoms,
diagnosis, validation thresholds) is derived from this file, so a new analytic is authored by
writing a spec rather than by writing a pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Strand = Literal["snapshot", "continuous"]


class SpecError(ValueError):
    """Raised when a failure-mode specification is malformed."""


@dataclass(frozen=True)
class SymptomSpec:
    """One observable indication of the failure mode.

    ``feature`` names a feature produced by the feature stage. The symptom is graded between
    ``onset`` (membership 0) and ``saturation`` (membership 1) in the given ``direction``, and only
    counts once it has held for ``persistence`` consecutive observations.
    """

    name: str
    feature: str
    direction: Literal["increase", "decrease", "absolute"]
    onset: float
    saturation: float
    units: str = ""
    persistence: int = 1
    weight: float = 1.0
    required: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if self.onset == self.saturation:
            raise SpecError(f"symptom {self.name!r}: onset and saturation must differ")
        if self.persistence < 1:
            raise SpecError(f"symptom {self.name!r}: persistence must be >= 1")
        if self.weight <= 0:
            raise SpecError(f"symptom {self.name!r}: weight must be positive")


@dataclass(frozen=True)
class ExonerationSpec:
    """A condition that suppresses the diagnosis regardless of supporting evidence.

    Used for the cases an engineer would rule out by hand: a sensor that has clearly failed, or an
    operating point outside the validity of the performance model.
    """

    name: str
    feature: str
    direction: Literal["increase", "decrease", "absolute"]
    threshold: float
    description: str = ""


@dataclass(frozen=True)
class AcceptanceCriteria:
    """Release gates the analytic must clear against labelled historical data.

    Defaults reflect a typical EHM alerting standard. Lead time is expressed in flights and is
    naturally smaller for continuous analytics, whose recordings span far fewer flights.
    """

    min_detection_rate: float = 0.9
    max_false_alarm_rate: float = 0.05
    min_median_lead_time: float = 5.0


@dataclass(frozen=True)
class DiagnosisSpec:
    """How symptom evidence is combined into a declared diagnosis."""

    confidence_threshold: float = 0.6
    min_symptoms: int = 2
    severity_feature: str | None = None
    severity_scale: float = 1.0
    recommendation: str = ""


@dataclass(frozen=True)
class FailureModeSpec:
    """A complete, self-contained description of one Diagnostic Network."""

    id: str
    name: str
    strand: Strand
    analytic: str
    parameters: list[str]
    symptoms: list[SymptomSpec]
    diagnosis: DiagnosisSpec
    acceptance: AcceptanceCriteria = field(default_factory=AcceptanceCriteria)
    exonerations: list[ExonerationSpec] = field(default_factory=list)
    description: str = ""
    owner: str = ""
    source: Path | None = None

    @property
    def required_symptoms(self) -> list[SymptomSpec]:
        return [s for s in self.symptoms if s.required]

    def symptom(self, name: str) -> SymptomSpec:
        for s in self.symptoms:
            if s.name == name:
                return s
        raise KeyError(name)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source: Path | None = None) -> FailureModeSpec:
        missing = {"id", "name", "strand", "analytic", "parameters", "symptoms"} - raw.keys()
        if missing:
            raise SpecError(f"spec is missing required keys: {sorted(missing)}")
        strand = raw["strand"]
        if strand not in ("snapshot", "continuous"):
            raise SpecError(f"unknown strand {strand!r}; expected 'snapshot' or 'continuous'")
        symptoms = [SymptomSpec(**s) for s in raw["symptoms"]]
        if not symptoms:
            raise SpecError("spec declares no symptoms")
        exonerations = [ExonerationSpec(**e) for e in raw.get("exonerations", [])]
        diagnosis = DiagnosisSpec(**raw.get("diagnosis", {}))
        known = {s.name for s in symptoms}
        if diagnosis.min_symptoms > len(symptoms):
            raise SpecError("diagnosis.min_symptoms exceeds the number of declared symptoms")
        duplicates = [n for n in known if sum(s.name == n for s in symptoms) > 1]
        if duplicates:
            raise SpecError(f"duplicate symptom names: {sorted(set(duplicates))}")
        return cls(
            id=raw["id"],
            name=raw["name"],
            strand=strand,
            analytic=raw["analytic"],
            parameters=list(raw["parameters"]),
            symptoms=symptoms,
            diagnosis=diagnosis,
            acceptance=AcceptanceCriteria(**raw.get("acceptance", {})),
            exonerations=exonerations,
            description=raw.get("description", ""),
            owner=raw.get("owner", ""),
            source=source,
        )

    @classmethod
    def load(cls, path: str | Path) -> FailureModeSpec:
        path = Path(path)
        with path.open() as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise SpecError(f"{path}: expected a YAML mapping at the top level")
        return cls.from_dict(raw, source=path)


def load_specs(directory: str | Path) -> list[FailureModeSpec]:
    """Load every ``*.yaml`` spec in ``directory``, sorted by id."""
    directory = Path(directory)
    specs = [FailureModeSpec.load(p) for p in sorted(directory.glob("*.yaml"))]
    ids = [s.id for s in specs]
    if len(set(ids)) != len(ids):
        raise SpecError(f"duplicate spec ids under {directory}")
    return specs
