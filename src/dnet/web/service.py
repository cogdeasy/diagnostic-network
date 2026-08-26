"""Run Diagnostic Networks for the web console, caching the expensive stages.

Editing a spec never changes the data, the performance model or the features: it only changes how
features are graded into symptoms and combined into a diagnosis. Caching the stages up to and
including features is therefore what makes threshold editing feel immediate — the first run of a
strand costs seconds, every subsequent spec edit costs milliseconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..data import ContinuousConfig, FleetConfig, generate_continuous, generate_fleet
from ..diagnosis import diagnose, evidence_summary
from ..model import PerformanceModel
from ..pipeline import DiagnosticNetwork
from ..spec import FailureModeSpec
from ..symptoms import evaluate_symptoms
from ..validation import validate

#: Number of engine-flight series points sent to the browser per engine at most.
MAX_POINTS = 400


class UnknownEngineError(KeyError):
    """The requested engine is not in the archive, as distinct from a mistake in the spec."""


def _clean(value: Any) -> Any:
    """JSON-safe scalar: NaN and infinities become ``None``."""
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: _clean(v) for k, v in row.items()} for row in frame.to_dict("records")]


@dataclass
class StrandRun:
    """Everything for a strand that does not depend on the spec's thresholds."""

    data: pd.DataFrame
    labels: pd.DataFrame
    residuals: pd.DataFrame | None
    features: pd.DataFrame


class Runner:
    """Caches data, model and features per (strand, analytic, seed)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, int], StrandRun] = {}

    def strand_run(self, spec: FailureModeSpec, seed: int) -> StrandRun:
        key = (spec.strand, spec.analytic, seed)
        if key not in self._cache:
            if spec.strand == "snapshot":
                data, labels = generate_fleet(FleetConfig(seed=seed))
                model = PerformanceModel().fit(data)
                residuals = model.residuals(data)
            else:
                data, labels = generate_continuous(ContinuousConfig(seed=seed))
                residuals = None
            network = DiagnosticNetwork(spec)
            features = network.features(data)
            self._cache[key] = StrandRun(data, labels, residuals, features)
        return self._cache[key]

    def run(self, spec: FailureModeSpec, seed: int) -> dict[str, Any]:
        """Score a spec and return everything the console needs to render a review."""
        strand = self.strand_run(spec, seed)
        diagnoses = diagnose(evaluate_symptoms(strand.features, spec), spec)
        result = validate(diagnoses, strand.labels, spec.id, criteria=spec.acceptance)

        labels = strand.labels.set_index("engine_id")
        engines: list[dict[str, Any]] = []
        series: dict[str, Any] = {}
        severity_feature = spec.diagnosis.severity_feature or spec.symptoms[0].feature

        for engine_id, group in diagnoses.groupby("engine_id", sort=True):
            group = group.sort_values("flight")
            declared = group[group["declared"]]
            label = labels.loc[engine_id] if engine_id in labels.index else None
            faulted = bool(label is not None and label["failure_mode"] == spec.id)
            sensor_fault = bool(
                label is not None
                and "sensor_fault_flight" in labels.columns
                and not pd.isna(label["sensor_fault_flight"])
            )
            first_alert = float(declared["flight"].iloc[0]) if not declared.empty else float("nan")
            onset = float(label["onset_flight"]) if faulted else float("nan")
            actionable = (
                float(label["actionable_flight"])
                if faulted and "actionable_flight" in labels.columns
                else float("nan")
            )
            engines.append(
                {
                    "engine_id": engine_id,
                    "faulted": faulted,
                    "sensor_fault": sensor_fault,
                    "onset_flight": _clean(onset),
                    "actionable_flight": _clean(actionable),
                    "first_alert_flight": _clean(first_alert),
                    "detected": faulted and not math.isnan(first_alert) and first_alert >= onset,
                    "false_alarm": (not faulted) and not math.isnan(first_alert),
                    "lead_time": _clean(actionable - first_alert)
                    if faulted and not math.isnan(first_alert) and not math.isnan(actionable)
                    else None,
                    "peak_confidence": _clean(group["confidence"].max()),
                    "exonerated_flights": int(group["exonerated"].sum()),
                }
            )
            step = max(1, len(group) // MAX_POINTS)
            thin = group.iloc[::step]
            series[engine_id] = {
                "flight": [_clean(v) for v in thin["flight"]],
                "confidence": [_clean(v) for v in thin["confidence"]],
                "feature": [_clean(v) for v in thin.get(severity_feature, pd.Series(dtype=float))],
                "declared": [bool(v) for v in thin["declared"]],
                "exonerated": [bool(v) for v in thin["exonerated"]],
            }

        return {
            "spec": spec_summary(spec),
            "severity_feature": severity_feature,
            "metrics": {k: _clean(v) for k, v in result.metrics.items()},
            "criteria": {
                "min_detection_rate": spec.acceptance.min_detection_rate,
                "max_false_alarm_rate": spec.acceptance.max_false_alarm_rate,
                "min_median_lead_time": spec.acceptance.min_median_lead_time,
            },
            "passed": result.passed,
            "failures": result.failures,
            "engines": engines,
            "series": series,
        }

    def distributions(self, spec: FailureModeSpec, seed: int, bins: int = 34) -> dict[str, Any]:
        """Per-feature histograms split by ground truth, for setting thresholds against the data.

        This is the view an engineer authoring a spec actually needs: where does the healthy fleet
        sit, where does the faulted fleet sit, and is the threshold I just typed in the gap between
        them or inside it.
        """
        strand = self.strand_run(spec, seed)
        labels = strand.labels.set_index("engine_id")
        features = strand.features
        faulted_ids = set(labels.index[labels["failure_mode"] == spec.id])
        sensor_ids: set[str] = set()
        if "sensor_fault_flight" in labels.columns:
            sensor_ids = set(labels.index[labels["sensor_fault_flight"].notna()])

        def _group(engine_ids: set[str], invert: bool = False) -> pd.Series:
            mask = features["engine_id"].isin(engine_ids)
            return features[~mask if invert else mask]

        out = []
        for symptom in spec.symptoms:
            if symptom.feature not in features.columns:
                out.append({"symptom": symptom.name, "feature": symptom.feature, "missing": True})
                continue
            healthy = _group(faulted_ids | sensor_ids, invert=True)[symptom.feature].dropna()
            faulted = _group(faulted_ids)[symptom.feature].dropna()
            sensor = _group(sensor_ids)[symptom.feature].dropna()
            everything = pd.concat([healthy, faulted, sensor])
            if everything.empty:
                out.append({"symptom": symptom.name, "feature": symptom.feature, "missing": True})
                continue
            lo = float(min(everything.min(), symptom.onset, symptom.saturation))
            hi = float(max(everything.max(), symptom.onset, symptom.saturation))
            if lo == hi:
                hi = lo + 1.0
            edges = np.linspace(lo, hi, bins + 1)
            centres = ((edges[:-1] + edges[1:]) / 2).tolist()

            def _hist(values: pd.Series, edges: np.ndarray = edges) -> list[int]:
                if values.empty:
                    return [0] * bins
                return np.histogram(values.to_numpy(dtype=float), bins=edges)[0].tolist()

            # Fraction of healthy observations the current onset would already grade as evidence.
            if symptom.direction == "decrease":
                healthy_beyond = float((healthy <= symptom.onset).mean()) if len(healthy) else 0.0
                faulted_beyond = float((faulted <= symptom.onset).mean()) if len(faulted) else 0.0
            elif symptom.direction == "absolute":
                healthy_beyond = (
                    float((healthy.abs() >= abs(symptom.onset)).mean()) if len(healthy) else 0.0
                )
                faulted_beyond = (
                    float((faulted.abs() >= abs(symptom.onset)).mean()) if len(faulted) else 0.0
                )
            else:
                healthy_beyond = float((healthy >= symptom.onset).mean()) if len(healthy) else 0.0
                faulted_beyond = float((faulted >= symptom.onset).mean()) if len(faulted) else 0.0

            out.append(
                {
                    "symptom": symptom.name,
                    "feature": symptom.feature,
                    "units": symptom.units,
                    "direction": symptom.direction,
                    "onset": symptom.onset,
                    "saturation": symptom.saturation,
                    "missing": False,
                    "centres": centres,
                    "healthy": _hist(healthy),
                    "faulted": _hist(faulted),
                    "sensor": _hist(sensor),
                    "healthy_p95": _clean(healthy.quantile(0.95)) if len(healthy) else None,
                    "faulted_median": _clean(faulted.median()) if len(faulted) else None,
                    "healthy_beyond_onset": healthy_beyond,
                    "faulted_beyond_onset": faulted_beyond,
                }
            )
        return {"features": out, "strand": spec.strand}

    def engine_detail(self, spec: FailureModeSpec, seed: int, engine_id: str) -> dict[str, Any]:
        """Every stage for one engine, so the console can show how a diagnosis was reached."""
        strand = self.strand_run(spec, seed)
        diagnoses = diagnose(evaluate_symptoms(strand.features, spec), spec)
        engine = diagnoses[diagnoses["engine_id"] == engine_id].sort_values("flight")
        if engine.empty:
            raise UnknownEngineError(engine_id)

        parameters = strand.data[strand.data["engine_id"] == engine_id]
        if spec.strand == "snapshot":
            parameters = parameters[parameters["phase"] == "cruise_3"]
            param_cols = [
                c
                for c in ("flight", "altitude_ft", "mach", "n1_pct", "egt_c", "fuel_flow_pph",
                          "t30_c", "n2_pct")
                if c in parameters.columns
            ]
            parameters = parameters[param_cols]
            residual_frame = strand.residuals
            residuals = (
                residual_frame[
                    (residual_frame["engine_id"] == engine_id)
                    & (residual_frame["phase"] == "cruise_3")
                ][["flight", "d_egt_c", "d_fuel_flow_pph", "d_n2_pct", "d_t30_c"]]
                if residual_frame is not None
                else pd.DataFrame()
            )
        else:
            # The most recent recording is the one worth showing: it is where the fault, if any,
            # is furthest developed.
            latest_flight = int(parameters["flight"].max())
            parameters = parameters[parameters["flight"] == latest_flight].head(600)
            residuals = pd.DataFrame()

        features = strand.features[strand.features["engine_id"] == engine_id]
        feature_cols = [c for c in features.columns if c not in ("engine_id",)]

        symptom_cols = ["flight"] + [
            c for c in engine.columns if c.startswith(("symptom.", "exoneration."))
        ]
        diagnosis_cols = [
            c
            for c in (
                "flight",
                "confidence",
                "n_symptoms_active",
                "exonerated",
                "exonerated_by",
                "declared",
                "severity",
            )
            if c in engine.columns
        ]

        alerts = engine[engine["declared"]]
        evidence = evidence_summary(alerts.iloc[0], spec) if not alerts.empty else ""

        return {
            "engine_id": engine_id,
            "strand": spec.strand,
            "parameters": _records(parameters),
            "residuals": _records(residuals),
            "features": _records(features[feature_cols]),
            "symptoms": _records(engine[symptom_cols]),
            "diagnosis": _records(engine[diagnosis_cols]),
            "first_alert_flight": _clean(alerts["flight"].iloc[0]) if not alerts.empty else None,
            "evidence": evidence,
            "recommendation": spec.diagnosis.recommendation,
        }


def spec_summary(spec: FailureModeSpec) -> dict[str, Any]:
    return {
        "id": spec.id,
        "name": spec.name,
        "strand": spec.strand,
        "analytic": spec.analytic,
        "owner": spec.owner,
        "description": spec.description,
        "symptoms": [
            {
                "name": s.name,
                "feature": s.feature,
                "direction": s.direction,
                "onset": s.onset,
                "saturation": s.saturation,
                "units": s.units,
                "persistence": s.persistence,
                "weight": s.weight,
                "required": s.required,
                "description": s.description,
            }
            for s in spec.symptoms
        ],
        "exonerations": [
            {
                "name": e.name,
                "feature": e.feature,
                "direction": e.direction,
                "threshold": e.threshold,
                "description": e.description,
            }
            for e in spec.exonerations
        ],
        "diagnosis": {
            "confidence_threshold": spec.diagnosis.confidence_threshold,
            "min_symptoms": spec.diagnosis.min_symptoms,
            "severity_feature": spec.diagnosis.severity_feature,
            "recommendation": spec.diagnosis.recommendation,
        },
    }


def spec_from_yaml(text: str) -> FailureModeSpec:
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("expected a YAML mapping at the top level")
    return FailureModeSpec.from_dict(raw)
