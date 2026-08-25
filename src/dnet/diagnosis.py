"""Diagnosis stage: combine graded symptoms into a declared failure mode.

Confidence is the weighted mean of the graded symptoms, so a partial picture yields a partial
score. A diagnosis is only *declared* when the spec's gates are met: every required symptom is
present, enough symptoms are active, confidence clears the threshold and no exoneration fires.
Keeping the score and the declaration separate is what lets an engineer see near misses instead of
only alerts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import FailureModeSpec


def diagnose(symptoms: pd.DataFrame, spec: FailureModeSpec) -> pd.DataFrame:
    """Add ``confidence``, ``declared``, ``severity`` and supporting columns to ``symptoms``."""
    out = symptoms.copy()
    columns = [f"symptom.{s.name}" for s in spec.symptoms]
    weights = np.array([s.weight for s in spec.symptoms], dtype=float)
    graded = out[columns].to_numpy(dtype=float)
    known = ~np.isnan(graded)

    weighted = np.nansum(np.nan_to_num(graded) * weights, axis=1)
    available = (known * weights).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        confidence = np.where(available > 0, weighted / available, np.nan)

    active = np.nan_to_num(graded) > 0.0
    n_active = active.sum(axis=1)

    required_ok = np.ones(len(out), dtype=bool)
    for symptom in spec.required_symptoms:
        required_ok &= np.nan_to_num(out[f"symptom.{symptom.name}"].to_numpy(dtype=float)) > 0.0

    exoneration_columns = [f"exoneration.{e.name}" for e in spec.exonerations]
    exonerated = (
        out[exoneration_columns].to_numpy(dtype=bool).any(axis=1)
        if exoneration_columns
        else np.zeros(len(out), dtype=bool)
    )
    reason = np.full(len(out), "", dtype=object)
    for exoneration in spec.exonerations:
        hits = out[f"exoneration.{exoneration.name}"].to_numpy(dtype=bool)
        reason = np.where(hits & (reason == ""), exoneration.name, reason)

    out["confidence"] = confidence
    out["n_symptoms_active"] = n_active
    out["exonerated"] = exonerated
    out["exonerated_by"] = reason
    out["declared"] = (
        (np.nan_to_num(confidence) >= spec.diagnosis.confidence_threshold)
        & (n_active >= spec.diagnosis.min_symptoms)
        & required_ok
        & ~exonerated
    )

    if spec.diagnosis.severity_feature:
        severity = out[spec.diagnosis.severity_feature].to_numpy(dtype=float)
        out["severity"] = np.clip(np.abs(severity) / spec.diagnosis.severity_scale, 0.0, None)
    else:
        out["severity"] = np.nan

    out["failure_mode"] = spec.id
    return out


def evidence_summary(row: pd.Series, spec: FailureModeSpec) -> str:
    """One-line, human-readable account of why a row was or was not declared."""
    parts = []
    for symptom in spec.symptoms:
        value = row.get(f"symptom.{symptom.name}", np.nan)
        if not np.isnan(value) and value > 0:
            parts.append(f"{symptom.name}={value:.2f} ({row[symptom.feature]:.2f}{symptom.units})")
    if row.get("exonerated", False):
        return f"exonerated by {row['exonerated_by']}"
    if not parts:
        return "no active symptoms"
    return ", ".join(parts)
