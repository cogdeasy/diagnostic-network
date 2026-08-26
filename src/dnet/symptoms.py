"""Symptom stage: grade features into bounded evidence, with persistence.

A symptom is a graded truth value in [0, 1] rather than a hard threshold crossing, so that evidence
accumulates smoothly instead of chattering around a limit. A symptom only counts once it has held
for the number of consecutive observations the spec demands, which is what stops single noisy
flights from raising an alert.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import FailureModeSpec, SymptomSpec


def membership(values: pd.Series | np.ndarray, symptom: SymptomSpec) -> np.ndarray:
    """Grade ``values`` so that 0 is no evidence and 1 is saturated evidence.

    Grading runs from onset to saturation, whichever way round they are written: a falling symptom
    is naturally authored with onset above saturation, but ``direction: decrease`` with the two the
    other way round means the same thing, so the grading is inverted rather than read backwards.
    """
    x = np.asarray(values, dtype=float)
    if symptom.direction == "absolute":
        x = np.abs(x)
    span = symptom.saturation - symptom.onset
    graded = (x - symptom.onset) / span
    if symptom.direction == "decrease" and span > 0:
        # 'decrease' with onset above saturation is the natural way to write a falling symptom;
        # if the author wrote them the other way round, invert so the grading still rises with
        # severity.
        graded = 1.0 - graded
    graded = np.clip(graded, 0.0, 1.0)
    graded[np.isnan(x)] = np.nan
    return graded


def _persisted(active: np.ndarray, persistence: int) -> np.ndarray:
    """True where ``active`` has been continuously true for ``persistence`` observations."""
    if persistence <= 1:
        return active
    run = np.zeros(len(active), dtype=int)
    count = 0
    for i, flag in enumerate(active):
        count = count + 1 if flag else 0
        run[i] = count
    return run >= persistence


def evaluate_symptoms(features: pd.DataFrame, spec: FailureModeSpec) -> pd.DataFrame:
    """Return the feature frame with one graded ``symptom.<name>`` column per declared symptom."""
    missing = [s.feature for s in spec.symptoms if s.feature not in features.columns]
    missing += [e.feature for e in spec.exonerations if e.feature not in features.columns]
    if missing:
        raise KeyError(f"spec {spec.id!r} references unknown features: {sorted(set(missing))}")

    out = features.sort_values(["engine_id", "flight"]).copy()
    for symptom in spec.symptoms:
        column = f"symptom.{symptom.name}"
        graded = np.full(len(out), np.nan)
        for _, index in out.groupby("engine_id", sort=False).groups.items():
            positions = out.index.get_indexer(index)
            values = membership(out.loc[index, symptom.feature], symptom)
            active = _persisted(np.nan_to_num(values, nan=0.0) > 0.0, symptom.persistence)
            graded[positions] = np.where(active, values, 0.0)
        out[column] = graded

    for exoneration in spec.exonerations:
        values = out[exoneration.feature].to_numpy(dtype=float)
        if exoneration.direction == "absolute":
            values = np.abs(values)
        triggered = (
            values < exoneration.threshold
            if exoneration.direction == "decrease"
            else values > exoneration.threshold
        )
        out[f"exoneration.{exoneration.name}"] = triggered & ~np.isnan(values)

    return out.reset_index(drop=True)
