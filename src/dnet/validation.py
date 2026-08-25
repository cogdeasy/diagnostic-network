"""Validation against labelled historical data.

This is the stage that decides whether an analytic is fit to release, so it is deliberately scored
the way an EHM engineer would judge it rather than the way a classifier is usually scored: does it
catch the failures, how much warning does it give before the fault becomes actionable, and how
often does it disturb a healthy engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .spec import AcceptanceCriteria

__all__ = ["AcceptanceCriteria", "ValidationResult", "validate"]


@dataclass
class ValidationResult:
    """Fleet-level metrics plus the per-engine detail behind them."""

    failure_mode: str
    metrics: dict[str, float]
    per_engine: pd.DataFrame
    criteria: AcceptanceCriteria = field(default_factory=AcceptanceCriteria)

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def failures(self) -> list[str]:
        """Human-readable list of the acceptance criteria that were not met."""
        out = []
        if self.metrics["detection_rate"] < self.criteria.min_detection_rate:
            out.append(
                f"detection rate {self.metrics['detection_rate']:.2f} "
                f"< {self.criteria.min_detection_rate:.2f}"
            )
        if self.metrics["false_alarm_rate"] > self.criteria.max_false_alarm_rate:
            out.append(
                f"false alarm rate {self.metrics['false_alarm_rate']:.2f} "
                f"> {self.criteria.max_false_alarm_rate:.2f}"
            )
        lead = self.metrics["median_lead_time_flights"]
        if not np.isnan(lead) and lead < self.criteria.min_median_lead_time:
            out.append(
                f"median lead time {lead:.1f} flights < {self.criteria.min_median_lead_time:.1f}"
            )
        return out

    def to_markdown(self) -> str:
        rows = "\n".join(f"| {k} | {v:.3f} |" for k, v in self.metrics.items())
        status = "PASS" if self.passed else "FAIL: " + "; ".join(self.failures)
        return (
            f"### {self.failure_mode} — {status}\n\n"
            "| metric | value |\n| --- | --- |\n" + rows + "\n"
        )


def validate(
    diagnoses: pd.DataFrame,
    labels: pd.DataFrame,
    failure_mode: str,
    criteria: AcceptanceCriteria | None = None,
) -> ValidationResult:
    """Score a run of a Diagnostic Network against ground-truth labels.

    ``diagnoses`` is the output of :meth:`dnet.pipeline.DiagnosticNetwork.run`; ``labels`` needs
    ``engine_id``, ``failure_mode`` and ``onset_flight``, and may carry ``actionable_flight``
    (the flight at which the fault becomes maintenance-relevant) to score warning time.
    """
    criteria = criteria or AcceptanceCriteria()
    last_flight = float(diagnoses["flight"].max())
    labels = labels.set_index("engine_id")

    records: list[dict[str, object]] = []
    for engine_id, group in diagnoses.groupby("engine_id", sort=True):
        group = group.sort_values("flight")
        declared = group[group["declared"]]
        first_alert = float(declared["flight"].iloc[0]) if not declared.empty else np.nan

        label = labels.loc[engine_id] if engine_id in labels.index else None
        is_faulted = bool(label is not None and label["failure_mode"] == failure_mode)
        onset = float(label["onset_flight"]) if is_faulted else np.nan
        actionable = (
            float(label.get("actionable_flight", np.nan))
            if is_faulted and not pd.isna(label.get("actionable_flight", np.nan))
            else last_flight
        )

        detected = bool(is_faulted and not np.isnan(first_alert) and first_alert >= onset)
        premature = bool(is_faulted and not np.isnan(first_alert) and first_alert < onset)
        records.append(
            {
                "engine_id": engine_id,
                "faulted": is_faulted,
                "onset_flight": onset,
                "actionable_flight": actionable if is_faulted else np.nan,
                "first_alert_flight": first_alert,
                "detected": detected,
                "premature_alert": premature,
                "false_alarm": bool(not is_faulted and not np.isnan(first_alert)),
                "detection_delay_flights": first_alert - onset if detected else np.nan,
                "lead_time_flights": actionable - first_alert if detected else np.nan,
                "peak_confidence": float(group["confidence"].max()),
            }
        )

    per_engine = pd.DataFrame(records)
    faulted = per_engine[per_engine["faulted"]]
    healthy = per_engine[~per_engine["faulted"]]
    detected = faulted[faulted["detected"]]

    metrics = {
        "engines_scored": float(len(per_engine)),
        "faulted_engines": float(len(faulted)),
        "detection_rate": float(detected.shape[0] / len(faulted)) if len(faulted) else np.nan,
        "false_alarm_rate": float(healthy["false_alarm"].mean()) if len(healthy) else np.nan,
        "precision": float(
            detected.shape[0] / max(1, detected.shape[0] + int(healthy["false_alarm"].sum()))
        ),
        "mean_detection_delay_flights": float(detected["detection_delay_flights"].mean())
        if not detected.empty
        else np.nan,
        "median_lead_time_flights": float(detected["lead_time_flights"].median())
        if not detected.empty
        else np.nan,
    }

    return ValidationResult(
        failure_mode=failure_mode, metrics=metrics, per_engine=per_engine, criteria=criteria
    )
