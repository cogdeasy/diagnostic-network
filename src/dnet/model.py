"""Model simulation stage: expected engine behaviour at the observed operating point.

Raw parameters cannot be trended directly because they are dominated by the flight condition. The
model stage predicts what each parameter should be for the observed altitude, Mach, temperature and
spool speed, so downstream stages work on residuals (measured minus expected) instead.

The model here is a regression on corrected speed and flight condition, fitted on the early life of
the fleet. In production this stage is where an existing thermodynamic model or Merlin surrogate is
plugged in; the interface (``fit`` / ``residuals``) is unchanged by that substitution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Parameters the performance model predicts, and therefore that can be trended as residuals.
MODELLED_PARAMETERS: tuple[str, ...] = ("egt_c", "fuel_flow_pph", "n2_pct", "t30_c", "p30_psia")


def _design_matrix(df: pd.DataFrame) -> np.ndarray:
    n1_corr = df["n1_pct"].to_numpy() / np.sqrt((df["tat_c"].to_numpy() + 273.15) / 288.15)
    x = n1_corr - 80.0
    return np.column_stack(
        [
            np.ones(len(df)),
            x,
            x**2,
            df["tat_c"].to_numpy(),
            df["altitude_ft"].to_numpy() / 1000.0,
            df["mach"].to_numpy(),
        ]
    )


@dataclass
class PerformanceModel:
    """Least-squares performance model shared by the fleet, with per-engine build offsets."""

    coefficients: dict[str, np.ndarray] = field(default_factory=dict)
    #: (engine_id, phase) -> parameter -> offset
    engine_offsets: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)
    baseline_flights: int = 15

    def fit(self, snapshots: pd.DataFrame, baseline_flights: int | None = None) -> PerformanceModel:
        """Fit on the early life of every engine, which is taken to be fault free.

        Offsets are held per engine and per flight phase: they absorb build scatter and sensor bias
        and, at the same time, whatever bias the regression carries at that operating point. A
        residual of zero therefore means "as this engine behaved at this condition when it entered
        service" rather than "as the fleet behaves on average".
        """
        if baseline_flights is not None:
            self.baseline_flights = baseline_flights
        baseline = snapshots[snapshots["flight"] < self.baseline_flights]
        if baseline.empty:
            raise ValueError("no flights available below the baseline window")

        design = _design_matrix(baseline)
        for parameter in MODELLED_PARAMETERS:
            coef, *_ = np.linalg.lstsq(design, baseline[parameter].to_numpy(), rcond=None)
            self.coefficients[parameter] = coef

        predicted = self._predict_frame(baseline)
        for (engine_id, phase), group in baseline.groupby(["engine_id", "phase"], sort=True):
            idx = group.index
            self.engine_offsets[(str(engine_id), str(phase))] = {
                parameter: float((group[parameter] - predicted.loc[idx, parameter]).median())
                for parameter in MODELLED_PARAMETERS
            }
        return self

    def _predict_frame(self, snapshots: pd.DataFrame) -> pd.DataFrame:
        design = _design_matrix(snapshots)
        return pd.DataFrame(
            {p: design @ self.coefficients[p] for p in MODELLED_PARAMETERS},
            index=snapshots.index,
        )

    def predict(self, snapshots: pd.DataFrame) -> pd.DataFrame:
        """Expected values for every modelled parameter, including the engine's own offset."""
        if not self.coefficients:
            raise RuntimeError("model has not been fitted")
        predicted = self._predict_frame(snapshots)
        keys = list(
            zip(snapshots["engine_id"].astype(str), snapshots["phase"].astype(str), strict=True)
        )
        for parameter in MODELLED_PARAMETERS:
            offsets = np.array(
                [self.engine_offsets.get(key, {}).get(parameter, 0.0) for key in keys], dtype=float
            )
            predicted[parameter] = predicted[parameter] + offsets
        return predicted

    def residuals(self, snapshots: pd.DataFrame) -> pd.DataFrame:
        """``measured - expected`` for every modelled parameter, prefixed with ``d_``."""
        predicted = self.predict(snapshots)
        # 'snapshot' identifies the record within a flight where an extract carries one; it is
        # not a modelled parameter, so a real extract without it is still valid.
        keys = [c for c in ("engine_id", "flight", "snapshot", "phase") if c in snapshots.columns]
        out = snapshots[keys].copy()
        for parameter in MODELLED_PARAMETERS:
            out[f"d_{parameter}"] = (
                snapshots[parameter].to_numpy() - predicted[parameter].to_numpy()
            )
        return out
