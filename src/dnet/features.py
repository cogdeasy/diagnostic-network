"""Feature stage: condense residuals into one row of evidence per engine and flight.

Snapshot features are levels and trends of the model residuals over a rolling window of flights.
Continuous features are spectral: they describe the dynamic content of a single recording, which
the snapshot strand cannot see because it averages over it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from .data import CRUISE_PHASES

#: Rolling window, in flights, over which snapshot levels and trends are computed.
DEFAULT_WINDOW = 10

#: Ratio of fuel-flow residual to EGT residual expected when EGT rises from a real efficiency loss
#: rather than from an instrumentation problem. Used to build the decoupling feature.
FUEL_TO_EGT_RATIO = 0.52


def _slope_per_100(y: pd.Series) -> float:
    """Least-squares slope of ``y`` against flight number, scaled to units per 100 flights."""
    values = y.to_numpy(dtype=float)
    if len(values) < 3 or np.all(np.isnan(values)):
        return float("nan")
    x = np.arange(len(values), dtype=float)
    mask = ~np.isnan(values)
    if mask.sum() < 3:
        return float("nan")
    slope = np.polyfit(x[mask], values[mask], 1)[0]
    return float(slope * 100.0)


def snapshot_features(
    residuals: pd.DataFrame, window: int = DEFAULT_WINDOW, phases: tuple[str, ...] = CRUISE_PHASES
) -> pd.DataFrame:
    """Per-flight levels, trends and cross-parameter consistency from snapshot residuals.

    Only stabilised cruise snapshots are used: they are the least noisy operating points and the
    ones the performance model represents best.
    """
    cruise = residuals[residuals["phase"].isin(phases)]
    if cruise.empty:
        raise ValueError(f"no snapshots in phases {phases}")

    per_flight = (
        cruise.groupby(["engine_id", "flight"], sort=True)[
            ["d_egt_c", "d_fuel_flow_pph", "d_n2_pct", "d_t30_c", "d_p30_psia"]
        ]
        .median()
        .reset_index()
        .rename(
            columns={
                "d_egt_c": "degt",
                "d_fuel_flow_pph": "dff",
                "d_n2_pct": "dn2",
                "d_t30_c": "dt30",
                "d_p30_psia": "dp30",
            }
        )
    )

    frames = []
    for engine_id, group in per_flight.groupby("engine_id", sort=True):
        group = group.sort_values("flight").copy()
        roll = group.rolling(window=window, min_periods=max(3, window // 2))
        group["degt_level"] = roll["degt"].median()
        group["dff_level"] = roll["dff"].median()
        group["dn2_level"] = roll["dn2"].median()
        group["dt30_level"] = roll["dt30"].median()
        group["degt_trend_per_100"] = roll["degt"].apply(_slope_per_100, raw=False)
        group["dff_trend_per_100"] = roll["dff"].apply(_slope_per_100, raw=False)
        group["degt_dff_correlation"] = (
            group["degt"].rolling(window=window, min_periods=max(3, window // 2)).corr(group["dff"])
        )
        # Large and positive when EGT has moved without a matching change in burn: the signature of
        # a drifting thermocouple rather than a loss of turbine efficiency.
        group["degt_dff_decoupling"] = group["degt_level"] - group["dff_level"] / FUEL_TO_EGT_RATIO
        group["engine_id"] = engine_id
        frames.append(group)

    return pd.concat(frames, ignore_index=True)


def continuous_features(
    recordings: pd.DataFrame,
    sample_rate_hz: float = 1.0,
    band: tuple[float, float] = (0.08, 0.40),
) -> pd.DataFrame:
    """Spectral features of the fuel-flow and N1 tracking errors, one row per engine and flight.

    A healthy control loop leaves broadband tracking error. Valve stiction concentrates that error
    into a narrow band and drags N1 along with it, so band power, spectral concentration and the
    fuel/N1 coherence at the dominant frequency separate the two.
    """
    rows: list[dict[str, float | str | int]] = []
    for (engine_id, flight), group in recordings.groupby(["engine_id", "flight"], sort=True):
        group = group.sort_values("time_s")
        fuel_error = (group["fuel_flow_pph"] - group["fuel_flow_cmd_pph"]).to_numpy()
        n1_error = (group["n1_pct"] - group["n1_cmd_pct"]).to_numpy()
        nperseg = min(256, len(fuel_error))

        freqs, psd_fuel = signal.welch(
            fuel_error, fs=sample_rate_hz, nperseg=nperseg, detrend="linear"
        )
        in_band = (freqs >= band[0]) & (freqs <= band[1])
        df = float(freqs[1] - freqs[0])
        band_power = float(psd_fuel[in_band].sum() * df)
        total_power = float(psd_fuel.sum() * df)

        _, psd_n1 = signal.welch(n1_error, fs=sample_rate_hz, nperseg=nperseg, detrend="linear")
        n1_band_power = float(psd_n1[in_band].sum() * df)

        peak_idx = int(np.argmax(np.where(in_band, psd_fuel, -np.inf)))
        dominant_hz = float(freqs[peak_idx])

        coh_freqs, coherence = signal.coherence(
            fuel_error, n1_error, fs=sample_rate_hz, nperseg=nperseg
        )
        coherence_at_peak = float(np.interp(dominant_hz, coh_freqs, coherence))

        rows.append(
            {
                "engine_id": engine_id,
                "flight": int(flight),
                # Amplitude of the equivalent sine wave carrying the in-band power.
                "fuel_osc_amplitude_pph": float(np.sqrt(2.0 * band_power)),
                "n1_osc_amplitude_pct": float(np.sqrt(2.0 * n1_band_power)),
                "spectral_concentration": band_power / total_power if total_power > 0 else 0.0,
                "dominant_frequency_hz": dominant_hz,
                "fuel_n1_coherence": coherence_at_peak,
            }
        )
    return pd.DataFrame(rows)
