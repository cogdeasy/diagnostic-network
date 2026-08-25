"""Synthetic fleet data standing in for the historical flight data archive.

Two strands are produced, mirroring the EHM data model:

``snapshot``
    ~12 stabilised snapshots per flight, one row per snapshot, tens of parameters. This is the
    strand most existing Diagnostic Networks are built on.
``continuous``
    1 Hz time series for a flight, used for failure modes whose evidence is dynamic (oscillation,
    transient response) and invisible in snapshots.

The generator injects labelled faults with a known onset flight so that an analytic can be scored
against ground truth. Fleet behaviour that makes real data awkward is included on purpose: engine
to engine build scatter, sensor bias and noise, compressor washes that partially restore
performance, and occasional stuck sensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SNAPSHOT_PHASES: tuple[tuple[str, float, float, float], ...] = (
    # name, altitude (ft), mach, N1 (%)
    ("takeoff", 1_500.0, 0.28, 98.0),
    ("climb_5k", 5_000.0, 0.45, 94.0),
    ("climb_15k", 15_000.0, 0.62, 92.0),
    ("climb_25k", 25_000.0, 0.74, 90.5),
    ("top_of_climb", 33_000.0, 0.80, 89.0),
    ("cruise_1", 35_000.0, 0.82, 86.0),
    ("cruise_2", 35_000.0, 0.82, 85.5),
    ("cruise_3", 37_000.0, 0.83, 85.0),
    ("cruise_4", 37_000.0, 0.83, 84.6),
    ("cruise_5", 39_000.0, 0.84, 84.2),
    ("descent", 20_000.0, 0.70, 55.0),
    ("approach", 3_000.0, 0.30, 62.0),
)

CRUISE_PHASES = tuple(name for name, *_ in SNAPSHOT_PHASES if name.startswith("cruise"))


@dataclass(frozen=True)
class FleetConfig:
    """Size and composition of the generated fleet."""

    n_engines: int = 24
    n_flights: int = 120
    faulted_fraction: float = 0.35
    seed: int = 7
    #: fraction of the fleet given a degraded sensor rather than a real fault
    sensor_fault_fraction: float = 0.08


def _isa_temperature(altitude_ft: np.ndarray | float) -> np.ndarray | float:
    """Static air temperature (degC) from the standard atmosphere, troposphere only."""
    return 15.0 - 1.98 * (np.minimum(altitude_ft, 36_089.0) / 1000.0)


def _total_air_temperature(altitude_ft: float, mach: float) -> float:
    sat_k = _isa_temperature(altitude_ft) + 273.15
    return float(sat_k * (1 + 0.2 * mach**2) - 273.15)


def generate_fleet(config: FleetConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the snapshot strand plus the ground-truth label table.

    Returns ``(snapshots, labels)``. ``labels`` has one row per engine with the injected fault
    (``failure_mode``), the flight at which it started (``onset_flight``) and the flight at which a
    maintenance-relevant severity is reached (``actionable_flight``); healthy engines have NaN.
    """
    config = config or FleetConfig()
    rng = np.random.default_rng(config.seed)

    n_faulted = int(round(config.n_engines * config.faulted_fraction))
    n_sensor = int(round(config.n_engines * config.sensor_fault_fraction))
    order = rng.permutation(config.n_engines)
    faulted = set(order[:n_faulted].tolist())
    sensor_faulted = set(order[n_faulted : n_faulted + n_sensor].tolist())

    rows: list[dict[str, float | str | int]] = []
    labels: list[dict[str, float | str | int]] = []

    for engine_idx in range(config.n_engines):
        engine_id = f"ESN-{70_001 + engine_idx}"
        # Build scatter: every engine leaves the shop slightly different.
        bias = {
            "egt": rng.normal(0.0, 6.0),
            "fuel_flow": rng.normal(0.0, 0.9),
            "n2": rng.normal(0.0, 0.15),
            "p30": rng.normal(0.0, 1.2),
        }
        # Slow, benign deterioration every engine shows over its life.
        wear_rate = abs(rng.normal(0.018, 0.006))  # degC of EGT margin loss per flight
        wash_flights = sorted(
            rng.choice(np.arange(20, config.n_flights - 5), size=2, replace=False)
        )

        is_faulted = engine_idx in faulted
        # Faults start early enough that the archive contains their development, as a validation
        # data set curated by an engineer would.
        onset = int(rng.integers(20, max(25, config.n_flights - 50))) if is_faulted else -1
        # HPT efficiency loss: EGT and fuel flow rise together, N2 creeps up.
        fault_rate = float(rng.uniform(0.10, 0.26)) if is_faulted else 0.0

        has_sensor_fault = engine_idx in sensor_faulted
        sensor_fault_flight = (
            int(rng.integers(30, config.n_flights - 10)) if has_sensor_fault else -1
        )

        actionable = np.nan
        for flight in range(config.n_flights):
            wear = wear_rate * flight
            for wash in wash_flights:
                if flight >= wash:
                    wear -= 0.45 * wear_rate * wash  # a wash recovers part of the accumulated loss
            fault_progress = max(0.0, flight - onset) if is_faulted else 0.0
            egt_fault = fault_rate * fault_progress
            if is_faulted and np.isnan(actionable) and egt_fault >= 12.0:
                actionable = flight

            for snap_idx, (phase, alt, mach, n1_nom) in enumerate(SNAPSHOT_PHASES):
                mach_j = mach + rng.normal(0.0, 0.004)
                alt_j = alt + rng.normal(0.0, 250.0)
                n1 = n1_nom + rng.normal(0.0, 0.35)
                tat = _total_air_temperature(alt_j, mach_j) + rng.normal(0.0, 2.5)

                # Baseline thermodynamics: monotonic in corrected speed, weakly in TAT.
                n1_corr = n1 / np.sqrt((tat + 273.15) / 288.15)
                egt = (
                    240.0
                    + 6.35 * (n1_corr - 80.0)
                    + 0.052 * (n1_corr - 80.0) ** 2
                    + 0.92 * tat
                    - 0.00042 * alt_j
                )
                fuel_flow = 900.0 + 46.0 * (n1_corr - 80.0) + 0.32 * (n1_corr - 80.0) ** 2
                fuel_flow *= 1.0 - 0.000011 * alt_j
                n2 = 61.0 + 0.40 * n1 + 0.0016 * (n1 - 80.0) ** 2
                p30 = 210.0 + 5.9 * (n1_corr - 80.0) - 0.0035 * alt_j
                t30 = 430.0 + 4.1 * (n1_corr - 80.0) + 0.55 * tat

                # Deterioration and injected fault raise EGT, burn and spool speed together.
                egt += wear + egt_fault + bias["egt"]
                fuel_flow += 3.1 * (wear + egt_fault) / 6.0 + bias["fuel_flow"]
                n2 += 0.021 * egt_fault + bias["n2"]
                t30 += 0.7 * egt_fault
                p30 += bias["p30"] - 0.05 * egt_fault

                egt_meas = egt + rng.normal(0.0, 2.2)
                if has_sensor_fault and flight >= sensor_fault_flight:
                    # Drifting EGT thermocouple: looks like a fault in one parameter only.
                    egt_meas += 0.9 * (flight - sensor_fault_flight) + rng.normal(0.0, 4.0)

                rows.append(
                    {
                        "engine_id": engine_id,
                        "flight": flight,
                        "snapshot": snap_idx,
                        "phase": phase,
                        "altitude_ft": alt_j,
                        "mach": mach_j,
                        "tat_c": tat,
                        "n1_pct": n1,
                        "n2_pct": n2 + rng.normal(0.0, 0.05),
                        "egt_c": egt_meas,
                        "fuel_flow_pph": fuel_flow + rng.normal(0.0, 4.0),
                        "p30_psia": p30 + rng.normal(0.0, 0.8),
                        "t30_c": t30 + rng.normal(0.0, 1.5),
                        "oil_temp_c": 88.0 + 0.22 * (n1 - 80.0) + rng.normal(0.0, 1.5),
                        "oil_press_psi": 46.0 + 0.09 * (n2 - 90.0) + rng.normal(0.0, 0.7),
                        "vib_n1_ips": 0.22 + rng.normal(0.0, 0.03),
                        "vib_n2_ips": 0.18 + 0.0009 * egt_fault + rng.normal(0.0, 0.025),
                        "bleed_open": float(phase in ("descent", "approach")),
                    }
                )

        labels.append(
            {
                "engine_id": engine_id,
                "failure_mode": "hpt_efficiency_loss" if is_faulted else "none",
                "onset_flight": float(onset) if is_faulted else np.nan,
                "actionable_flight": actionable if is_faulted else np.nan,
                "sensor_fault_flight": float(sensor_fault_flight) if has_sensor_fault else np.nan,
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(labels)


@dataclass(frozen=True)
class ContinuousConfig:
    """Size and composition of the generated continuous-strand data set."""

    n_engines: int = 16
    n_flights: int = 8
    duration_s: int = 900
    sample_rate_hz: float = 1.0
    faulted_fraction: float = 0.375
    seed: int = 11


def generate_continuous(
    config: ContinuousConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 1 Hz cruise recordings plus labels for fuel metering valve stiction.

    A sticking metering valve produces a low-frequency limit cycle: fuel flow hunts around the
    commanded value and N1 follows with a lag. The oscillation grows over successive flights and is
    entirely invisible to the snapshot strand, which averages it away.
    """
    config = config or ContinuousConfig()
    rng = np.random.default_rng(config.seed)
    n = int(config.duration_s * config.sample_rate_hz)
    t = np.arange(n) / config.sample_rate_hz

    n_faulted = int(round(config.n_engines * config.faulted_fraction))
    faulted = set(rng.permutation(config.n_engines)[:n_faulted].tolist())

    rows: list[pd.DataFrame] = []
    labels: list[dict[str, float | str]] = []

    for engine_idx in range(config.n_engines):
        engine_id = f"ESN-{80_001 + engine_idx}"
        is_faulted = engine_idx in faulted
        onset = int(rng.integers(1, config.n_flights - 2)) if is_faulted else -1
        # Below the 0.5 Hz Nyquist of the 1 Hz continuous strand, as a real limit cycle would be
        # for it to be observable at all.
        limit_cycle_hz = float(rng.uniform(0.10, 0.34))

        for flight in range(config.n_flights):
            # Cruise command: slow drift plus small step changes from the autothrottle.
            command = (
                85.0
                + 0.4 * np.sin(2 * np.pi * t / 640.0)
                + 0.15 * rng.standard_normal(n).cumsum() / np.sqrt(n)
            )
            fuel_cmd = 2_450.0 + 24.0 * (command - 85.0)

            amplitude = 0.0
            if is_faulted and flight >= onset:
                amplitude = 9.0 + 11.0 * (flight - onset)
            phase = rng.uniform(0, 2 * np.pi)
            limit_cycle = amplitude * np.sin(2 * np.pi * limit_cycle_hz * t + phase)
            # Stiction gives a squared-off cycle rather than a pure tone.
            limit_cycle += (
                0.28
                * amplitude
                * np.sign(limit_cycle)
                * (np.abs(limit_cycle) > 0.6 * max(amplitude, 1e-9))
            )

            fuel_flow = fuel_cmd + limit_cycle + rng.normal(0.0, 6.0, n)
            # N1 responds to fuel flow through first-order engine lag.
            lag = np.zeros(n)
            alpha = 0.12
            for i in range(1, n):
                lag[i] = lag[i - 1] + alpha * ((fuel_flow[i] - fuel_cmd[i]) / 24.0 - lag[i - 1])
            n1 = command + 0.35 * lag + rng.normal(0.0, 0.02, n)

            rows.append(
                pd.DataFrame(
                    {
                        "engine_id": engine_id,
                        "flight": flight,
                        "time_s": t,
                        "n1_cmd_pct": command,
                        "n1_pct": n1,
                        "fuel_flow_cmd_pph": fuel_cmd,
                        "fuel_flow_pph": fuel_flow,
                        "p30_psia": 208.0 + 0.02 * (fuel_flow - fuel_cmd) + rng.normal(0.0, 0.4, n),
                        "vib_n2_ips": 0.18
                        + 0.00025 * np.abs(limit_cycle)
                        + rng.normal(0.0, 0.01, n),
                    }
                )
            )

        labels.append(
            {
                "engine_id": engine_id,
                "failure_mode": "fmv_stiction" if is_faulted else "none",
                "onset_flight": float(onset) if is_faulted else np.nan,
            }
        )

    return pd.concat(rows, ignore_index=True), pd.DataFrame(labels)
