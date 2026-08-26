"""Execute a migrated legacy alert specification over card-image fleet data.

The rule structure is data, not code: ``specs/legacy/ehm_fleet_alerting.yaml`` states the limits,
the reason bits and the order the rules fire in, and this module evaluates them. That is the
whole point of the migration — the analytic an engineer reviews is the spec, and the code below
is shared by every failure mode expressed in this form.

Arithmetic follows the incumbent: integers throughout, C truncation-toward-zero on division, and
the same scaling. Where the legacy behaviour is surprising it is reproduced, not corrected.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .cards import EngineRecord
from .dates import day_diff, is_date

LEVEL_NAMES = ("", "WTCH", "ACT", "AOG")

_OPS = {
    "le": lambda a, b: a <= b,
    "lt": lambda a, b: a < b,
    "ge": lambda a, b: a >= b,
    "gt": lambda a, b: a > b,
    "eq": lambda a, b: a == b,
}


class LegacySpecError(ValueError):
    """Raised when a migrated specification is malformed."""


def _c_div(numerator: int, denominator: int) -> int:
    """C integer division: truncate toward zero, unlike Python's floor division."""
    quotient = abs(numerator) // abs(denominator)
    return -quotient if (numerator < 0) != (denominator < 0) else quotient


@dataclass(frozen=True)
class Rule:
    name: str
    quantity: str
    op: str
    limit: Any
    level: str
    escalation: str
    reason: str | None = None
    else_of: str | None = None
    needs_reports: bool = False
    needs_due_date: bool = False


@dataclass(frozen=True)
class LegacySpec:
    """A legacy analytic expressed as limits plus ordered rules."""

    id: str
    name: str
    description: str
    source: dict[str, Any]
    trend: dict[str, Any]
    limits: dict[str, Any]
    reasons: list[str]
    rules: list[Rule]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LegacySpec:
        for key in ("id", "name", "trend", "limits", "reasons", "rules"):
            if key not in raw:
                raise LegacySpecError(f"missing required field: {key}")
        rules = []
        for entry in raw["rules"]:
            unknown = set(entry) - set(Rule.__dataclass_fields__)
            if unknown:
                raise LegacySpecError(f"rule {entry.get('name')}: unknown keys {sorted(unknown)}")
            if entry["op"] not in _OPS:
                raise LegacySpecError(f"rule {entry['name']}: unknown operator {entry['op']}")
            if entry["escalation"] not in ("assign", "raise"):
                raise LegacySpecError(f"rule {entry['name']}: unknown escalation")
            rules.append(Rule(**entry))
        return cls(
            id=raw["id"],
            name=raw["name"],
            description=raw.get("description", ""),
            source=raw.get("source", {}),
            trend=raw["trend"],
            limits=raw["limits"],
            reasons=list(raw["reasons"]),
            rules=rules,
        )

    @classmethod
    def load(cls, path: str | Path) -> LegacySpec:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))


def _trend(engine: EngineRecord, spec: LegacySpec) -> dict[str, Any]:
    """Least squares margin trend, in the incumbent's scaled integer arithmetic."""
    n = sx = sy = sxy = sxx = 0
    last = 0
    oil_low = 0
    vib_max = 0
    scale = int(spec.trend["cycle_scale"])
    for report in engine.reports:
        x = report.cyc // scale
        y = report.egtm
        n += 1
        sx += x
        sy += y
        sxy += x * y
        sxx += x * x
        last = report.egtm
        vib_max = max(vib_max, report.vib)
        if 0 < report.oilp < int(spec.limits["oil_pressure_min_psi"]):
            oil_low += 1

    rate = 0
    if n >= int(spec.trend["min_points_for_rate"]):
        num = n * sxy - sx * sy
        den = n * sxx - sx * sx
        if den != 0:
            # deg C per hundred cycles -> per thousand, then tenths; sign inverted so that a
            # deteriorating engine reads positive.
            rate = _c_div(-(num * int(spec.trend["rate_scale"])), den)

    egtm = last if n else -1
    redline = int(spec.trend["redline_margin_c"])
    if rate > 0 and egtm > redline:
        cycrem = ((egtm - redline) * 10000) // rate
    elif rate > 0:
        cycrem = 0
    else:
        cycrem = int(spec.trend["no_rate_cycles_remaining"])

    return {
        "reports": n,
        "egtm": egtm,
        "rate": rate,
        "vibration_max": vib_max,
        "oil_low_reports": oil_low,
        "cycles_remaining": cycrem,
    }


def evaluate_engine(engine: EngineRecord, spec: LegacySpec, run_date: str) -> dict[str, Any]:
    """Trend one engine and fire the alert rules in specification order."""
    derived = _trend(engine, spec)
    has_due_date = is_date(engine.svdue)
    quantities = {
        **derived,
        "cycles_since_new": engine.csn,
        "status": engine.status,
        "days_to_shop_visit": day_diff(run_date, engine.svdue) if has_due_date else None,
    }

    level = 0
    reasons: set[str] = set()
    fired: dict[str, bool] = {}
    for rule in spec.rules:
        if rule.needs_reports and derived["reports"] == 0:
            fired[rule.name] = False
            continue
        if rule.needs_due_date and not has_due_date:
            fired[rule.name] = False
            continue
        if rule.else_of and fired.get(rule.else_of):
            fired[rule.name] = False
            continue
        limit = rule.limit
        if isinstance(limit, str):
            limit = spec.limits.get(limit, limit)
        value = quantities[rule.quantity]
        hit = value is not None and _OPS[rule.op](value, limit)
        fired[rule.name] = hit
        if not hit:
            continue
        if rule.reason:
            reasons.add(rule.reason)
        target = LEVEL_NAMES.index(rule.level)
        level = target if rule.escalation == "assign" else max(level, target)

    return {
        "esn": engine.esn,
        "etype": engine.etype,
        "acreg": engine.acreg,
        "oper": engine.oper,
        **derived,
        "alert": LEVEL_NAMES[level],
        "reason": "".join(bit if bit in reasons else "." for bit in spec.reasons),
        "rules_fired": [name for name, hit in fired.items() if hit],
    }


def evaluate_fleet(
    fleet: dict[str, EngineRecord],
    spec: LegacySpec,
    run_date: str,
) -> pd.DataFrame:
    """Sweep the whole fleet, one row per engine, ordered as the fleet master is."""
    rows = [evaluate_engine(engine, spec, run_date) for engine in fleet.values()]
    return pd.DataFrame(rows)
