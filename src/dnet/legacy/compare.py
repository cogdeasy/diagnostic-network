"""Compare a migrated analytic against the incumbent system's own printed output.

Validation against labelled history answers "is the analytic right". This answers the question an
engineer signing off a migration actually asks first: "does it do what the system it replaces
does, on the same data". Any disagreement is listed field by field so it can be adjudicated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .cards import ListingRow

#: Migrated column -> column of the incumbent listing.
COMPARED_FIELDS = {
    "reports": "reports",
    "egtm": "egtm",
    "rate": "rate",
    "vibration_max": "vib",
    "cycles_remaining": "cycrem",
    "alert": "alert",
    "reason": "reason",
}


@dataclass
class EquivalenceReport:
    """Field-level agreement between the migrated analytic and the incumbent listing."""

    engines: int
    agreeing: int
    field_mismatches: dict[str, int]
    differences: pd.DataFrame
    missing_from_listing: list[str]
    missing_from_run: list[str]

    @property
    def equivalent(self) -> bool:
        return (
            self.agreeing == self.engines
            and not self.missing_from_listing
            and not self.missing_from_run
        )

    def summary(self) -> str:
        status = "EQUIVALENT" if self.equivalent else "DIFFERENCES FOUND"
        lines = [
            f"{status}: {self.agreeing}/{self.engines} engines agree with the incumbent listing"
        ]
        for field_name, count in self.field_mismatches.items():
            if count:
                lines.append(f"  {field_name}: {count} engine(s) differ")
        for esn in self.missing_from_listing:
            lines.append(f"  {esn}: scored here, absent from the listing")
        for esn in self.missing_from_run:
            lines.append(f"  {esn}: in the listing, not scored here")
        return "\n".join(lines)


def compare(evaluated: pd.DataFrame, listing: dict[str, ListingRow]) -> EquivalenceReport:
    """Diff a migrated fleet sweep against the parsed incumbent listing."""
    scored = {row["esn"]: row for row in evaluated.to_dict("records")}
    shared = [esn for esn in scored if esn in listing]

    mismatch_counts = dict.fromkeys(COMPARED_FIELDS, 0)
    differences: list[dict[str, Any]] = []
    agreeing = 0
    for esn in shared:
        row = scored[esn]
        golden = listing[esn]
        engine_ok = True
        for ours, theirs in COMPARED_FIELDS.items():
            mine = row[ours]
            reference = getattr(golden, theirs)
            if isinstance(mine, str):
                mine, reference = mine.strip(), str(reference).strip()
            else:
                mine, reference = int(mine), int(reference)
            if mine != reference:
                engine_ok = False
                mismatch_counts[ours] += 1
                differences.append(
                    {"esn": esn, "field": ours, "migrated": mine, "incumbent": reference}
                )
        agreeing += int(engine_ok)

    return EquivalenceReport(
        engines=len(shared),
        agreeing=agreeing,
        field_mismatches=mismatch_counts,
        differences=pd.DataFrame(
            differences, columns=["esn", "field", "migrated", "incumbent"]
        ),
        missing_from_listing=sorted(set(scored) - set(listing)),
        missing_from_run=sorted(set(listing) - set(scored)),
    )
