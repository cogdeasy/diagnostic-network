"""Readers for the EHM/MRO 4.2C card-image data sets and printed listings.

Fields are fixed 80-column positions taken from ``include/dbio.h``; a leading asterisk marks a
comment card. Numeric fields follow ``fldint()``/``fldlng()``: blank reads as zero, a leading
minus is honoured, parsing stops at the first non-digit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

COMMENT_CHAR = "*"

_INT = re.compile(r"^\s*(-?)(\d*)")


def field_text(card: str, offset: int, width: int) -> str:
    """``fldcpy()``: fixed columns, blank padded if the card is short, trailing blanks stripped."""
    return card[offset : offset + width].ljust(width)[:width].strip()


def field_int(card: str, offset: int, width: int) -> int:
    """``fldint()``/``fldlng()``: lenient integer read of a fixed field."""
    sign, digits = _INT.match(field_text(card, offset, width)).groups()
    if not digits:
        return 0
    return -int(digits) if sign else int(digits)


@dataclass(frozen=True)
class FlightReport:
    """One downlinked cruise snapshot (``struct fltrec``)."""

    esn: str
    fdate: str
    fltno: str
    egt: int
    egtm: int
    n1: int
    n2: int
    ff: int
    oilp: int
    oilt: int
    vib: int
    cyc: int


@dataclass
class EngineRecord:
    """One fleet master record (``struct engrec``), before the trend sweep."""

    esn: str
    etype: str
    acreg: str
    oper: str
    tsn: int
    csn: int
    bstd: int
    status: str
    svdue: str
    reports: list[FlightReport] = field(default_factory=list)


def _cards(path: str | Path) -> list[str]:
    lines = Path(path).read_text().splitlines()
    return [line for line in lines if line.strip() and not line.startswith(COMMENT_CHAR)]


def read_fleet(path: str | Path) -> dict[str, EngineRecord]:
    """Load ``fleet.dat``. Later duplicates of an ESN are ignored, as ``dbio.c`` does."""
    fleet: dict[str, EngineRecord] = {}
    for card in _cards(path):
        esn = field_text(card, 0, 8)
        if not esn or esn in fleet:
            continue
        fleet[esn] = EngineRecord(
            esn=esn,
            etype=field_text(card, 9, 6),
            acreg=field_text(card, 16, 7),
            oper=field_text(card, 24, 4),
            tsn=field_int(card, 29, 7),
            csn=field_int(card, 37, 7),
            bstd=field_int(card, 45, 4),
            status=(card[50:51] or " ").upper(),
            svdue=field_text(card, 52, 6),
        )
    return fleet


def read_flights(path: str | Path, fleet: dict[str, EngineRecord]) -> int:
    """Load ``flights.dat`` into the engine report chains. Returns the number of reports kept.

    Reports for an ESN that is not in the fleet master are dropped, exactly as the loader does.
    """
    kept = 0
    for card in _cards(path):
        esn = field_text(card, 0, 8)
        engine = fleet.get(esn)
        if engine is None:
            continue
        engine.reports.append(
            FlightReport(
                esn=esn,
                fdate=field_text(card, 9, 6),
                fltno=field_text(card, 16, 6),
                egt=field_int(card, 23, 4),
                egtm=field_int(card, 28, 4),
                n1=field_int(card, 33, 4),
                n2=field_int(card, 38, 4),
                ff=field_int(card, 43, 5),
                oilp=field_int(card, 49, 3),
                oilt=field_int(card, 53, 3),
                vib=field_int(card, 57, 3),
                cyc=field_int(card, 61, 7),
            )
        )
        kept += 1
    return kept


@dataclass(frozen=True)
class ListingRow:
    """One engine line of the printed FLEET STATUS SUMMARY — the incumbent's answer."""

    esn: str
    reports: int
    egtm: int
    rate: int
    vib: int
    cycrem: int
    alert: str
    reason: str


_SUMMARY = re.compile(
    r"^(?P<esn>\d{8})\s+\S+\s+\S+\s+\S+\s+(?P<tsn>\d+)\s+(?P<csn>\d+)\s+(?P<bstd>\d+)\s+"
    r"(?P<status>\S)\s+(?P<reports>\d+)\s+(?P<egtm>-?\d+)\s+(?P<rate>-?\d+)\s+(?P<vib>-?\d+)\s+"
    r"(?P<cycrem>-?\d+)\s+(?P<svdue>\S+)\s+(?P<tail>.*)$"
)


def read_listing(path: str | Path) -> dict[str, ListingRow]:
    """Parse the FLEET STATUS SUMMARY pages of an ``ehm.lis`` listing into golden rows."""
    rows: dict[str, ListingRow] = {}
    in_summary = False
    for line in Path(path).read_text().splitlines():
        if "FLEET STATUS SUMMARY" in line:
            in_summary = True
            continue
        if "ENGINE ALERT REPORT" in line or "WORKSHOP INDUCTION PLAN" in line:
            in_summary = False
        if not in_summary:
            continue
        match = _SUMMARY.match(line)
        if not match:
            continue
        tail = match.group("tail").split()
        alert = tail[0] if len(tail) > 1 else ""
        reason = tail[-1] if tail else "......"
        rows[match.group("esn")] = ListingRow(
            esn=match.group("esn"),
            reports=int(match.group("reports")),
            egtm=int(match.group("egtm")),
            rate=int(match.group("rate")),
            vib=int(match.group("vib")),
            cycrem=int(match.group("cycrem")),
            alert=alert,
            reason=reason,
        )
    return rows
