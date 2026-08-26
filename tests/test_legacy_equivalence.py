"""The migrated analytic must agree with the system it replaces, engine by engine.

Fixtures are the sample data sets of EHM/MRO release 4.2C and two listings produced by the
incumbent C program itself (``EHMDATA=data ./ehm -b -d <date> -o ehm.lis``). Two run dates are
used because the shop visit rules are the only date-sensitive part of the sweep.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dnet.cli import main
from dnet.legacy import (
    LegacySpec,
    compare,
    evaluate_fleet,
    read_fleet,
    read_flights,
    read_listing,
)
from dnet.legacy.dates import day_diff, day_number
from dnet.legacy.rules import LegacySpecError

FIXTURES = Path(__file__).parent / "fixtures" / "legacy"
SPEC_PATH = Path(__file__).parents[1] / "specs" / "legacy" / "ehm_fleet_alerting.yaml"
LISTINGS = {"960209": "ehm_960209.lis", "970115": "ehm_970115.lis"}


@pytest.fixture(scope="module")
def fleet():
    fleet = read_fleet(FIXTURES / "fleet.dat")
    read_flights(FIXTURES / "flights.dat", fleet)
    return fleet


@pytest.fixture(scope="module")
def spec():
    return LegacySpec.load(SPEC_PATH)


def test_card_images_load(fleet):
    assert len(fleet) == 48
    assert sum(len(e.reports) for e in fleet.values()) == 342
    engine = fleet["00072101"]
    assert (engine.etype, engine.oper, engine.csn, engine.status) == ("TR900", "AFR", 18759, "R")


@pytest.mark.parametrize("run_date", sorted(LISTINGS))
def test_matches_the_incumbent_listing(fleet, spec, run_date):
    listing = read_listing(FIXTURES / LISTINGS[run_date])
    report = compare(evaluate_fleet(fleet, spec, run_date), listing)
    assert report.engines == 48
    assert report.equivalent, report.summary()


def test_untrended_engines_report_no_margin(fleet, spec):
    sweep = evaluate_fleet(fleet, spec, "960209").set_index("esn")
    untrended = sweep[sweep["reports"] == 0]
    assert not untrended.empty
    assert (untrended["egtm"] == -1).all()
    assert (untrended["rate"] == 0).all()


def test_unserviceable_engines_are_aircraft_on_ground(fleet, spec):
    sweep = evaluate_fleet(fleet, spec, "960209").set_index("esn")
    for esn, engine in fleet.items():
        if engine.status == "U":
            assert sweep.loc[esn, "alert"] == "AOG"


def test_legacy_date_arithmetic_matches_the_c_routines():
    # dtoday() counts from 01-JAN-1900 and treats 1900 as a common year.
    assert day_number("000101") == 1
    assert day_number("010101") == 366
    assert day_diff("960209", "960309") == 29
    assert day_diff("960209", "951109") == -92
    assert day_diff("960209", "9602") == 0


def test_malformed_specs_are_rejected():
    with pytest.raises(LegacySpecError):
        LegacySpec.from_dict({"id": "x", "name": "x"})
    with pytest.raises(LegacySpecError):
        LegacySpec.from_dict(
            {
                "id": "x",
                "name": "x",
                "trend": {},
                "limits": {},
                "reasons": [],
                "rules": [{"name": "r", "quantity": "egtm", "op": "??", "limit": 1,
                           "level": "ACT", "escalation": "assign"}],
            }
        )


def test_cli_legacy_verify_exits_zero_on_equivalence(capsys):
    code = main(
        [
            "legacy-verify",
            "--legacy-spec", str(SPEC_PATH),
            "--fleet", str(FIXTURES / "fleet.dat"),
            "--flights", str(FIXTURES / "flights.dat"),
            "--listing", str(FIXTURES / "ehm_960209.lis"),
            "--run-date", "960209",
        ]
    )
    assert code == 0
    assert "EQUIVALENT: 48/48" in capsys.readouterr().out


def test_cli_legacy_verify_flags_a_changed_limit(tmp_path, capsys):
    """Move one limit and the harness must fail: this is the regression gate for a migration."""
    text = SPEC_PATH.read_text().replace("egtm_watch_c: 30", "egtm_watch_c: 45")
    changed = tmp_path / "changed.yaml"
    changed.write_text(text)
    code = main(
        [
            "legacy-verify",
            "--legacy-spec", str(changed),
            "--fleet", str(FIXTURES / "fleet.dat"),
            "--flights", str(FIXTURES / "flights.dat"),
            "--listing", str(FIXTURES / "ehm_960209.lis"),
            "--run-date", "960209",
        ]
    )
    assert code == 1
    assert "DIFFERENCES FOUND" in capsys.readouterr().out
