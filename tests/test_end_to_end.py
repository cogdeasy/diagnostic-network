"""End-to-end: both shipped analytics must clear their own acceptance criteria, on more than one
draw of the fleet, and the CLI must gate on that result."""

from pathlib import Path

import pytest

from dnet.cli import main
from dnet.data import ContinuousConfig, FleetConfig, generate_continuous, generate_fleet
from dnet.pipeline import DiagnosticNetwork
from dnet.spec import FailureModeSpec
from dnet.validation import validate

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"
SEEDS = (7, 21, 99)


def _run(spec: FailureModeSpec, seed: int):
    if spec.strand == "snapshot":
        data, labels = generate_fleet(FleetConfig(seed=seed))
    else:
        data, labels = generate_continuous(ContinuousConfig(seed=seed))
    diagnoses = DiagnosticNetwork(spec).run(data)
    return diagnoses, validate(diagnoses, labels, spec.id, criteria=spec.acceptance)


@pytest.mark.parametrize("spec_name", ["hpt_efficiency_loss", "fmv_stiction"])
@pytest.mark.parametrize("seed", SEEDS)
def test_analytic_meets_its_acceptance_criteria(spec_name: str, seed: int):
    spec = FailureModeSpec.load(SPEC_DIR / f"{spec_name}.yaml")
    _, result = _run(spec, seed)
    assert result.passed, result.failures


def test_drifting_egt_sensor_is_exonerated_rather_than_alerted():
    spec = FailureModeSpec.load(SPEC_DIR / "hpt_efficiency_loss.yaml")
    data, labels = generate_fleet(FleetConfig(seed=7))
    diagnoses = DiagnosticNetwork(spec).run(data)
    drifting = labels[labels["sensor_fault_flight"].notna()]["engine_id"]
    assert len(drifting) > 0
    affected = diagnoses[diagnoses["engine_id"].isin(drifting)]
    assert affected["exonerated"].any()
    assert not affected[affected["flight"] > affected["flight"].max() - 10]["declared"].any()


def test_cli_validate_exits_zero_and_report_writes_html(tmp_path, capsys):
    assert main(["validate", "--spec-dir", str(SPEC_DIR)]) == 0
    assert "PASS" in capsys.readouterr().out
    assert main(["report", "--spec-dir", str(SPEC_DIR), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "hpt_efficiency_loss.html").exists()
    assert (tmp_path / "fmv_stiction_trends.png").exists()
