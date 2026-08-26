from pathlib import Path

import pytest

from dnet.spec import FailureModeSpec, SpecError, load_specs

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"


def _minimal() -> dict:
    return {
        "id": "demo",
        "name": "Demo",
        "strand": "snapshot",
        "analytic": "snapshot_performance",
        "parameters": ["egt_c"],
        "symptoms": [
            {
                "name": "a",
                "feature": "degt_level",
                "direction": "increase",
                "onset": 1,
                "saturation": 5,
            },
        ],
        "diagnosis": {"min_symptoms": 1},
    }


def test_shipped_specs_load_and_are_consistent():
    specs = load_specs(SPEC_DIR)
    assert {s.id for s in specs} == {"hpt_efficiency_loss", "fmv_stiction"}
    for spec in specs:
        assert spec.symptoms
        assert spec.diagnosis.min_symptoms <= len(spec.symptoms)
        if spec.diagnosis.severity_feature:
            assert spec.diagnosis.severity_feature in {s.feature for s in spec.symptoms}


def test_unknown_strand_is_rejected():
    raw = _minimal() | {"strand": "streaming"}
    with pytest.raises(SpecError, match="unknown strand"):
        FailureModeSpec.from_dict(raw)


def test_missing_keys_are_reported_together():
    with pytest.raises(SpecError, match="missing required keys"):
        FailureModeSpec.from_dict({"id": "demo", "name": "Demo"})


def test_duplicate_symptom_names_are_rejected():
    raw = _minimal()
    raw["symptoms"] = raw["symptoms"] * 2
    with pytest.raises(SpecError, match="duplicate symptom names"):
        FailureModeSpec.from_dict(raw)


def test_degenerate_grading_band_is_rejected():
    raw = _minimal()
    raw["symptoms"][0]["saturation"] = raw["symptoms"][0]["onset"]
    with pytest.raises(SpecError, match="onset and saturation"):
        FailureModeSpec.from_dict(raw)


def test_acceptance_criteria_default_and_override():
    assert FailureModeSpec.from_dict(_minimal()).acceptance.min_detection_rate == 0.9
    spec = FailureModeSpec.from_dict(_minimal() | {"acceptance": {"min_detection_rate": 0.5}})
    assert spec.acceptance.min_detection_rate == 0.5
