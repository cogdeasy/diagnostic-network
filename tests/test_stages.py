import numpy as np
import pandas as pd
import pytest

from dnet.data import ContinuousConfig, FleetConfig, generate_continuous, generate_fleet
from dnet.diagnosis import diagnose
from dnet.features import continuous_features, snapshot_features
from dnet.model import PerformanceModel
from dnet.spec import FailureModeSpec
from dnet.symptoms import evaluate_symptoms, membership

SYMPTOM = {
    "name": "rise",
    "feature": "degt_level",
    "direction": "increase",
    "onset": 4.0,
    "saturation": 8.0,
    "persistence": 2,
}


def _spec(**overrides) -> FailureModeSpec:
    raw = {
        "id": "demo",
        "name": "Demo",
        "strand": "snapshot",
        "analytic": "snapshot_performance",
        "parameters": ["egt_c"],
        "symptoms": [SYMPTOM],
        "diagnosis": {"confidence_threshold": 0.5, "min_symptoms": 1},
    }
    return FailureModeSpec.from_dict(raw | overrides)


def test_membership_grades_between_onset_and_saturation():
    graded = membership(pd.Series([0.0, 4.0, 6.0, 8.0, 99.0]), _spec().symptoms[0])
    assert list(graded) == [0.0, 0.0, 0.5, 1.0, 1.0]


@pytest.mark.parametrize(("onset", "saturation"), [(8.0, 4.0), (4.0, 8.0)])
def test_a_falling_symptom_grades_the_same_whichever_way_it_is_written(onset, saturation):
    """`decrease` means severity rises as the feature falls, however the bounds are ordered."""
    symptom = _spec(
        symptoms=[SYMPTOM | {"direction": "decrease", "onset": onset, "saturation": saturation}]
    ).symptoms[0]
    graded = membership(pd.Series([99.0, 8.0, 6.0, 4.0, 0.0]), symptom)
    assert list(graded) == [0.0, 0.0, 0.5, 1.0, 1.0]


def test_symptom_requires_persistence_before_it_counts():
    features = pd.DataFrame(
        {"engine_id": "E1", "flight": range(5), "degt_level": [0.0, 6.0, 0.0, 6.0, 6.0]}
    )
    out = evaluate_symptoms(features, _spec())
    assert list(out["symptom.rise"]) == [0.0, 0.0, 0.0, 0.0, 0.5]


def test_persistence_does_not_carry_across_engines():
    features = pd.DataFrame(
        {
            "engine_id": ["E1", "E1", "E2", "E2"],
            "flight": [0, 1, 0, 1],
            "degt_level": [6.0, 6.0, 6.0, 0.0],
        }
    )
    out = evaluate_symptoms(features, _spec()).sort_values(["engine_id", "flight"])
    assert list(out["symptom.rise"]) == [0.0, 0.5, 0.0, 0.0]


def test_exoneration_blocks_declaration_but_keeps_confidence():
    spec = _spec(
        exonerations=[
            {"name": "sensor", "feature": "decoupling", "direction": "increase", "threshold": 5.0}
        ]
    )
    features = pd.DataFrame(
        {
            "engine_id": "E1",
            "flight": range(3),
            "degt_level": [8.0, 8.0, 8.0],
            "decoupling": [0.0, 0.0, 9.0],
        }
    )
    out = diagnose(evaluate_symptoms(features, spec), spec)
    assert list(out["declared"]) == [False, True, False]
    assert out.loc[2, "confidence"] == pytest.approx(1.0)
    assert out.loc[2, "exonerated_by"] == "sensor"


def test_required_symptom_gates_declaration():
    spec = _spec(
        symptoms=[
            SYMPTOM | {"required": True},
            {
                "name": "other",
                "feature": "dff_level",
                "direction": "increase",
                "onset": 1.0,
                "saturation": 2.0,
            },
        ],
        diagnosis={"confidence_threshold": 0.4, "min_symptoms": 1},
    )
    features = pd.DataFrame(
        {"engine_id": "E1", "flight": [0, 1], "degt_level": [0.0, 0.0], "dff_level": [5.0, 5.0]}
    )
    out = diagnose(evaluate_symptoms(features, spec), spec)
    assert not out["declared"].any()
    assert out["confidence"].max() == pytest.approx(0.5, abs=0.1)


def test_model_residuals_are_centred_for_healthy_engines():
    snapshots, labels = generate_fleet(
        FleetConfig(
            n_engines=10, n_flights=60, faulted_fraction=0.0, sensor_fault_fraction=0.0, seed=3
        )
    )
    features = snapshot_features(PerformanceModel().fit(snapshots).residuals(snapshots))
    # Healthy engines sit on their own baseline, so what is left is benign deterioration, sensor
    # noise and the error in estimating that baseline: small next to the symptom onsets the shipped
    # specs use (4 degC of EGT, 2 pph of fuel flow).
    assert features["degt_level"].abs().median() < 1.0
    assert features["dff_level"].abs().median() < 2.0
    assert features["dn2_level"].abs().max() < 0.1
    assert set(labels["failure_mode"]) == {"none"}


def test_residuals_do_not_require_a_snapshot_column():
    """An extract that numbers no records within a flight is still a valid snapshot extract."""
    snapshots, _ = generate_fleet(FleetConfig(n_engines=4, n_flights=40, seed=3))
    model = PerformanceModel().fit(snapshots)
    residuals = model.residuals(snapshots.drop(columns=["snapshot"]))
    assert "snapshot" not in residuals.columns
    expected = model.residuals(snapshots)["d_egt_c"].to_numpy()
    assert residuals["d_egt_c"].to_numpy() == pytest.approx(expected)


def test_missing_parameter_is_reported_by_the_pipeline():
    from dnet.pipeline import DiagnosticNetwork

    spec = _spec(parameters=["egt_c", "nonexistent_parameter"])
    with pytest.raises(KeyError, match="nonexistent_parameter"):
        DiagnosticNetwork(spec).run(pd.DataFrame({"egt_c": [1.0]}))


def test_continuous_features_separate_oscillating_engines():
    recordings, labels = generate_continuous(ContinuousConfig(n_engines=8, n_flights=6, seed=5))
    features = continuous_features(recordings).merge(labels, on="engine_id")
    faulted = features[
        (features["failure_mode"] == "fmv_stiction")
        & (features["flight"] >= features["onset_flight"])
    ]
    healthy = features[features["failure_mode"] == "none"]
    assert faulted["fuel_osc_amplitude_pph"].min() > healthy["fuel_osc_amplitude_pph"].max()
    assert np.isfinite(features["dominant_frequency_hz"]).all()
