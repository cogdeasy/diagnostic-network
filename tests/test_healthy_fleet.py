"""A fleet with nothing wrong with it must produce no diagnoses at all."""

from pathlib import Path

from dnet.data import FleetConfig, generate_fleet
from dnet.pipeline import DiagnosticNetwork
from dnet.spec import FailureModeSpec

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"


def test_no_alerts_on_a_fault_free_fleet():
    spec = FailureModeSpec.load(SPEC_DIR / "hpt_efficiency_loss.yaml")
    for seed in (1, 2, 3):
        snapshots, _ = generate_fleet(
            FleetConfig(
                n_engines=12,
                n_flights=120,
                faulted_fraction=0.0,
                sensor_fault_fraction=0.0,
                seed=seed,
            )
        )
        diagnoses = DiagnosticNetwork(spec).run(snapshots)
        assert not diagnoses["declared"].any(), diagnoses[diagnoses["declared"]].head()
