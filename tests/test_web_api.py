"""The console's API: it must expose exactly what the CLI computes, and never a 500 for a spec
an engineer is halfway through editing."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dnet.web import create_app

SPEC_DIR = Path(__file__).parents[1] / "specs"
SPECS = ["hpt_efficiency_loss", "fmv_stiction"]


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(SPEC_DIR))


def spec_yaml(spec_id: str) -> str:
    return (SPEC_DIR / f"{spec_id}.yaml").read_text()


def test_lists_the_specs_with_their_source(client):
    listed = {s["id"]: s for s in client.get("/api/specs").json()}
    assert set(listed) == set(SPECS)
    assert "symptoms:" in listed["hpt_efficiency_loss"]["yaml"]


@pytest.mark.parametrize("spec_id", SPECS)
def test_run_returns_metrics_and_the_gate(client, spec_id):
    body = client.post("/api/run", json={"yaml": spec_yaml(spec_id), "seed": 7}).json()
    assert body["passed"] is True
    assert body["metrics"]["detection_rate"] == 1.0
    assert body["engines"]


@pytest.mark.parametrize("spec_id", SPECS)
def test_distributions_place_thresholds_against_the_data(client, spec_id):
    body = client.post("/api/distributions", json={"yaml": spec_yaml(spec_id), "seed": 7}).json()
    for feature in body["features"]:
        assert len(feature["healthy"]) == len(feature["centres"])
        assert feature["onset"] is not None


@pytest.mark.parametrize("spec_id", SPECS)
def test_engine_detail_carries_every_stage(client, spec_id):
    yaml_text = spec_yaml(spec_id)
    engines = client.post("/api/run", json={"yaml": yaml_text, "seed": 7}).json()["engines"]
    engine_id = engines[0]["engine_id"]
    body = client.post(
        "/api/engine", json={"yaml": yaml_text, "seed": 7, "engine_id": engine_id}
    ).json()
    assert body["parameters"] and body["features"] and body["symptoms"] and body["diagnosis"]


def test_editing_a_threshold_moves_the_metrics(client):
    """Editing the spec in the browser must move the gate, or the console is decorative."""
    strict = client.post(
        "/api/run", json={"yaml": spec_yaml("hpt_efficiency_loss"), "seed": 7}
    ).json()
    tightened = spec_yaml("hpt_efficiency_loss").replace(
        "confidence_threshold: 0.35", "confidence_threshold: 0.95"
    )
    assert tightened != spec_yaml("hpt_efficiency_loss")
    body = client.post("/api/run", json={"yaml": tightened, "seed": 7}).json()
    assert body["metrics"]["detection_rate"] < strict["metrics"]["detection_rate"]
    assert body["passed"] is False
    assert body["failures"]


def test_an_unfinished_spec_is_a_client_error(client):
    assert client.post("/api/run", json={"yaml": "symptoms: ["}).status_code == 400
    assert client.post("/api/run", json={"yaml": "id: x"}).status_code == 400

    # Mid-edit states that parse as YAML but do not fit the spec's shape: a symptom missing its
    # bounds, a key that is not a spec field, and a block left empty.
    yaml_text = spec_yaml("hpt_efficiency_loss")
    half_typed = yaml_text.replace("    onset: 4.0", "    onst: 4.0")
    assert half_typed != yaml_text
    assert client.post("/api/run", json={"yaml": half_typed}).status_code == 400
    empty_symptoms = yaml_text[: yaml_text.index("symptoms:")] + "symptoms:\n"
    assert client.post("/api/run", json={"yaml": empty_symptoms}).status_code == 400


def test_a_spec_naming_something_that_does_not_exist_is_a_client_error(client):
    """Bad analytic and feature names fail only once the pipeline runs; still the engineer's."""
    yaml_text = spec_yaml("hpt_efficiency_loss")
    wrong_analytic = yaml_text.replace("analytic: snapshot_performance", "analytic: nonesuch")
    assert wrong_analytic != yaml_text
    assert client.post("/api/run", json={"yaml": wrong_analytic}).status_code == 400

    wrong_feature = yaml_text.replace("feature: degt_level", "feature: no_such_feature")
    assert wrong_feature != yaml_text
    assert client.post("/api/run", json={"yaml": wrong_feature}).status_code == 400
    engine_body = {"yaml": wrong_feature, "seed": 7, "engine_id": "ESN-70001"}
    assert client.post("/api/engine", json=engine_body).status_code == 400


def test_unknown_engine_is_not_found(client):
    body = {"yaml": spec_yaml("fmv_stiction"), "seed": 7, "engine_id": "ESN-00000"}
    assert client.post("/api/engine", json=body).status_code == 404
