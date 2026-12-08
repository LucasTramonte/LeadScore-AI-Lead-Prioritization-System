import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.slow


def test_training_pipeline_saves_a_complete_model(trained_model):
    model_dir = Path(trained_model["model_path"])
    assert (model_dir / "pipeline.joblib").exists()
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    best = metadata["model_comparison"][metadata["best_model_type"]]
    assert {"test_auc", "cv_mean", "cv_std", "overfitting_gap"} <= set(best)
    thresholds = metadata["optimal_thresholds"]
    assert 0 < thresholds["medium"] < thresholds["high"] < 1


@pytest.fixture(scope="module")
def client(trained_model):
    from src.api.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_a_model(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["models_available"] >= 1


def test_score_single_lead(client, valid_lead):
    response = client.post("/score/lead", json=valid_lead)
    assert response.status_code == 200
    body = response.json()
    assert body["priority"] in {"High", "Medium", "Low"}
    assert 0 <= body["conversion_probability"] <= 1


def test_score_batch(client, valid_lead):
    response = client.post("/score/batch", json={"leads": [valid_lead, valid_lead]})
    assert response.status_code == 200
    assert response.json()["summary"]["total_leads"] == 2


@pytest.mark.parametrize(
    "field, value",
    [("segmento", "Not a segment"), ("emails_abertos", -1), ("exporta", 3), ("faturamento_anual_milhoes", 5000)],
)
def test_invalid_input_is_rejected(client, valid_lead, field, value):
    assert client.post("/score/lead", json={**valid_lead, field: value}).status_code == 422


def test_unknown_model_returns_404(client, valid_lead):
    assert client.post("/score/lead?model_name=does_not_exist", json=valid_lead).status_code == 404


def test_api_key_is_enforced_when_configured(client, valid_lead, monkeypatch):
    monkeypatch.setenv("LEADSCORE_API_KEY", "secret")
    assert client.post("/score/lead", json=valid_lead).status_code == 401
    assert client.post("/score/lead", json=valid_lead, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200       # health stays open
