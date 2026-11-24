"""Pruebas unitarias de la API."""
import pytest
from fastapi.testclient import TestClient

from app.api import CONFIG, app

client = TestClient(app)
BASE = [64000.0, 64500.0, 65100.0, 64800.0, 65300.0, 65900.0, 66200.0]


def lags_para(H):
    n = CONFIG[H]["lag"]
    return (BASE * 4)[:n]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_models():
    r = client.get("/models")
    assert r.status_code == 200
    assert sorted(m["horizon"] for m in r.json()) == [7, 14, 21, 28]


@pytest.mark.parametrize("H", [7, 14, 21, 28])
def test_predict_endpoint(H):
    response = client.post("/predict", json={"lags": lags_para(H), "horizon": H})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], list)
    assert len(data["prediction"]) == H
    assert data["horizon"] == H


def test_horizonte_por_defecto():
    response = client.post("/predict", json={"lags": lags_para(7)})
    assert response.status_code == 200
    assert len(response.json()["prediction"]) == 7


def test_invalid_horizon():
    response = client.post("/predict", json={"lags": [1.0] * 7, "horizon": 10})
    assert response.status_code == 422


@pytest.mark.parametrize("H", [7, 28])
def test_numero_de_lags_incorrecto(H):
    response = client.post("/predict", json={"lags": [1.0] * (CONFIG[H]["lag"] + 1), "horizon": H})
    assert response.status_code == 422
    assert "lags" in response.json()["detail"]


def test_lags_no_positivos():
    lags = lags_para(7)
    lags[0] = 0.0
    response = client.post("/predict", json={"lags": lags, "horizon": 7})
    assert response.status_code == 422


def test_lags_vacios():
    response = client.post("/predict", json={"lags": [], "horizon": 7})
    assert response.status_code == 422
