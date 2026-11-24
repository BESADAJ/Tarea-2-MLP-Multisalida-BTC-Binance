"""Validación de los modelos desplegados en app/."""
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import tensorflow as tf

APP = Path(__file__).resolve().parents[1] / "app"
HORIZONS = [7, 14, 21, 28]
CONFIG = {int(h): c for h, c in json.loads((APP / "model_config.json").read_text()).items()}


@pytest.fixture(scope="module", params=HORIZONS)
def modelo(request):
    H = request.param
    return H, tf.keras.models.load_model(APP / f"model_h{H}.keras"), joblib.load(APP / f"scalers_h{H}.joblib")


def test_model_prediction_shape(modelo):
    H, model, _ = modelo
    n_lags = model.input_shape[1]
    y_pred = model.predict(np.random.rand(5, n_lags), verbose=0)
    assert y_pred.shape == (5, H)


def test_prediction_values(modelo):
    H, model, _ = modelo
    y_pred = model.predict(np.random.rand(1, model.input_shape[1]), verbose=0)[0]
    assert len(y_pred) == H
    assert all(isinstance(v, (float, np.floating)) for v in y_pred)
    assert np.all(np.isfinite(y_pred))


def test_config_coherente(modelo):
    """El tamaño de entrada del modelo, el scaler y la configuración coinciden."""
    H, model, sc = modelo
    assert model.input_shape[1] == sc["x"].n_features_in_ == CONFIG[H]["lag"]
    assert sc["y"].n_features_in_ == H


def test_representacion(modelo):
    _, _, sc = modelo
    assert sc["representacion"] == "log_ratio_ultimo_cierre"


def test_serie_plana_predice_cerca(modelo):
    """Con una serie plana de 70.000 USD el pronóstico debe quedar cerca de ese nivel (±25 %)."""
    H, model, sc = modelo
    x = np.full((1, CONFIG[H]["lag"]), 70_000.0)
    rel = np.log(x / x[:, -1:])
    pred = x[:, -1:] * np.exp(sc["y"].inverse_transform(model.predict(sc["x"].transform(rel), verbose=0)))
    assert np.all((pred > 52_500) & (pred < 87_500))


def test_invariancia_de_escala(modelo):
    """En representación relativa, multiplicar todos los lags por k multiplica el pronóstico por k."""
    H, model, sc = modelo
    rng = np.random.default_rng(0)
    x = 60_000 * np.exp(np.cumsum(rng.normal(0, 0.02, (1, CONFIG[H]["lag"])), axis=1))

    def pronostico(v):
        rel = np.log(v / v[:, -1:])
        return v[:, -1:] * np.exp(sc["y"].inverse_transform(model.predict(sc["x"].transform(rel), verbose=0)))
    np.testing.assert_allclose(pronostico(2 * x), 2 * pronostico(x), rtol=1e-5)
