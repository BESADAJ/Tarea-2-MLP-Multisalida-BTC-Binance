"""API de inferencia: predicción multistep del cierre diario de BTC/USDT.

Para cada horizonte H en {7, 14, 21, 28} se carga el MLP con la mejor arquitectura
encontrada y el tamaño de ventana (lags) que mejor validó para ese horizonte, junto con
sus scalers ajustados solo con datos de entrenamiento.

Ejecutar:
    uvicorn app.api:app --host 0.0.0.0 --port 8000
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

from app.schemas import ModelInfo, Prediction, TimeSeriesData  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
VALID_HORIZONS = (7, 14, 21, 28)

CONFIG = {int(h): c for h, c in
          json.loads((APP_DIR / "model_config.json").read_text(encoding="utf-8")).items()}
models = {H: tf.keras.models.load_model(APP_DIR / f"model_h{H}.keras") for H in VALID_HORIZONS}
scalers = {H: joblib.load(APP_DIR / f"scalers_h{H}.joblib") for H in VALID_HORIZONS}

app = FastAPI(
    title="BTC/USDT MLP forecaster",
    description="Predicción multistep (7, 14, 21 o 28 días) del cierre diario de BTC/USDT "
                "a partir de sus cierres anteriores, con un MLP multisalida.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "horizons": list(VALID_HORIZONS)}


@app.get("/models", response_model=list[ModelInfo])
def list_models():
    return [ModelInfo(horizon=H, n_lags=CONFIG[H]["lag"],
                      arquitectura=CONFIG[H]["arquitectura"],
                      dropout_mask=CONFIG[H]["dropout_mask"],
                      estrategia=CONFIG[H]["estrategia"]) for H in VALID_HORIZONS]


@app.post("/predict", response_model=Prediction)
def predict(data: TimeSeriesData):
    H = data.horizon
    scaler_x, scaler_y = scalers[H]["x"], scalers[H]["y"]
    features = np.asarray(data.lags, dtype=float).reshape(1, -1)
    if features.shape[1] != scaler_x.n_features_in_:
        raise HTTPException(
            status_code=422,
            detail=f"Para horizon={H} se esperaban {scaler_x.n_features_in_} lags, "
                   f"se recibieron {features.shape[1]}.")
    if not np.all(np.isfinite(features)):
        raise HTTPException(status_code=422, detail="Los lags deben ser números finitos.")
    if np.any(features <= 0):
        raise HTTPException(status_code=422, detail="Los lags deben ser precios positivos.")
    # Misma representación que en el entrenamiento: log(P / P_ultimo), luego StandardScaler.
    base = features[:, -1:]
    pred_scaled = models[H].predict(scaler_x.transform(np.log(features / base)), verbose=0)
    prediction = (base * np.exp(scaler_y.inverse_transform(pred_scaled)))[0]
    return Prediction(horizon=H, n_lags=features.shape[1],
                      prediction=[float(v) for v in prediction])
