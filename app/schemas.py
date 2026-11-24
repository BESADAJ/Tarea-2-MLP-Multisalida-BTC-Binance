"""Modelos Pydantic de entrada y salida de la API."""
from typing import List, Literal

from pydantic import BaseModel, Field


class TimeSeriesData(BaseModel):
    lags: List[float] = Field(
        ..., min_length=1,
        description="Últimos cierres diarios de BTC/USDT en USD, del más antiguo al más reciente. "
                    "La cantidad depende del horizonte (ver GET /models).")
    horizon: Literal[7, 14, 21, 28] = Field(7, description="Horizonte de predicción en días.")


class Prediction(BaseModel):
    horizon: int
    n_lags: int
    prediction: List[float]


class ModelInfo(BaseModel):
    horizon: int
    n_lags: int
    arquitectura: List[int]
    dropout_mask: List[bool]
    estrategia: str
