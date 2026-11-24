"""Funciones comunes del proyecto: datos, particiones temporales, modelo MLP y métricas.

Todo el proyecto importa de aquí para que los notebooks, los scripts largos y la API
usen exactamente las mismas definiciones.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data" / "dataset.csv"
RESULTS = Path(os.environ.get("TSMLP_RESULTS", RAIZ / "results"))
FIGS = RAIZ / "notebooks" / "figs"
APP = RAIZ / "app"
# Salidas pesadas o intermedias (registros de la búsqueda, predicciones por fold):
# van a D: porque el disco C: está casi lleno. Se puede cambiar con TSMLP_RUNS.
RUNS = Path(os.environ.get("TSMLP_RUNS", r"D:\tarea2_runs"))

LAGS = [7, 14, 21, 28]
HORIZONS = [7, 14, 21, 28]
N_STEPS_JUMP = 1
HOLDOUT_FRAC = 0.10
K_BLOQUES = 5           # folds efectivos por estrategia (ver agrupar_folds)
STRATEGIES = ["groupKFold", "forwardChaining", "kFold"]
SEED = 42


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def cargar_serie() -> pd.DataFrame:
    """Precio de cierre diario de BTCUSDT (UTC) con su fecha."""
    df = pd.read_csv(DATA, parse_dates=["date"])
    return df[["date", "close"]].reset_index(drop=True)


def corte_holdout(n: int, holdout_frac: float = HOLDOUT_FRAC) -> int:
    """Índice del primer día del hold-out: últimos 10 % de la serie, nunca menos de 2H."""
    n_hold = max(int(n * holdout_frac), 2 * max(HORIZONS))
    return n - n_hold


# ---------------------------------------------------------------------------
# Particiones con tsxv
# ---------------------------------------------------------------------------
def _funcion_tsxv(strategy: str):
    from tsxv.splitTrainVal import (split_train_val_forwardChaining,
                                    split_train_val_groupKFold,
                                    split_train_val_kFold)
    return {"groupKFold": split_train_val_groupKFold,
            "forwardChaining": split_train_val_forwardChaining,
            "kFold": split_train_val_kFold}[strategy]


def tsxv_inicios(strategy: str, n: int, lag: int, horizon: int, jump: int = N_STEPS_JUMP):
    """Ejecuta tsxv sobre los índices 0..n-1 y devuelve, por fold, los inicios de ventana.

    Se pasa a tsxv la serie de índices (en lugar de los precios) para recuperar qué
    ventana es cada muestra: una ventana que empieza en s usa como entrada los días
    [s, s+lag) y como objetivo los días [s+lag, s+lag+horizon). La partición es
    exactamente la que produce tsxv; solo cambia lo que se guarda.

    tsxv recibe los argumentos en orden (sequence, numInputs, numOutputs, numJumps).
    """
    fn = _funcion_tsxv(strategy)
    idx = np.arange(n, dtype=np.int32)
    X, y, Xcv, ycv = fn(idx, lag, horizon, jump)
    folds = []
    for f in range(len(X)):
        tr = X[f][:, 0].astype(int)
        va = Xcv[f][:, 0].astype(int)
        # comprobación: los objetivos empiezan justo después de la entrada
        assert np.all(y[f][:, 0] == X[f][:, -1] + 1)
        assert np.all(ycv[f][:, 0] == Xcv[f][:, -1] + 1)
        folds.append((tr, va))
    return folds


def agrupar_folds(strategy: str, folds, k: int = K_BLOQUES):
    """Lleva la salida de tsxv a k folds evaluables.

    - groupKFold: tsxv ya devuelve 5 folds; se usan tal cual.
    - forwardChaining: tsxv devuelve un fold por ventana (train = todas las ventanas
      anteriores, validación = una sola ventana siguiente). Se agrupan los folds en
      k+1 tramos consecutivos; el fold g entrena con el train de tsxv del primer fold
      del tramo g+1 y valida con todas las ventanas de validación de ese tramo
      (ventana de entrenamiento expansiva, validación siempre en el futuro).
    - kFold: tsxv devuelve un fold por ventana (deja una ventana fuera y entrena con
      todas las demás, antes y después). Se agrupan en k tramos contiguos; el fold g
      valida con las ventanas del tramo g y entrena con las ventanas que tsxv deja en
      entrenamiento para todos los folds del tramo.
    """
    if strategy == "groupKFold":
        return [(tr, va) for tr, va in folds]
    nf = len(folds)
    if strategy == "forwardChaining":
        cortes = np.linspace(0, nf, k + 2).astype(int)
        out = []
        for g in range(1, k + 1):
            a, b = cortes[g], cortes[g + 1]
            tr = folds[a][0]
            va = np.concatenate([folds[j][1] for j in range(a, b)])
            out.append((tr, va))
        return out
    if strategy == "kFold":
        cortes = np.linspace(0, nf, k + 1).astype(int)
        out = []
        for g in range(k):
            a, b = cortes[g], cortes[g + 1]
            va = np.concatenate([folds[j][1] for j in range(a, b)])
            comun = set(folds[a][0].tolist())
            for j in range(a + 1, b):
                comun &= set(folds[j][0].tolist())
            tr = np.array(sorted(comun - set(va.tolist())), dtype=int)
            out.append((tr, va))
        return out
    raise ValueError(strategy)


@lru_cache(maxsize=None)
def particion(strategy: str, n: int, lag: int, horizon: int):
    """k folds (inicios de ventana de train y validación) para una estrategia; cacheado en D:."""
    ruta = RUNS / "splits" / f"{strategy}_n{n}_lag{lag}_h{horizon}.json"
    if ruta.exists():
        d = json.loads(ruta.read_text())
        return [(np.array(tr), np.array(va)) for tr, va in d]
    folds = agrupar_folds(strategy, tsxv_inicios(strategy, n, lag, horizon))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps([[tr.tolist(), va.tolist()] for tr, va in folds]))
    return folds


def ventanas(serie: np.ndarray, inicios: np.ndarray, lag: int, horizon: int):
    """Matrices X (n, lag) e y (n, horizon) para los inicios dados."""
    inicios = np.asarray(inicios, dtype=int)
    X = np.stack([serie[s:s + lag] for s in inicios])
    Y = np.stack([serie[s + lag:s + lag + horizon] for s in inicios])
    return X, Y


def inicios_holdout(n_total: int, corte: int, lag: int, horizon: int) -> np.ndarray:
    """Ventanas cuyo objetivo cae completo en el hold-out.

    La entrada puede tomar días anteriores al corte: son observaciones pasadas que ya
    se conocen al momento de predecir; no se usan para ajustar nada.
    """
    primero = corte - lag
    ultimo = n_total - lag - horizon
    return np.arange(primero, ultimo + 1)


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def configurar_tf(hilos: int | None = None):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    if hilos:
        tf.config.threading.set_intra_op_parallelism_threads(hilos)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    return tf


def construir_modelo(arquitectura, dropout_mask, input_dim, n_outputs, dropout_rate=0.5):
    import tensorflow as tf
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units, drop in zip(arquitectura, dropout_mask):
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        if drop:
            model.add(tf.keras.layers.Dropout(dropout_rate))
    model.add(tf.keras.layers.Dense(n_outputs))
    # steps_per_execution agrupa 80 pasos por llamada de Keras: los mismos pesos y
    # curvas que con 1 (comprobado), pero ~35 % menos de tiempo por el costo fijo.
    model.compile(optimizer="adam", loss="mse",
                  metrics=[tf.keras.metrics.RootMeanSquaredError()],
                  steps_per_execution=80)
    return model


REPRESENTACION = "log_ratio_ultimo_cierre"


def a_relativo(X, Y=None):
    """Expresa cada ventana relativa a su último cierre observado: log(P / P_ultimo).

    La entrada pasa a ser el camino de log-retornos acumulados hasta el último día
    (la última columna siempre vale 0) y el objetivo, el log-retorno acumulado de cada
    día futuro respecto a ese último cierre. Así la red no depende del nivel del precio,
    que en BTC cambia de 3.000 a 125.000 USD y deja la validación fuera del rango del train.
    """
    base = X[:, -1:]
    Xr = np.log(X / base)
    return Xr if Y is None else (Xr, np.log(Y / base))


def desde_relativo(X, Yr):
    """Reconstruye precios a partir de la salida relativa: P_ultimo · exp(y)."""
    return X[:, -1:] * np.exp(Yr)


def escalar(Xtr, Ytr, *otros):
    """Transforma a representación relativa y ajusta los StandardScaler solo con train.

    Recibe precios (X, Y) y devuelve sx, sy y las matrices relativas estandarizadas, en el
    mismo orden: [Xtr, Ytr, X1, Y1, ...].
    """
    from sklearn.preprocessing import StandardScaler
    xr, yr = a_relativo(Xtr, Ytr)
    sx = StandardScaler().fit(xr)
    sy = StandardScaler().fit(yr)
    salida = [sx.transform(xr), sy.transform(yr)]
    for X, Y in otros:
        a, b = a_relativo(X, Y)
        salida += [sx.transform(a), sy.transform(b)]
    return sx, sy, salida


def a_precio(sy, X, pred_estandarizada):
    """Lleva la salida de la red (relativa y estandarizada) a precios en USD."""
    return desde_relativo(X, sy.inverse_transform(pred_estandarizada))


def ingenuo(X, horizon):
    """Pronóstico ingenuo (caminata aleatoria): repetir el último cierre H días."""
    return np.repeat(X[:, -1:], horizon, axis=1)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def metricas_por_paso(y_real: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """MAPE (%), MAE, RMSE y MSE por paso de horizonte h = 1..H."""
    err = y_real - y_pred
    mse = np.mean(err ** 2, axis=0)
    return pd.DataFrame({
        "h": np.arange(1, y_real.shape[1] + 1),
        "MAPE": 100 * np.mean(np.abs(err / y_real), axis=0),
        "MAE": np.mean(np.abs(err), axis=0),
        "RMSE": np.sqrt(mse),
        "MSE": mse,
    })


def resumen_metricas(y_real, y_pred) -> dict:
    """Promedio sobre los pasos del horizonte (RMSE = promedio de los RMSE por paso)."""
    m = metricas_por_paso(y_real, y_pred)
    return {c: float(m[c].mean()) for c in ["MAPE", "MAE", "RMSE", "MSE"]}


def bds_pvalue(resid: np.ndarray, max_dim: int = 2) -> float:
    """p-valor del test BDS (dimensión 2) sobre los residuos; H0: residuos iid."""
    from statsmodels.tsa.stattools import bds
    resid = np.asarray(resid, dtype=float)
    if len(resid) < 30 or np.std(resid) == 0:
        return float("nan")
    _, p = bds(resid, max_dim=max_dim)
    return float(np.atleast_1d(p)[0])
