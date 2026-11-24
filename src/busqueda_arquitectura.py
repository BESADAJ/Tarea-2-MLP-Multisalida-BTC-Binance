"""Búsqueda en malla de la arquitectura MLP (capas, neuronas y dropout por capa).

Sigue la metodología de architectures_dropout.ipynb: neuronas {32, 64, 128, 256},
de 1 a 3 capas ocultas (todas las combinaciones con repetición), las 2^n máscaras de
dropout (tasa 0.5), 30 épocas, batch 32, sin shuffle, salida multisalida de tamaño H.

Partición de la búsqueda: estrategia principal Forward Chaining (tsxv), último fold
(train = todo lo anterior, validación = último tramo de la serie de CV). El hold-out
no participa: solo se reporta su RMSE como evidencia.

Es reanudable: cada candidato se agrega a un JSONL en D:; al relanzar se saltan los
que ya están. Al completar una configuración se escribe
results/architecture_search_lag{L}_h{H}.csv.

Representación: cada ventana relativa a su último cierre, log(P / P_ultimo), con
StandardScaler ajustado solo con train (ver tsmlp.escalar). Criterio de selección:
gap_ratio_norm < 0.15 y menor best_val_rmse (ver leer_log).

Uso:
    python src/busqueda_arquitectura.py --configs 7x7 7x14 --hilos 2
    python src/busqueda_arquitectura.py --todas --worker 0 --n-workers 4
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tsmlp as T  # noqa: E402

NEURONAS = [32, 64, 128, 256]
MAX_CAPAS = 3
EPOCHS = 30
BATCH = 32
ESTRATEGIA_BUSQUEDA = "forwardChaining"
GAP_RATIO_MAX = 0.15


def arquitecturas():
    for n in range(1, MAX_CAPAS + 1):
        yield from itertools.product(NEURONAS, repeat=n)


def mascaras(n):
    for m in range(2 ** n):
        yield tuple(bool((m >> i) & 1) for i in range(n))


def candidatos():
    return [(a, d) for a in arquitecturas() for d in mascaras(len(a))]


def datos_busqueda(lag, horizon):
    serie = T.cargar_serie()["close"].to_numpy()
    corte = T.corte_holdout(len(serie))
    folds = T.particion(ESTRATEGIA_BUSQUEDA, corte, lag, horizon)
    tr, va = folds[-1]
    ho = T.inicios_holdout(len(serie), corte, lag, horizon)
    Xtr, Ytr = T.ventanas(serie, tr, lag, horizon)
    Xva, Yva = T.ventanas(serie, va, lag, horizon)
    Xho, Yho = T.ventanas(serie, ho, lag, horizon)
    _, sy, (Xtr, Ytr, Xva, Yva, Xho, Yho) = T.escalar(Xtr, Ytr, (Xva, Yva), (Xho, Yho))
    # RMSE del pronóstico ingenuo (log-retorno 0 = repetir el último cierre) en las
    # mismas unidades estandarizadas que reporta Keras: sirve para normalizar el gap.
    cero = sy.transform(np.zeros((1, horizon)))
    naive = {k: float(np.sqrt(np.mean((Y - cero) ** 2)))
             for k, Y in (("naive_train_rmse", Ytr), ("naive_val_rmse", Yva), ("naive_holdout_rmse", Yho))}
    return Xtr, Ytr, Xva, Yva, Xho, Yho, naive


def correr_config(lag, horizon, tf):
    log = T.RUNS / "search" / f"lag{lag}_h{horizon}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    hechos = set()
    if log.exists():
        for linea in log.read_text().splitlines():
            r = json.loads(linea)
            hechos.add((tuple(r["arquitectura"]), tuple(r["dropout_mask"])))
    todos = candidatos()
    pendientes = [c for c in todos if c not in hechos]
    print(f"[lag={lag} H={horizon}] {len(hechos)} hechos, {len(pendientes)} pendientes", flush=True)
    if pendientes:
        Xtr, Ytr, Xva, Yva, Xho, Yho, naive = datos_busqueda(lag, horizon)
        with log.open("a") as fh:
            for i, (arch, dmask) in enumerate(pendientes, 1):
                t0 = time.time()
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(T.SEED)
                model = T.construir_modelo(arch, dmask, lag, horizon)
                h = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=EPOCHS,
                              batch_size=BATCH, shuffle=False, verbose=0)
                tr_c = [float(v) for v in h.history["root_mean_squared_error"]]
                va_c = [float(v) for v in h.history["val_root_mean_squared_error"]]
                pred = model.predict(Xho, verbose=0, batch_size=1024)
                ho_rmse = float(np.sqrt(np.mean((Yho - pred) ** 2)))
                best = float(np.min(va_c))
                rec = {"lag": lag, "horizon": horizon, "arquitectura": list(arch),
                       "dropout_mask": list(dmask), "best_val_rmse": best,
                       "best_epoch": int(np.argmin(va_c)) + 1,
                       "last_train_rmse": tr_c[-1], "last_val_rmse": va_c[-1],
                       "gap": abs(tr_c[-1] - best), "holdout_rmse": ho_rmse,
                       **naive, "train_curve": tr_c, "val_curve": va_c,
                       "segundos": round(time.time() - t0, 2)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if i % 25 == 0 or i == len(pendientes):
                    print(f"  [lag={lag} H={horizon}] {len(hechos) + i}/{len(todos)} "
                          f"({rec['segundos']} s el último)", flush=True)
    escribir_csv(lag, horizon)


def leer_log(lag, horizon) -> pd.DataFrame:
    log = T.RUNS / "search" / f"lag{lag}_h{horizon}.jsonl"
    df = pd.DataFrame([json.loads(x) for x in log.read_text().splitlines()])
    df["arquitectura"] = df["arquitectura"].map(tuple)
    df["dropout_mask"] = df["dropout_mask"].map(tuple)
    df = df.drop_duplicates(["arquitectura", "dropout_mask"], keep="last")
    # gap_ratio literal del enunciado: |last_train - best_val| / best_val
    df["gap_ratio"] = df["gap"] / df["best_val_rmse"]
    # gap_ratio normalizado (criterio de selección): cada RMSE se divide por el del
    # pronóstico ingenuo en su propio conjunto, para que la diferencia de volatilidad
    # entre el periodo de train y el de validación no se confunda con sobreajuste.
    df["skill_train"] = df["last_train_rmse"] / df["naive_train_rmse"]
    df["skill_val"] = df["best_val_rmse"] / df["naive_val_rmse"]
    df["skill_holdout"] = df["holdout_rmse"] / df["naive_holdout_rmse"]
    df["gap_ratio_norm"] = (df["skill_train"] - df["skill_val"]).abs() / df["skill_val"]
    df["n_capas"] = df["arquitectura"].map(len)
    return df.reset_index(drop=True)


def escribir_csv(lag, horizon):
    df = leer_log(lag, horizon)
    if len(df) < len(candidatos()):
        return
    out = T.RESULTS / f"architecture_search_lag{lag}_h{horizon}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["train_curve", "val_curve"]).sort_values("best_val_rmse").to_csv(out, index=False)
    print(f"  -> {out.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=[], help="p. ej. 7x7 14x28 (lag x H)")
    ap.add_argument("--todas", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--hilos", type=int, default=2)
    a = ap.parse_args()
    if a.todas:
        configs = [(L, H) for L in T.LAGS for H in T.HORIZONS]
        configs = configs[a.worker::a.n_workers]
    else:
        configs = [tuple(int(v) for v in c.split("x")) for c in a.configs]
    tf = T.configurar_tf(a.hilos)
    for L, H in configs:
        correr_config(L, H, tf)


if __name__ == "__main__":
    main()
