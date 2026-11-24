"""Entrenamiento fold a fold, modelo final y exportación para la API.

1. Selecciona la mejor arquitectura por (lag, H) desde la búsqueda
   (gap_ratio_norm < 0.15 y menor best_val_rmse).
2. Entrena el MLP Keras con esa arquitectura en los 5 folds de cada estrategia
   (groupKFold, forwardChaining, kFold) y, como línea base, un MLPRegressor de
   scikit-learn con (64, 32), y el pronóstico ingenuo (repetir el último cierre) como
   referencia. Guarda predicciones de train y validación por fold.
3. Modelo final por (lag, H): reentrena con toda la serie previa al hold-out y
   evalúa una sola vez en el hold-out.
4. Exporta a app/ el modelo final del mejor lag de cada horizonte.

Uso:
    python src/entrenamiento.py --etapa folds
    python src/entrenamiento.py --etapa final
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tsmlp as T  # noqa: E402
from busqueda_arquitectura import BATCH, EPOCHS, GAP_RATIO_MAX, leer_log  # noqa: E402

PREDS = T.RUNS / "preds"
ESTRATEGIA_FINAL = "forwardChaining"  # ver justificación en el notebook 3


def mejor_arquitectura(lag, horizon) -> dict:
    df = leer_log(lag, horizon)
    cand = df[df["gap_ratio_norm"] < GAP_RATIO_MAX].sort_values("best_val_rmse")
    relajado = cand.empty
    if relajado:  # ningún candidato balanceado: el de menor gap_ratio_norm
        cand = df.sort_values("gap_ratio_norm")
    b = cand.iloc[0]
    return {"lag": lag, "horizon": horizon, "arquitectura": tuple(b["arquitectura"]),
            "dropout_mask": tuple(b["dropout_mask"]), "best_val_rmse": b["best_val_rmse"],
            "gap_ratio": b["gap_ratio"], "gap_ratio_norm": b["gap_ratio_norm"],
            "skill_val": b["skill_val"], "holdout_rmse": b["holdout_rmse"],
            "skill_holdout": b["skill_holdout"],
            "n_balanceados": int((df["gap_ratio_norm"] < GAP_RATIO_MAX).sum()),
            "criterio_relajado": relajado}


CONFIGS = [(L, H) for L in T.LAGS for H in T.HORIZONS]


def tabla_mejores(guardar: bool = True) -> pd.DataFrame:
    df = pd.DataFrame([mejor_arquitectura(L, H) for L, H in CONFIGS])
    if guardar and len(df) == 16:
        out = df.copy()
        out["arquitectura"] = out["arquitectura"].map(str)
        out["dropout_mask"] = out["dropout_mask"].map(str)
        out.to_csv(T.RESULTS / "best_architectures.csv", index=False)
    return df


def ajustar_keras(tf, arch, dmask, Xtr, Ytr, lag, horizon, Xva=None, Yva=None):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(T.SEED)
    model = T.construir_modelo(arch, dmask, lag, horizon)
    val = (Xva, Yva) if Xva is not None else None
    h = model.fit(Xtr, Ytr, validation_data=val, epochs=EPOCHS, batch_size=BATCH,
                  shuffle=False, verbose=0)
    return model, h.history


def filas_metricas(base, y_real, y_pred, resid_h1):
    resumen = {**base, **T.resumen_metricas(y_real, y_pred),
               "BDS_pvalue_h1": T.bds_pvalue(resid_h1)}
    pasos = T.metricas_por_paso(y_real, y_pred)
    for k, v in base.items():
        pasos[k] = v
    return resumen, pasos


def etapa_folds(tf):
    from sklearn.neural_network import MLPRegressor
    serie = T.cargar_serie()["close"].to_numpy()
    corte = T.corte_holdout(len(serie))
    mejores = tabla_mejores()
    resumen, pasos, curvas = [], [], []
    PREDS.mkdir(parents=True, exist_ok=True)
    for _, m in mejores.iterrows():
        L, H = int(m["lag"]), int(m["horizon"])
        for s in T.STRATEGIES:
            folds = T.particion(s, corte, L, H)
            for f, (tr, va) in enumerate(folds):
                t0 = time.time()
                Xtr, Ytr = T.ventanas(serie, tr, L, H)
                Xva, Yva = T.ventanas(serie, va, L, H)
                sx, sy, (xtr, ytr, xva, yva) = T.escalar(Xtr, Ytr, (Xva, Yva))
                model, hist = ajustar_keras(tf, m["arquitectura"], m["dropout_mask"],
                                            xtr, ytr, L, H, xva, yva)
                p_tr = T.a_precio(sy, Xtr, model.predict(xtr, verbose=0, batch_size=1024))
                p_va = T.a_precio(sy, Xva, model.predict(xva, verbose=0, batch_size=1024))
                base_m = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300,
                                      random_state=T.SEED).fit(xtr, ytr)
                b_va = T.a_precio(sy, Xva, base_m.predict(xva).reshape(len(xva), -1))
                n_va = T.ingenuo(Xva, H)
                np.savez_compressed(PREDS / f"{s}_lag{L}_h{H}_fold{f}.npz",
                                    tr=tr, va=va, p_tr=p_tr, p_va=p_va, b_va=b_va)
                for modelo, pred in (("keras_mlp", p_va), ("sklearn_baseline", b_va),
                                     ("ingenuo", n_va)):
                    base = {"modelo": modelo, "estrategia": s, "lag": L, "horizonte": H,
                            "fold": f + 1, "conjunto": "validacion",
                            "n_train": len(tr), "n_val": len(va)}
                    r, p = filas_metricas(base, Yva, pred, Yva[:, 0] - pred[:, 0])
                    if modelo == "keras_mlp":
                        r["RMSE_train"] = T.resumen_metricas(Ytr, p_tr)["RMSE"]
                    resumen.append(r)
                    pasos.append(p)
                curvas.append({"estrategia": s, "lag": L, "horizonte": H, "fold": f + 1,
                               "train_curve": hist["root_mean_squared_error"],
                               "val_curve": hist["val_root_mean_squared_error"]})
                print(f"{s:16s} lag={L:2d} H={H:2d} fold={f + 1} "
                      f"RMSE val={resumen[-3]['RMSE']:.1f} (ingenuo {resumen[-1]['RMSE']:.1f}, "
                      f"{time.time() - t0:.1f} s)", flush=True)
    pd.DataFrame(resumen).to_csv(T.RESULTS / "metrics_folds.csv", index=False)
    pd.concat(pasos).to_csv(T.RESULTS / "metrics_folds_by_step.csv", index=False)
    (T.RUNS / "fold_curves.json").write_text(json.dumps(curvas))


def etapa_final(tf):
    import joblib
    serie = T.cargar_serie()["close"].to_numpy()
    corte = T.corte_holdout(len(serie))
    mejores = tabla_mejores()
    resumen, pasos = [], []
    for _, m in mejores.iterrows():
        L, H = int(m["lag"]), int(m["horizon"])
        # toda la serie previa al hold-out: ventanas cuyo objetivo termina antes del corte
        tr = np.arange(0, corte - L - H + 1)
        ho = T.inicios_holdout(len(serie), corte, L, H)
        Xtr, Ytr = T.ventanas(serie, tr, L, H)
        Xho, Yho = T.ventanas(serie, ho, L, H)
        sx, sy, (xtr, ytr, xho, yho) = T.escalar(Xtr, Ytr, (Xho, Yho))
        model, _ = ajustar_keras(tf, m["arquitectura"], m["dropout_mask"], xtr, ytr, L, H)
        p_tr = T.a_precio(sy, Xtr, model.predict(xtr, verbose=0, batch_size=1024))
        p_ho = T.a_precio(sy, Xho, model.predict(xho, verbose=0, batch_size=1024))
        destino = T.RUNS / "final" / f"lag{L}_h{H}"
        destino.mkdir(parents=True, exist_ok=True)
        model.save(destino / "model.keras")
        joblib.dump({"x": sx, "y": sy, "representacion": T.REPRESENTACION}, destino / "scalers.joblib")
        np.savez_compressed(destino / "preds.npz", tr=tr, ho=ho, p_tr=p_tr, p_ho=p_ho)
        base = {"modelo": "keras_mlp", "estrategia": "final", "lag": L, "horizonte": H,
                "conjunto": "holdout", "n_train": len(tr), "n_holdout": len(ho)}
        r, p = filas_metricas(base, Yho, p_ho, Yho[:, 0] - p_ho[:, 0])
        r["RMSE_train"] = T.resumen_metricas(Ytr, p_tr)["RMSE"]
        resumen.append(r)
        pasos.append(p)
        n_ho = T.ingenuo(Xho, H)
        r, p = filas_metricas({**base, "modelo": "ingenuo"}, Yho, n_ho, Yho[:, 0] - n_ho[:, 0])
        resumen.append(r)
        pasos.append(p)
        print(f"final lag={L:2d} H={H:2d} RMSE hold-out={resumen[-2]['RMSE']:.1f} "
              f"(ingenuo {r['RMSE']:.1f})", flush=True)
    pd.DataFrame(resumen).to_csv(T.RESULTS / "metrics_holdout.csv", index=False)
    pd.concat(pasos).to_csv(T.RESULTS / "metrics_holdout_by_step.csv", index=False)
    exportar_api()


def exportar_api():
    """Para cada H, el lag con menor RMSE medio de validación en la estrategia final."""
    import shutil
    folds = pd.read_csv(T.RESULTS / "metrics_folds.csv")
    k = folds[(folds["modelo"] == "keras_mlp") & (folds["estrategia"] == ESTRATEGIA_FINAL)]
    media = k.groupby(["horizonte", "lag"])["RMSE"].mean().reset_index()
    elegidos = media.loc[media.groupby("horizonte")["RMSE"].idxmin()]
    mejores = tabla_mejores().set_index(["lag", "horizon"])
    cfg = {}
    for _, e in elegidos.iterrows():
        L, H = int(e["lag"]), int(e["horizonte"])
        src = T.RUNS / "final" / f"lag{L}_h{H}"
        shutil.copy(src / "model.keras", T.APP / f"model_h{H}.keras")
        shutil.copy(src / "scalers.joblib", T.APP / f"scalers_h{H}.joblib")
        b = mejores.loc[(L, H)]
        cfg[str(H)] = {"lag": L, "arquitectura": list(b["arquitectura"]),
                       "dropout_mask": list(b["dropout_mask"]),
                       "rmse_val_medio": float(e["RMSE"]), "estrategia": ESTRATEGIA_FINAL}
    (T.APP / "model_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["folds", "final", "exportar"], required=True)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--configs", nargs="*", default=[], help="solo para pruebas, p. ej. 7x7")
    a = ap.parse_args()
    if a.configs:
        CONFIGS[:] = [tuple(int(v) for v in c.split("x")) for c in a.configs]
    tf = T.configurar_tf(a.hilos)
    {"folds": etapa_folds, "final": etapa_final,
     "exportar": lambda _tf: exportar_api()}[a.etapa](tf)


if __name__ == "__main__":
    main()
