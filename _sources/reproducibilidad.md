# Reproducibilidad

## Datos

`data/dataset.csv` contiene las 3.379 velas diarias de BTC/USDT de Binance (UTC) entre el 2017-08-17 y
el 2026-11-16, sin días faltantes. Se descargaron de la API pública (`GET /api/v3/klines`, intervalo
`1d`), que no requiere registro ni clave:

```bash
python src/descargar_binance.py
```

El script pagina la API de 1.000 en 1.000 velas, prueba primero `api.binance.com` y, si falla, el espejo
público `data-api.binance.vision`, y escribe `data/dataset_meta.json` con la fuente, el rango y la huella
SHA-256 del CSV (`5d093ad936efb4ebed5fa48d84c9d9877448fc79cebdd10c39347c50f91695fb`). Como la fecha de
corte es fija, volver a descargar debe producir el mismo archivo; si Binance corrigiera alguna vela
histórica, la huella lo delataría.

## Entorno

Python 3.11 con las versiones fijadas en `requirements.txt` (ejecución) y `requirements-dev.txt`
(notebooks, libro y control de calidad). TensorFlow 2.19 corre en CPU.

```bash
python -m venv .venv && source .venv/bin/activate      # o conda create -p <ruta> python=3.11
pip install -r requirements-dev.txt
```

## Orden de ejecución

| Paso | Comando | Salidas | Tiempo aproximado |
|---|---|---|---|
| 1. Datos | `python src/descargar_binance.py` | `data/` | 1 min |
| 2. EDA | `jupyter nbconvert --execute --inplace notebooks/1_eda.ipynb` | figuras y tablas del capítulo 1 | 1 min |
| 3. Búsqueda de arquitectura | `python src/busqueda_arquitectura.py --todas --worker W --n-workers 8 --hilos 1` (W = 0…7, en paralelo) | `results/architecture_search_lag{L}_h{H}.csv` | ≈ 5,5 h con 8 procesos |
| 4. Folds | `python src/entrenamiento.py --etapa folds` | `results/metrics_folds*.csv` | ≈ 55 min |
| 5. Modelo final y API | `python src/entrenamiento.py --etapa final` | `results/metrics_holdout*.csv`, `app/model_h{H}.keras`, `app/scalers_h{H}.joblib`, `app/model_config.json` | ≈ 2 min |
| 6. Notebooks 2 a 4 | `jupyter nbconvert --execute --inplace notebooks/{2,3,4}_*.ipynb` | figuras en `notebooks/figs/`, tablas en `results/` | 3 min |
| 7. Pruebas | `pytest tests/` | | 30 s |
| 8. Libro | `jupyter-book build .` | `_build/html` | 1 min |

Los registros intermedios (cada candidato de la búsqueda con sus curvas, las predicciones por fold y los
modelos finales de las 16 configuraciones) se escriben fuera del repositorio, en la carpeta que indique
la variable de entorno `TSMLP_RUNS` (por defecto `D:\tarea2_runs`). La búsqueda es reanudable: cada
candidato se agrega a `TSMLP_RUNS/search/lag{L}_h{H}.jsonl` al terminar, y al relanzar el script se
saltan los que ya están. En la corrida de este informe, 3 de los 8 procesos terminaron con un fallo
nativo de TensorFlow (*segmentation fault*) tras varias horas; se relanzaron con
`--configs 21x14 21x28 28x7` y completaron sus configuraciones sin repetir candidatos.

## Semillas y determinismo

Cada red se entrena tras `tf.keras.utils.set_random_seed(42)`, sin shuffle y en CPU. El
`MLPRegressor` usa `random_state=42`. En la misma máquina y con las mismas versiones los resultados se
repiten; en otro hardware pueden variar en los últimos decimales por el orden de las operaciones en
coma flotante.

`steps_per_execution=80` se usa en `model.compile` solo para acelerar: agrupa 80 pasos de gradiente por
llamada de Keras sin cambiar la secuencia de actualizaciones. Se comprobó que produce los mismos pesos y
curvas que el valor por defecto (1). La compilación XLA (`jit_compile=True`) se descartó porque sí altera
los resultados.

## Decisiones que conviene conocer

- **Hold-out**: últimos 337 días (10 % de la serie, mayor que $2H = 56$), del 2025-12-15 al 2026-11-16.
  No participa en la validación cruzada, la búsqueda ni el ajuste de scalers.
- **Uso de `tsxv`**: las funciones se llaman con argumentos posicionales
  `(serie, n_steps_input, n_steps_forecast, n_steps_jump)`, que es la firma real de `tsxv` 0.1.5 (el
  borrador del enunciado usa nombres de argumento que la librería no acepta). Se ejecutan sobre la serie
  de índices para recuperar el inicio de cada ventana. Forward Chaining y K-Fold devuelven un fold por
  ventana; se agrupan en 5 folds efectivos como se explica en el capítulo 3.
- **Test BDS**: `statsmodels.tsa.stattools.bds` (dimensión 2), porque `arch` 9.0 no incluye `bds`.
