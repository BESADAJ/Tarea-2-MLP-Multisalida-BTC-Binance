# time-series-mlops · MLP multisalida para BTC/USDT

Tarea 2 de Deep Learning (punto 2.21, Proyecto Integrador). Autores: Jaime Andrés Besada e Ivan Berrio.

Un perceptrón multicapa (Keras) recibe los últimos `lag` cierres diarios de BTC/USDT (Binance) y pronostica
los próximos `H` cierres. Se exploran lag ∈ {7, 14, 21, 28} y H ∈ {7, 14, 21, 28}.

El proyecto incluye:

- búsqueda en malla de 9.344 redes;
- validación cruzada temporal con las tres estrategias de `tsxv`;
- hold-out final del 10 %;
- test BDS de residuos;
- API FastAPI, Docker, pruebas y CI.

El informe completo es un Jupyter Book: [`index.md`](index.md) y los notebooks de `notebooks/`. El libro
compilado se abre con `_build/html/index.html` y también está publicado en
https://besadaj.github.io/Tarea-2-MLP-Multisalida-BTC-Binance/.

## Resultado

En el hold-out (2025-12-15 a 2026-11-16) los modelos desplegados obtienen un MAPE de 3,1 % (H = 7) a 6,8 %
(H = 28). Superan al `MLPRegressor` de scikit-learn, pero quedan empatados con el pronóstico ingenuo
(repetir el último cierre) o levemente por debajo. Los detalles están en [`conclusiones.md`](conclusiones.md).

## Estructura

```
time-series-mlops/
├── app/                 # API FastAPI + modelos desplegados (uno por horizonte)
│   ├── api.py
│   ├── schemas.py
│   ├── model_h{7,14,21,28}.keras
│   ├── scalers_h{7,14,21,28}.joblib
│   └── model_config.json
├── data/                # dataset.csv (Binance 1d) y metadatos con SHA-256
├── notebooks/           # 1_eda, 2_architecture_search, 3_model_training, 4_residual_analysis
├── results/             # CSV de búsqueda, métricas por fold, hold-out, tablas
├── src/                 # descarga, módulo común, búsqueda y entrenamiento
├── tests/               # test_model.py, test_api.py
├── Dockerfile
├── .github/workflows/ci.yml
├── requirements.txt     # ejecución (versiones fijadas)
├── requirements-dev.txt # notebooks, libro, pytest, flake8
├── _config.yml, _toc.yml
└── index.md, despliegue.md, conclusiones.md, reproducibilidad.md
```

## Uso rápido

```bash
pip install -r requirements.txt
uvicorn app.api:app --port 8000
curl http://localhost:8000/models            # lag que pide cada horizonte
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"lags": [<14 cierres, del más antiguo al más reciente>], "horizon": 7}'
```

Con Docker:

```bash
docker build -t btc-mlp-api .
docker run -p 8000:8000 btc-mlp-api
```

Pruebas: `pytest tests/ -v`. Libro: `jupyter-book build .`

Para repetir todo el pipeline (datos, búsqueda, entrenamiento, notebooks), ver
[`reproducibilidad.md`](reproducibilidad.md).

## Datos

Velas diarias de BTC/USDT de la API pública de Binance (`/api/v3/klines`), del 2017-08-17 al 2026-11-16:
3.379 días sin faltantes. Se descargan con `python src/descargar_binance.py`.
