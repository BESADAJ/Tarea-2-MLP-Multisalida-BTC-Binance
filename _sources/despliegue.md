# 5. API, Docker y CI

## Qué se despliega

Para cada horizonte $H \in \{7, 14, 21, 28\}$ se despliega un MLP multisalida:

- **Arquitectura:** la mejor de la búsqueda del capítulo 2 para ese (lag, H).
- **Lag:** el que tuvo menor RMSE medio de validación en Forward Chaining (capítulo 3).
- **Entrenamiento:** con toda la serie previa al hold-out.

Los artefactos están en `app/`:

| Archivo | Contenido |
|---|---|
| `model_h{H}.keras` | Red de Keras con entrada de tamaño `lag` y salida de tamaño `H` |
| `scalers_h{H}.joblib` | Diccionario con los `StandardScaler` de entrada (`x`) y salida (`y`), ajustados solo con el train, y la representación usada (`log_ratio_ultimo_cierre`) |
| `model_config.json` | Por horizonte: lag, arquitectura, máscara de dropout, RMSE medio de validación y estrategia |
| `api.py`, `schemas.py` | Servicio FastAPI y modelos Pydantic |

La API aplica la misma transformación que el entrenamiento:

1. Recibe los últimos `lag` cierres en USD.
2. Calcula $\log(P_{t-i}/P_t)$ respecto al último de ellos y los estandariza.
3. Predice las $H$ salidas.
4. Reconstruye los precios como $P_t \exp(\hat y_h)$.

## Endpoints

| Método y ruta | Descripción |
|---|---|
| `GET /health` | Estado del servicio y horizontes disponibles |
| `GET /models` | Lag, arquitectura y dropout del modelo de cada horizonte |
| `POST /predict` | Cuerpo `{"lags": [...], "horizon": H}`; devuelve `{"horizon": H, "n_lags": L, "prediction": [H valores]}` |
| `GET /docs` | Documentación interactiva (Swagger) generada por FastAPI |

**Validaciones del cuerpo de `POST /predict`.** En todos estos casos la API responde 422 con un mensaje
que indica el número de lags esperado:

- `horizon` fuera de {7, 14, 21, 28}.
- Lista de lags vacía.
- Cantidad de lags distinta de la que espera el modelo de ese horizonte.
- Algún precio no positivo o no finito.

## Ejecución local

```bash
pip install -r requirements.txt
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Primero se consulta cuántos lags pide cada horizonte y luego se piden las predicciones:

```bash
curl http://localhost:8000/models

curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"lags": [<últimos L cierres, del más antiguo al más reciente>], "horizon": 14}'
```

La respuesta trae tantos valores como el horizonte pedido: 7, 14, 21 o 28.

## Docker

```bash
docker build -t btc-mlp-api .
docker run -p 8000:8000 btc-mlp-api
```

La imagen parte de `python:3.11-slim` y tiene versiones fijadas: la de scikit-learn debe coincidir con la
que guardó los scalers. Instala `requirements.txt` y copia `app/` y `data/`. Incluye un `HEALTHCHECK`
contra `/health`.

## Pruebas

```bash
pytest tests/ -v
```

`tests/test_model.py` valida cada modelo desplegado:

- Forma de la salida: (n, H).
- Valores finitos.
- Coherencia entre la entrada de la red, el scaler y `model_config.json`.
- Representación declarada.
- Pronóstico razonable ante una serie plana.
- Invariancia de escala: multiplicar los lags por $k$ multiplica el pronóstico por $k$, lo que confirma que
  la red no depende del nivel del precio.

`tests/test_api.py` prueba los endpoints:

- Respuesta de longitud H para cada horizonte.
- Horizonte por defecto.
- Errores 422 por horizonte inválido, número de lags incorrecto, precios no positivos y lista vacía.

## Integración continua

`.github/workflows/ci.yml` corre en cada *push* y *pull request* dos trabajos:

1. **test:** instala dependencias, pasa `flake8` sobre `app/`, `tests/` y `src/` y ejecuta `pytest`.
2. **docker:** si el anterior pasa, construye la imagen, la levanta, espera a que `/health` responda y hace
   una predicción real con `curl`.
