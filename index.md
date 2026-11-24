# Pronóstico multisalida del precio de BTC/USDT con un MLP

**Tarea 2 de Deep Learning, punto 2.21: Proyecto Integrador**  
Jaime Andrés Besada e Ivan Berrio

## Propósito

El proyecto construye, valida y despliega un **perceptrón multicapa (MLP) multisalida** que, a partir de
los últimos `lag` cierres diarios de bitcoin, pronostica de una vez los próximos `H` cierres. Se exploran
4 tamaños de ventana de entrada (lag ∈ {7, 14, 21, 28} días) y 4 horizontes (H ∈ {7, 14, 21, 28} días):
16 configuraciones.

La pregunta que guía el trabajo es si un MLP entrenado solo con cierres pasados pronostica mejor que la
referencia más simple posible, que es repetir el último cierre conocido (**pronóstico ingenuo**).

## Datos

Se usan las 3.379 velas diarias de **BTC/USDT** de la API pública de Binance, del 2017-08-17 al
2026-11-16, sin días faltantes. La variable a pronosticar es el precio de cierre. El 10 % final de la serie
(337 días, del 2025-12-15 al 2026-11-16) se reserva como **hold-out**: no participa en la validación
cruzada, la búsqueda de arquitectura ni el ajuste de los scalers.

## Método

1. **Análisis exploratorio** (capítulo 1): el precio no es estacionario; los retornos diarios tienen colas
   pesadas y agrupación de volatilidad.
2. **Búsqueda de arquitectura** (capítulo 2): malla completa de 584 redes por configuración. Cubre de 1 a
   3 capas de 32, 64, 128 o 256 neuronas y todas las combinaciones de dropout. En total se entrenaron
   **9.344 redes**.
3. **Validación cruzada temporal** (capítulo 3): la mejor red de cada configuración se evalúa con las tres
   estrategias de `tsxv` (Group K-Fold, Forward Chaining y K-Fold, con 5 folds cada una). Se compara con un
   `MLPRegressor` de scikit-learn y con el pronóstico ingenuo, y se mide en el hold-out.
4. **Diagnóstico de residuos** (capítulo 4): test BDS sobre los residuos del primer paso, más Ljung-Box y
   ACF.
5. **Despliegue** (capítulo 5): API FastAPI con un modelo por horizonte, imagen Docker, pruebas e
   integración continua.

Cada ventana se expresa **relativa a su último cierre**, $\log(P_{t-i}/P_t)$, para que la red no dependa
del nivel del precio, que pasó de 3.000 a 125.000 USD. La API recibe y devuelve precios en dólares.

## Resultados principales

Hold-out de los cuatro modelos desplegados (Forward Chaining eligió el lag de cada horizonte):

| Horizonte H | lag | MAPE MLP | MAPE ingenuo | RMSE MLP (USD) | RMSE ingenuo (USD) |
|---:|---:|---:|---:|---:|---:|
| 7 | 14 | 3,12 % | 3,10 % | 3.244 | 3.231 |
| 14 | 14 | 4,43 % | 4,36 % | 4.557 | 4.508 |
| 21 | 7 | 5,70 % | 5,54 % | 5.765 | 5.634 |
| 28 | 7 | 6,84 % | 6,61 % | 6.830 | 6.623 |

- **El MLP de Keras supera con claridad al `MLPRegressor` de scikit-learn:** en validación tiene entre
  11 % y 14 % menos RMSE.
- **Queda empatado con el pronóstico ingenuo o levemente por debajo.** En validación tiene entre 0,4 % y
  4,6 % más RMSE según la estrategia, y en el hold-out entre 0,4 % y 3,1 % más en los modelos desplegados.
- **El error crece como $\sqrt{h}$ con el paso del horizonte**, y los residuos no tienen autocorrelación
  lineal pero sí agrupación de volatilidad.

Todo es coherente con que el cierre diario de BTC se comporte como una caminata aleatoria. Con solo
precios pasados, un MLP no encuentra señal para mejorar el pronóstico de la media. El capítulo
{doc}`conclusiones` discute el alcance de este resultado.

## Cómo recorrer el libro

1. **Datos:** {doc}`notebooks/1_eda`.
2. **Modelado:**
   - {doc}`notebooks/2_architecture_search`
   - {doc}`notebooks/3_model_training`
   - {doc}`notebooks/4_residual_analysis`
3. **Despliegue y cierre:** {doc}`despliegue` y {doc}`conclusiones`.
4. **Anexo:** {doc}`reproducibilidad`, con los datos, el entorno y los comandos para repetir todo.
