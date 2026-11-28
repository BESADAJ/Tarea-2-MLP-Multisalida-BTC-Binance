# 6. Conclusiones

## Qué se respondió

**¿Puede un MLP multisalida, con solo los cierres pasados, pronosticar el cierre diario de BTC/USDT mejor
que repetir el último precio?** Con los datos de 2017 a 2026, no. El mejor MLP de cada configuración
queda empatado con el pronóstico ingenuo o levemente por debajo de él:

- **en validación**, entre 0,2 % y 7,7 % más RMSE en Forward Chaining;
- **en el hold-out**, entre 0,4 % y 6,8 % más RMSE.

La conclusión es consistente en las 16 configuraciones, las tres estrategias y los dos conjuntos.

## Hallazgos por etapa

1. **Representación.** Estandarizar directamente los precios, como hace el código de referencia del enunciado, dio
   un modelo entre 2 y 4 veces peor que el ingenuo, porque la validación cae en niveles de precio que el
   train no vio. Expresar cada ventana como $\log(P_{t-i}/P_t)$ eliminó ese problema. Fue la decisión
   de diseño con más impacto del proyecto.
2. **Arquitectura.**
   - Las 9.344 redes llegan a errores casi idénticos: el número de capas y el ancho no cambian la mediana
     del error.
   - El dropout sí importa. Sin dropout la red ajusta el train un 10 % mejor que el ingenuo sin ganar nada
     en validación; con dropout en dos o tres capas, train y validación quedan equilibrados.
   - El `gap_ratio` literal del enunciado no sirve en esta serie, porque la validación fue más tranquila
     que el train. Se usó una versión normalizada por el error del ingenuo.
3. **Validación cruzada.**
   - Forward Chaining es la estrategia correcta para una serie financiera.
   - K-Fold da un RMSE de 10 % a 13 % menor porque entrena con datos posteriores a la validación: es una
     estimación optimista.
   - Group K-Fold de `tsxv` intercala train y validación y entrena con muy pocas ventanas.
4. **Horizonte y lag.**
   - El horizonte determina el error: el RMSE por paso crece como $\sqrt{h}$, la firma de una caminata
     aleatoria.
   - El lag casi no importa entre 7 y 21 días. Con lag 28 empeora, porque sobreajusta.
5. **Residuos.**
   - No tienen sesgo relevante ni autocorrelación lineal, pero sus cuadrados están fuertemente
     autocorrelacionados.
   - El BDS rechaza iid en la mayoría de los folds de Forward Chaining y queda en el borde en el hold-out
     (p de 0,05 a 0,14).
   - La dependencia que queda está en la volatilidad, no en la media.

## Límites

- La serie es una sola y el hold-out cubre un año (2026) de mercado bajista. Otro periodo podría dar
  márgenes distintos, aunque los 5 folds de validación (2019 a 2025) muestran el mismo patrón.
- La selección de arquitectura usa un solo fold de validación (el último de Forward Chaining). La pequeña
  ventaja medida ahí (0,4 % a 1,4 %) no se sostuvo en los demás folds ni en el hold-out: es, en buena
  parte, ajuste al conjunto usado para elegir.
- El RMSE y el MAPE miden el error del nivel. No se evaluó si el modelo acierta la **dirección** del
  movimiento, que es lo relevante para una estrategia de inversión.

## Trabajo futuro

- **Pronosticar la volatilidad** en lugar del precio, que fue la meta complementaria del enunciado: el
  diagnóstico de residuos muestra que ahí sí hay estructura (efecto ARCH).
- **Agregar variables exógenas**, como volumen, número de operaciones, otros criptoactivos o indicadores
  de mercado.
- **Comparar con modelos clásicos**, como ARIMA y GARCH, y con arquitecturas recurrentes (LSTM) o
  convolucionales sobre la misma partición.
