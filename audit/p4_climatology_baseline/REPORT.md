# P4 · Tarea 1.1 — Baseline climatológico

Fecha: 2026-12-14. Script: `scripts/16_climatology_baseline.py`. Plan de referencia: `docs/superprompt_plan_envio_ems.md`.

## Pregunta

¿La skill positiva frente a persistencia de HGB, Ridge y SARIMA se mantiene frente a una climatología que solo usa información disponible en el origen?

## Datos y diseño

- Entrada: `predictions_all_stations.csv` de la release `paper-a-row-level-evidence-v1`. SHA-256 `2551b3a2…ef823`, verificado (`input_sha256.txt`).
- Serie observada: se reconstruye desde las filas de persistencia (`y_true` en fecha objetivo e `y_pred` = observación en el origen). Cubre 2020–2024. Las URL de MITECO de `scripts/download_miteco_stations.py` devuelven 404 (comprobado el 2026-12-14), así que no se han descargado las series 2017–2019 de las 14 estaciones restantes.
- Muestra de evaluación: orígenes desde el 2021-01-01, para disponer de un año de historia. La skill frente a persistencia se recalcula en esa misma muestra: la mediana es 0,204 para HGB frente a 0,205 en el manuscrito, así que la restricción no altera la referencia.
- Variantes de climatología (todas con observaciones ≤ origen salvo la oráculo):
  - `clim_roll365`: media de los 365 días previos. **Principal.**
  - `clim_exp2020`: media expansiva desde 2020.
  - `clim_exp_raw`: media expansiva desde 2017 con la serie bruta. Solo para Elx, Valencia-Vivers y Zarra. Es el mismo conjunto de información que la ventana de entrenamiento de los modelos.
  - `clim_oracle`: media de la muestra verificada. No es un pronóstico legítimo; se incluye solo como referencia.
- Prueba DM: implementación HLN y BH por estación de `scripts/05_dm_significance.py`. La referencia es `clim_roll365`.

## Resultados (HECHO, salidas en este directorio)

Mediana entre estaciones de la skill RMSE frente a `clim_roll365`:

| h | HGB | Ridge | SARIMA* |
|---|---|---|---|
| 1 | 0,175 | 0,182 | 0,165 |
| 2 | 0,056 | 0,057 | 0,052 |
| 3 | 0,017 | 0,037 | 0,034 |
| 4 | 0,001 | 0,029 | 0,011 |
| 5 | −0,007 | 0,025 | −0,004 |
| 6 | −0,007 | 0,023 | 0,016 |
| 7 | −0,014 | 0,018 | 0,003 |

\*SARIMA tiene una n mediana de 85 por celda en esta muestra, frente a ~1.195 del resto.

Celdas con h ≥ 4 (68 por modelo):

| Modelo | Mediana | Celdas > 0 | Significativamente mejor | Significativamente peor |
|---|---|---|---|---|
| HGB | −0,006 | 25 | 4 | 6 |
| Ridge | 0,019 | 60 | 12 | 0 |
| SARIMA | 0,011 | 43 | 7 | 0 |
| Seasonal naive | −0,293 | 0 | 0 | 68 |
| STL+Ridge | −1,692 | 0 | 0 | 68 |

- La climatología `clim_roll365` frente a persistencia obtiene una skill mediana de 0,205 en el conjunto de celdas. Es la misma magnitud que HGB (0,204) y Ridge (0,224) frente a persistencia. En h=1 la persistencia gana a la climatología (−0,096).
- Robustez: en las tres estaciones con serie bruta, `clim_roll365`, `clim_exp2020` y `clim_exp_raw` dan skills que difieren ≤ 0,005 en mediana (`raw_series_check_three_stations.csv`). Las observaciones reconstruidas coinciden exactamente con las brutas (diferencia máxima 0,0).

## Interpretación

- INFERENCIA: a partir de h ≈ 3–4, la skill frente a persistencia de los modelos colapsados equivale a la de la climatología. HGB no mejora a la climatología en h ≥ 4. Ridge la mejora en 1–3 puntos, casi siempre sin significación. La ganancia real sobre una referencia ingenua se concentra en h = 1–2.
- INFERENCIA: esto confirma el hallazgo 2 de la revisión con una climatología legítima, no solo con la oráculo. Además, refuerza la lectura de α ≈ ρ²: el colapso de varianza acompaña a la convergencia a la media.
- PENDIENTE: no se ha calculado la climatología estacional (mensual), porque con 1–4 años de historia en la muestra la estimación es poco fiable. Requeriría las series 2017–2019 de las 14 estaciones restantes.

## Punto de control (plan, tarea 1.1)

Se cumple la condición de parada: HGB queda con skill ≤ 0 frente a la climatología en h ≥ 4, y Ridge y SARIMA quedan próximos a cero. Antes de seguir hay que revisar la decisión D1 (mensaje central) con el autor.
