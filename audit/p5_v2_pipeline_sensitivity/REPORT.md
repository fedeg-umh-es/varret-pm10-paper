# P5 · Sensibilidad de los resultados a los defectos de la pipeline v2

Fecha: 2026-12-15. Script: `scripts/23_v2_pipeline_sensitivity.py`. Origen: revisión de `scripts/run_all_stations_v2.sh` hecha en esta misma sesión.

## Conclusión

Ninguno de los tres defectos revisados cambia las conclusiones del artículo enviado.

- **Naive estacional:** el defecto existe en el código, pero no afecta a ninguna fila evaluada.
- **Umbrales P75 y P90:** cambiar a umbrales calculados con la serie bruta mueve las medias de recall y de frecuencia de alarma en menos de 1,6 puntos porcentuales. El orden entre modelos no cambia.
- **SARIMA:** ajustarlo sobre el calendario, con los días que faltan como huecos, cambia la skill de cada celda en 0,022 como máximo. El número de celdas con α < 0,5 sigue siendo el mismo.

Dos afirmaciones de la revisión previa quedan corregidas en las secciones A y B.

## Datos

- **Predicciones:** `predictions_all_stations.csv` de la release `paper-a-row-level-evidence-v1`. El SHA-256 se comprueba al cargar el archivo (ver `input_sha256.txt`).
- **Superaciones:** `evidence/paper_a/four_model_revision/exceedance_all_stations.csv`.
- **Series brutas:** solo están en el repositorio las de Elx-Agroalimentari (`e1_rr_daily`), Valencia-Vivers y Zarra-EMEP. Las de las otras 14 estaciones no están en el repositorio y las URL de MITECO devuelven 404. Por eso las comprobaciones B2 y C se limitan a estas tres estaciones.
- **Evidencia archivada:** no se ha modificado.

## A. Naive estacional

**Defecto en el código (HECHO).** `SeasonalPersistenceModel` trabaja sobre la serie sin los días que faltan. Por tanto, «hace una semana» significa siete observaciones atrás, no siete días.

**Efecto sobre la evaluación (HECHO).**
- De las 175.285 filas del naive estacional, en 172.822 se conoce la observación de la fecha objetivo menos 7 días. En todas ellas, la predicción archivada coincide exactamente con esa observación (`A_seasonal_naive_alignment.csv`). Las 2.463 restantes son fechas sin observación en la tabla fila a fila, casi todas anteriores a 2020.
- El motivo está en `scripts/01_generate_e1_rr_lags_only_predictions.py`: solo evalúa orígenes con los retardos 0 a 6 completos, es decir, con los siete días anteriores observados. En las tres series brutas, todos los orígenes evaluados cumplen esa condición (`A_complete_week_filter_raw_stations.csv`).
- Entre 2020 y 2024, los orígenes posibles con algún hueco en la semana previa son 328 en Elx, 221 en Valencia y 235 en Zarra. Ninguno se evalúa. Esto se aplica por igual a HGB, Ridge, la persistencia y el naive estacional.

**Corrección de la revisión.** Dije que el naive estacional usaba el valor equivocado en el 13–20 % de los orígenes. Esa cifra cuenta los orígenes posibles, no los evaluados. En los evaluados el efecto es nulo.

**Pendiente.** El defecto latente sigue en el código y afectaría a cualquier uso sin el filtro de semana completa.

## B. Umbrales de superación P75 y P90

**Reproducción (HECHO).** El método archivado de `scripts/03_exceedance_analysis.py`, aplicado a la tabla fila a fila, reproduce las 1.785 filas de la evidencia. La diferencia máxima es 7e-15 en el umbral y 1e-16 en recall y en frecuencia de alarma (`B0_reproduction_check.csv`).

**Longitud del historial (HECHO).** La tabla de la v2 incluye las fechas objetivo de SARIMA desde 2018. Gracias a ello:
- ninguna fila de persistencia usa un umbral calculado con menos de 30 valores;
- el 3,3 % (5.831 de 175.285) usa menos de 365;
- la mediana por estación está entre 963 y 1.228 valores (`B_threshold_history_length.csv`).

**Corrección de la revisión.** El 22,1 % con historial corto que di en la revisión venía de una tabla local antigua sin filas de SARIMA. No describe la ejecución v2.

**Variantes comparadas** (medias de las celdas, en %, `B_exceedance_summary.csv`):
- **B0:** el método archivado.
- **B1:** los mismos umbrales, pero solo en los orígenes con al menos 365 valores de historial.
- **B2:** el umbral es el percentil de la serie bruta completa hasta el origen. Solo en las tres estaciones con serie bruta.

**P90**

| Modelo | Recall B0 (17 est.) | Recall B1 (17 est.) | Recall B0 (3 est.) | Recall B2 (3 est.) | Alarmas B0 (3 est.) | Alarmas B2 (3 est.) |
|---|---|---|---|---|---|---|
| HGB | 7,43 | 7,34 | 9,23 | 8,26 | 3,58 | 2,95 |
| Ridge | 5,57 | 5,45 | 8,26 | 7,95 | 2,57 | 2,34 |
| SARIMA | 6,86 | 4,61* | 7,22 | 5,91 | 1,30 | 0,89 |
| Naive estacional | 16,36 | 16,04 | 15,31 | 14,32 | 10,65 | 9,80 |
| Persistencia | 23,82 | 23,55 | 23,83 | 22,31 | 10,55 | 9,49 |

**P75**

| Modelo | Recall B0 (17 est.) | Recall B1 (17 est.) | Recall B0 (3 est.) | Recall B2 (3 est.) | Alarmas B0 (3 est.) | Alarmas B2 (3 est.) |
|---|---|---|---|---|---|---|
| HGB | 26,88 | 26,50 | 31,97 | 30,25 | 18,45 | 17,34 |
| Ridge | 20,97 | 20,81 | 23,67 | 21,96 | 12,18 | 11,06 |
| SARIMA | 15,59 | 13,63* | 17,51 | 14,83 | 7,52 | 6,07 |
| Naive estacional | 32,62 | 32,08 | 33,63 | 32,19 | 24,56 | 23,32 |
| Persistencia | 40,03 | 39,77 | 40,90 | 39,37 | 24,44 | 23,11 |

\*En SARIMA, la variante B1 excluye sus orígenes de 2018–2019. Su soporte cambia y la cifra no es comparable con B0.

**Lectura.**
- HECHO: con umbrales de la serie bruta, la frecuencia de base de superaciones a P90 en las tres estaciones baja de 10,9 % a 9,8 %, y el umbral medio sube de 27,4 a 28,0 µg/m³.
- INFERENCIA: el orden entre modelos y la afirmación del artículo («los modelos directos emiten menos alarmas y detectan menos superaciones que la persistencia») no cambian en ninguna variante. Para las 14 estaciones restantes no se puede calcular B2.

## C. SARIMA sobre calendario

**Diseño.** Para cada origen archivado de SARIMA en las tres estaciones con serie bruta se ajustan dos modelos:
1. **Reproducción:** la serie sin los días que faltan, como en la v2.
2. **Calendario:** la serie diaria con esos días como NaN, que el filtro de Kalman de SARIMAX trata como observaciones ausentes.

Se mantienen el orden (1,0,1)(1,0,1,7), las filas archivadas y la persistencia en el origen. Hay 21 celdas (3 estaciones × 7 horizontes) y no falló ningún ajuste.

**Resultados (HECHO, `C_sarima_calendar_cells.csv`).**
- **Validación del recálculo:** la skill y el α calculados a partir de las predicciones archivadas coinciden exactamente con `variance_retention_all_stations.csv` (diferencia máxima 2e-16).
- **Reproducción:** la skill difiere de la archivada en menos de 0,001 en la mediana. La mayor diferencia en una predicción individual es 1,02 µg/m³; lo atribuyo al optimizador y a las versiones (INFERENCIA, no comprobado).
- **Orígenes con huecos:**

  | Estación | Con algún hueco en la semana previa | Con algún hueco en los 28 días previos |
  |---|---|---|
  | Elx | 24,6 % | 65,5 % |
  | Valencia | 18,1 % | 45,2 % |
  | Zarra | 14,3 % | 46,9 % |

- **Calendario frente a archivo:**
  - La mayor diferencia de skill en una celda es 0,022.
  - La mediana de skill pasa de 0,090 a 0,110.
  - La mediana de α pasa de 0,052 a 0,053.
  - Las celdas con α < 0,5 son 20 de 21 en ambos casos.
  - Las celdas con skill positiva son 18 de 21 en ambos casos.
- **Elx:** es la estación con más huecos. Su α sube con el calendario (mediana de 0,012 a 0,047), pero sigue muy por debajo de 0,5.

**Lectura (INFERENCIA).** La baja varianza de SARIMA no es un efecto del tratamiento de los huecos. El resultado se limita a 3 de 17 estaciones.

## Recomendaciones para una v3 (RECOMENDACIÓN)

1. **Naive estacional:** indexarlo por fechas (`target_date − 7 días`) para que no dependa del filtro de semana completa.
2. **Umbrales:** calcularlos con la serie observada completa hasta el origen, no con la tabla de verificación.
3. **SARIMA:** ajustarlo sobre el calendario con huecos NaN y una sola vez por origen.
4. **Archivos residuales:** vaciar `outputs/` al empezar cada ejecución y validar la lista de estaciones esperadas.
5. **Tests:** añadir tests para los puntos 1 a 3.
6. **Código de Elx-Agroalimentari:** confirmar cuál es el correcto. `build_unified_variance_table.py` dice ES1624A, mientras que el manuscrito y la tabla S1 dicen ES0446A. Este informe no lo resuelve.

## Reproducción

```
python scripts/23_v2_pipeline_sensitivity.py \
  --predictions outputs/p4_climatology_baseline/input/predictions_all_stations.csv \
  --out-dir audit/p5_v2_pipeline_sensitivity --n-jobs 4
```

- **Entorno:** Python 3.13, pandas 3.0.5, NumPy 2.5.3, statsmodels 0.14.6 y joblib 1.5.2. No coincide con el de `requirements-reproduction.txt`.
- **Tiempo:** las partes A y B tardaron unos 4 minutos en un núcleo; no se midió el tiempo total con SARIMA.
