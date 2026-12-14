# Paper A · P4 · Tareas 1.4 y 1.5

14 de diciembre de 2026. Evidencia para el [plan P4](https://github.com/fedeg-umh-es/varret-pm10-paper/blob/2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7/docs/superprompt_plan_envio_ems.md). Las dos comprobaciones usan los pronósticos congelados, identificados por su SHA-256, y los agregados históricos de la misma revisión. Se conserva STL+Ridge como caso histórico, pendiente de D2.

## 1.4 · Causa del sesgo de STL+Ridge

**Hecho.** En el ajuste, si (y_t=T_t+S_t+R_t), Ridge aprende a predecir (z_t=y_t-S_t=T_t+R_t). En inferencia, el código toma la observación completa de siete días antes de la fecha objetivo y la suma a `z_pred`. Así, la reconstrucción añade también la tendencia y el residuo de aquel día, además de su componente estacional. El generador aplica este camino a los pronósticos etiquetados `stl_ridge_direct` y entrega al ajuste observaciones hasta el origen. [Ajuste](https://github.com/fedeg-umh-es/varret-pm10-paper/blob/2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7/src/models/stl_ridge.py#L55-L74), [reconstrucción](https://github.com/fedeg-umh-es/varret-pm10-paper/blob/2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7/src/models/stl_ridge.py#L90-L101), [generador](https://github.com/fedeg-umh-es/varret-pm10-paper/blob/2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7/scripts/01_generate_e1_rr_lags_only_predictions.py#L112-L125).

**Hecho.** Las 119 celdas históricas tienen error medio positivo (pronóstico menos observación). La mediana es **+21,12 µg/m³** y el rango **+11,28 a +26,80 µg/m³**. El sesgo medio al cuadrado representa una mediana del **70,05 % del MSE**. El término semanal bruto tiene media mediana de 20,91 µg/m³. Usando las filas de persistencia como registro independiente de observaciones en el origen, se localizaron 166.283 de las 175.285 fechas fuente semanales (94,9 %). En las 166.283 coincide con la observación usada por `seasonal_naive`. Las restantes fechas no tienen esa verificación independiente en el CSV. La diferencia entre los pronósticos históricos de STL+Ridge y *seasonal naive* reconstruye algebraicamente el término desestacionalizado bajo la regla del generador. [Datos por celda](stl_bias_by_cell.csv).

**Inferencia.** El defecto de reconstrucción explica el desplazamiento sistemático de nivel y compromete el uso de este caso como evidencia sobre una familia de modelos con descomposición. La auditoría cuantifica el sesgo histórico. Estimar el rendimiento de una reconstrucción corregida exigiría decidir cómo extrapolar (S_t) y volver a evaluar el modelo.

**Recomendación para D2.** Retirar STL+Ridge del análisis principal, conservar el diagnóstico histórico y usar *seasonal naive* como control de retención de amplitud ya disponible. El [PR #25](https://github.com/fedeg-umh-es/varret-pm10-paper/pull/25) contiene el precedente de cuatro modelos. D2 sigue pendiente de ratificación en P4.

## 1.5 · Intervalos, Skill_VP y umbral fijo

**Hecho.** Los IC históricos de α se reproducen en las **595 celdas**, con diferencia máxima de 6,7 × 10⁻¹⁶ por extremo. El algoritmo emplea 1.000 réplicas, semilla 42 y percentiles 2,5 y 97,5. Cada réplica remuestrea índices individuales con reemplazo y aplica los mismos índices a pronosticado y observado. Es un **bootstrap pareado por filas**. Los intervalos históricos no preservan la dependencia entre orígenes. Para usar IC con dependencia temporal en el artículo, queda pendiente especificar y ejecutar un diseño por bloques compatible con el calendario de cada modelo. [Implementación](https://github.com/fedeg-umh-es/varret-pm10-paper/blob/2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7/src/diagnostics/variance.py#L58-L76), [reproducción por celda](alpha_ci_reproduction.csv).

**Hecho.** La mediana de Skill_VP se calcula sobre los productos por celda `skill × α` congelados. La tabla de intervalos resume el soporte histórico de cada modelo, con 119 celdas por fila.

| Modelo | IC por debajo de 0,5 | IC que incluyen 0,5 | IC por encima de 0,5 | Skill_VP mediana |
|---|---:|---:|---:|---:|
| HGB | 109 | 10 | 0 | 0,0298 |
| Ridge | 109 | 10 | 0 | 0,0189 |
| SARIMA | 101 | 16 | 2 | 0,0177 |
| Seasonal naive | 0 | 1 | 118 | −0,0261 |
| STL+Ridge histórico | 0 | 0 | 119 | −1,4871 |

**Hecho.** Para el umbral fijo de **PM10 > 50 µg/m³**, la comprobación desde el CSV reprodujo recall, precisión, F1, frecuencia de alarma y frecuencia observada en las **714 celdas** congeladas (cinco modelos más persistencia). La tabla muestra medianas de celda. El recall exige al menos un evento observado. FAR es la fracción de alarmas que fueron falsas y exige al menos una alarma. Las celdas con evento observado y sin alertas sí cuentan para recall, con valor cero. Los soportes son los originales de cada fila, incluido el calendario específico de SARIMA. [Recuento por celda](fixed_50_by_cell.csv).

| Modelo | Recall mediano (celdas) | Frecuencia mediana de alarma | FAR mediana (celdas) | Aciertos / eventos observados |
|---|---:|---:|---:|---:|
| HGB | 0,0 % (119) | 0,0 % | 75,0 % (19) | 26 / 3.045 |
| Ridge | 0,0 % (119) | 0,0 % | 100,0 % (41) | 51 / 3.045 |
| SARIMA | 0,0 % (110) | 0,0 % | 75,0 % (10) | 7 / 313 |
| Seasonal naive | 0,0 % (119) | 1,4 % | 100,0 % (119) | 182 / 3.045 |
| STL+Ridge histórico | 37,0 % (119) | 16,8 % | 97,5 % (119) | 1.252 / 3.045 |
| Persistencia | 4,8 % (119) | 1,4 % | 95,2 % (119) | 304 / 3.045 |

Los recuentos se suman sobre celdas estación × horizonte. Una misma fecha física puede contribuir a varios horizontes. Son pares de evaluación, no eventos físicos únicos.

## 1.6 · Comprobación previa

Se ejecutó `scripts/audit_consistency.py` en la copia aislada de la rama P4. El script comprueba el indicador de colapso en la tabla histórica de 595 filas. Conserva una sección rotulada «All 3 Models» al procesar cinco modelos e identifica `paper_a.tex` como manuscrito principal por heurística. Esta ejecución sirve de diagnóstico previo. La auditoría final de 1.6 debe usar la tabla fijada por D2 y D3 y comprobar explícitamente el manuscrito de EMS. Las tablas y figuras finales quedan pendientes de esas decisiones y del tratamiento de los IC.

## Reproducción

```bash
python scripts/19_audit_existing_diagnostics.py \
  --repo-root /ruta/al/checkout-de-varret-pm10-paper \
  --predictions /ruta/a/predictions_all_stations.csv \
  --out-dir outputs/p4_existing_diagnostics
```

[Entradas y hashes](input_sha256.txt) · [Resumen por modelo](summary_by_model.csv).
