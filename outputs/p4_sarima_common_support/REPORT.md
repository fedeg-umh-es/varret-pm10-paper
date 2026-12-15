# Paper A · P4 · Tarea 1.3 · Comparación sobre el soporte común con SARIMA

14 de diciembre de 2026. Evidencia para D3 del [plan de envío](https://github.com/fedeg-umh-es/varret-pm10-paper/blob/2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7/docs/superprompt_plan_envio_ems.md). D3 queda pendiente de decisión del autor.

## Método y cobertura

Se usaron los pronósticos congelados de los cinco modelos del plan y la persistencia del mismo archivo. Se intersectaron las claves exactas de estación, origen, horizonte de 1 a 7 días naturales y fecha objetivo. El identificador de fold no interviene porque pertenece a cada diseño de evaluación. Las claves son únicas por modelo, las fechas objetivo coinciden con origen más horizonte y las observaciones emparejadas coinciden exactamente. STL+Ridge se incluye como diagnóstico de la implementación histórica, con su elegibilidad pendiente en D2.

**Hecho.** Hay 12.490 claves comunes, 119 celdas estación × horizonte y 595 evaluaciones de modelo. Cada celda usa las mismas observaciones y persistencia para los cinco modelos. Los orígenes abarcan del 1 de enero de 2020 al 29 de diciembre de 2024. Quedan entre 81 y 125 pares por celda, con mediana 106. Se conserva una mediana del 65,2 % de los pares de SARIMA y del 7,1 % de los otros cuatro modelos. La distancia entre orígenes consecutivos va de 14 a 131 días, con una mediana de 14 días en todas las celdas.

Skill es 1 − RMSE del modelo / RMSE de persistencia. α es Var(pronóstico) / Var(observación), con ddof = 0. Se aplicó el DM bilateral del repositorio con pérdida cuadrática, corrección HLN, autocovarianzas hasta el retardo h−1 en la secuencia de orígenes ordenados y ajuste Benjamini–Hochberg por estación sobre los p-valores definidos de los cinco modelos × siete horizontes. DM positivo indica menor pérdida cuadrática que persistencia. Los contrastes usan el protocolo histórico en una secuencia espaciada e irregular. Sus retardos cuentan orígenes, por lo que su calibración para este calendario queda sin verificar.

## Resultados

**Hecho.** Medianas sobre 119 celdas por modelo y recuentos de celdas con p ajustado < 0,05 frente a persistencia. Entre paréntesis, el valor de los agregados congelados para el soporte original de cada modelo.

| Modelo | Skill mediana | α mediana | α < 0,5 | DM favorable | DM desfavorable | DM definido |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 0,212 (0,219) | 0,090 (0,087) | 112 (118) | 42 (117) | 0 (0) | 118/119 |
| SARIMA | 0,210 (0,208) | 0,068 (0,095) | 113 (110) | 40 (44) | 0 (0) | 119/119 |
| HGB | 0,193 (0,205) | 0,181 (0,151) | 112 (118) | 33 (111) | 0 (0) | 119/119 |
| Seasonal naive | −0,041 (−0,026) | 1,021 (1,000) | 5 (0) | 0 (5) | 6 (34) | 102/119 |
| STL+Ridge histórico | −1,188 (−1,107) | 1,495 (1,399) | 3 (0) | 0 (0) | 104 (119) | 119/119 |

Los 18 DM indefinidos son de h=7, 17 de *seasonal naive* y uno de Ridge. La varianza estimada del diferencial es no positiva en esas celdas. El ajuste BH incluye 33–34 contrastes definidos por estación. Los 40 DM favorables de SARIMA ya estaban entre los 44 favorables congelados. En SARIMA h=1, α mediana pasa de 0,500 a 0,390 y las celdas por debajo de 0,5 pasan de 8/17 a 11/17.

## Implicación para D3

**Inferencia.** Sobre las mismas fechas y con la misma referencia, las medianas de skill de Ridge, SARIMA y HGB siguen siendo positivas, mantienen su orden descriptivo y coexisten con α mediana baja. El contraste DM es contra persistencia en cada celda. La proximidad de las medianas de Ridge y SARIMA queda como descripción. La reducción de recuentos DM se produce al cambiar simultáneamente el calendario evaluado, el tamaño muestral y la familia efectiva de ajuste.

**Recomendación.** Usar la tabla común para cualquier comparación directa que incluya SARIMA y presentarla como sensibilidad del análisis con cobertura amplia. Explicitar que su mediana de 106 pares identifica el desempeño en el calendario compartido. Si el resultado principal del artículo necesita una comparación con SARIMA sobre todos los orígenes del periodo, esa comparación requiere reejecutar SARIMA en ese calendario.

## Corrección factual de la tarea 1.2

**Hecho.** El agregado de Murphy contiene tres celdas SARIMA en h=1 con ρ² ≥ 0,5. Son `e1_rr_08019028_10_M` (0,526), `e1_rr_22125001_10_M` (0,648) y `e1_rr_zarra_emep` (0,549). Por tanto, la lectura bajo calibración condicional lineal (α = ρ²) se aplica a 592/595 celdas de los cinco modelos y a las 119/119 de persistencia. La tabla de la tarea 1.2 ya registra 116/119 para SARIMA.

## Reproducción

```bash
python scripts/18_sarima_common_support.py \
  --repo-root /ruta/al/checkout-de-varret-pm10-paper \
  --predictions /ruta/a/predictions_all_stations.csv \
  --out-dir outputs/p4_sarima_common_support
```

Entradas y hashes en [input_sha256.txt](input_sha256.txt). El CSV de entrada coincide con el manifiesto canónico. Los blobs del script DM y de las dos tablas congeladas se cotejaron con el commit `2ae2955fef43ecbc24b64efce72ee8b9ee92a9a7` del PR #27. Ejecución con Python 3.12.3, NumPy 2.5.4, pandas 3.0.6 y SciPy 1.18.1. La comprobación independiente reprodujo la intersección, los denominadores y los resultados de skill, α, DM y BH de las 595 celdas.

- [Claves comunes](common_keys.csv)
- [Métricas, cobertura y comparación histórica por celda](cell_metrics.csv)
- [Resumen por modelo](summary_by_model.csv) y [por modelo y horizonte](summary_by_model_horizon.csv)
