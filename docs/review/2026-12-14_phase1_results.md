# Fase 1 — Resultados para aprobación

Fecha: 2026-12-14. Rama: `fedeg/awesome-lamport-2r6vd2` (PR #26, borrador).
Estado: análisis cerrado; **manuscrito sin modificar** a la espera de aprobación.

Etiquetas: HECHO (comprobado con salida o fichero), INFERENCIA, HIPÓTESIS,
RECOMENDACIÓN, PENDIENTE.

## 0. Conclusión

HECHO. El punto de control de la tarea 1.1 no se activa: frente a climatología
expansiva (C1), la mediana del skill en h≥4 es positiva para HGB (+0.0012) y
Ridge (+0.0189). La decisión D1 se mantiene: los modelos ML convergen a la
climatología en horizontes medios (HGB empata con ella; Ridge la mejora
marginalmente), y α lo hace visible mientras el skill frente a persistencia
sigue siendo ~0.20.

HECHO. Con STL+Ridge corregido y SARIMA restringido a fechas comunes, el
colapso de α (<0.5) afecta a 118/119 celdas de HGB y Ridge y a 113/119 de
SARIMA; el resultado central del artículo es robusto a las correcciones.

HECHO. Dos afirmaciones del manuscrito actual dejan de sostenerse y deben
reescribirse en la Fase 2: (a) STL+Ridge como alternativa de alto recall
(98.4 % en P75 era un artefacto del doble conteo de nivel; ahora 27.7 %), y
(b) la lectura de α como equivalente de ρ² para HGB (α/ρ² entre 4 y 6 en h≥4).

## 1. Resultados por tarea

### 1.1 Climatología como referencia (D1)

Fuente: `evidence/paper_a/aggregates/v2/climatology_summary.json`,
`climatology_skill_dm.csv` (script 17).

| Modelo | Mediana skill vs C1 (h≥4) | Celdas >0 | DM mejor / peor (de 68) |
| --- | --- | --- | --- |
| HGB | +0.0012 | 53 % | 10 / 4 |
| Ridge | +0.0189 | 90 % | 34 / 0 |
| SARIMA | +0.0120 | 69 % | 5 / 0 |
| STL+Ridge (corregido) | −0.0937 | — | — |
| Persistencia | −0.2780 | 0 % | 0 / 68 |

HECHO. Con climatología mensual (C2) la imagen empeora: HGB −0.019 en h≥4,
Ridge entre +0.007 y −0.001.
INFERENCIA. A partir de h≈4 el contenido predictivo de HGB es indistinguible
de la media histórica; el skill ~0.20 frente a persistencia procede sobre todo
de que la persistencia es peor que la climatología en esos horizontes.

### 1.2 Relación α–ρ²

Fuente: `alpha_rho_summary.json`, `alpha_rho_by_model_horizon.csv` (script 18).

HECHO. La identidad α = (ρ+δ)² se cumple con error máximo 8.9e-16.
corr(α, ρ²): HGB 0.971, Ridge 0.970, SARIMA 0.817.
HECHO. α > ρ² de forma sistemática: δ>0 en el 99 % de celdas HGB, 92 % Ridge,
80 % SARIMA. Mediana |α−ρ²|: HGB 0.096, Ridge 0.026.
INFERENCIA. Ridge se comporta casi como el pronóstico MSE-óptimo (α≈ρ²); HGB
retiene más varianza de la que justifica su correlación, es decir, añade
varianza no correlacionada. El colapso no es, por tanto, solo «contracción
óptima»: en Ridge sí, en HGB no del todo.

### 1.3 SARIMA en fechas comunes (D3)

Fuente: `common_dates_summary.json` (script 19).

HECHO. n mediano 106 pares por celda (mínimo 81). Skill mediano: HGB 0.194,
Ridge 0.212, SARIMA 0.210. Colapso: 112/112/113 de 119.
HECHO. El número de celdas DM significativas (BH por estación) depende de la
familia de contrastes: con STL corregido, HGB 25, Ridge 31, SARIMA 29; con la
familia que incluía el STL v1, 33/42/40.
RECOMENDACIÓN. Informar la comparación con SARIMA solo en fechas comunes y
declarar explícitamente la sensibilidad del recuento DM a la familia BH.

### 1.4 STL+Ridge corregido (D2)

Fuentes: `src/models/stl_ridge.py`, `scripts/20_rerun_stl_ridge.py`,
`evidence/paper_a/row_level/stl_ridge_direct_v2_manifest.md`.

HECHO. El modo `raw` reproduce las 175 285 filas v1 (diferencia máxima
8.7e-9), lo que confirma el diagnóstico del defecto.
HECHO. Corregido: α mediana 0.41; colapso 83/119; skill vs persistencia 0.109
(96/119 positivas; DM 70 mejor / 14 peor); peor que la climatología en todas
las celdas h≥4 (mediana −0.09); recall P75 0.277 (antes 0.984).
INFERENCIA. STL+Ridge pasa a ser un caso intermedio: retiene más varianza que
los ML directos, pero con menos skill. Útil como contraejemplo de que α alto
no implica pronóstico mejor.

### 1.5 Robustez

Fuentes: `alpha_ci_block_bootstrap_summary.json` (script 21),
`exceedance_v2_summary.json` (script 22), `alpha_threshold_sensitivity_v2.csv`.

HECHO. IC de α por bootstrap estacionario (L entre 5 y 12): celdas con IC
entero por debajo de 0.5 — HGB 108, Ridge 114, SARIMA 103, STL 54 (de 119).
La razón de anchuras bloque/iid está entre 0.97 y 1.18: la dependencia
temporal apenas cambia la conclusión. Con L=30 los recuentos son
prácticamente iguales.
HECHO. Umbral de colapso entre 0.3 y 0.7: ML combinado 87.4 %–100 %; el
resultado no depende del corte 0.5.
HECHO. Umbral legal 50 µg/m³ (tasa base 1.7 %): recall HGB 0.7 %, Ridge 1.7 %,
SARIMA 2.1 %, persistencia 7.7 %. Percentiles con historia de entrenamiento:
recall P75 HGB 24.6 %, Ridge 18.7 %, SARIMA 13.5 %, persistencia 38.4 %.
HECHO. Skill de varianza (skill_VP) mediano: HGB 0.030, Ridge 0.019, SARIMA
0.010, naive estacional −0.026, STL 0.040.

### 1.6 Muestra v2 consolidada

Fuentes: `master_diagnostic_table_v2.csv` (595 celdas),
`model_family_summary_v2.csv`, figuras `evidence/paper_a/figures/v2/fig_v2_*`,
auditoría `docs/review/2026-12-14_phase1_consistency_audit_v2.md`.

| Modelo | Skill mediano | α mediana | Colapso | Colapso IC | DM mejor | Cuota residual Murphy |
| --- | --- | --- | --- | --- | --- | --- |
| HGB | 0.205 | 0.151 | 118 | 108 | 111 | 0.967 |
| Ridge | 0.219 | 0.087 | 118 | 114 | 117 | 0.987 |
| SARIMA (fechas comunes) | 0.210 | 0.068 | 113 | 104 | 43 | 0.981 |
| Naive estacional | −0.026 | 1.000 | 0 | 0 | 5 | 0.582 |
| STL+Ridge corregido | 0.109 | 0.410 | 83 | 54 | 70 | 0.792 |

HECHO. Integridad: n = n_pares en las 595 celdas; el flag de colapso coincide
con la auditoría en 595/595. Todas las salidas están registradas con SHA-256
en `evidence/paper_a/manifests/provenance_manifest.csv` (53 filas;
`scripts/25_register_v2_manifest.py --check` sale con 0). `pytest tests`:
33 pasan.
HECHO. El término de Murphy «irreducible» pasa a llamarse «residual
(1−ρ²)σ²» en scripts 07 y de figura.

## 2. Salvedades abiertas

1. N6 (HECHO, no corregido). El STL se ajusta sobre el índice de
   observaciones, no sobre el calendario: los huecos desplazan la fase
   semanal. Fracción de días sin dato por estación: mediana 5.0 %, máximo
   19.6 %. RECOMENDACIÓN: declararlo como limitación; corregirlo exigiría
   imputación y otra reejecución.
2. HECHO. La auditoría de consistencia marca como «riesgo» cualquier aparición
   de «21» (p. ej. «2021», «1--21»): son falsos positivos del patrón, no del
   texto. Las coincidencias reales son las de «14/14» y la cifra de recall de
   STL (línea 260 de `paper_a_ems.tex`).
3. HECHO. `audit_consistency.py` elige `paper_a.tex` como manuscrito
   principal; las mismas coincidencias aparecen en `paper_a_ems.tex` y en
   `submission_package/ems/`. PENDIENTE (Fase 2): fijar qué fichero es la
   fuente única.
4. HECHO. SARIMA: DM significativo en 43/119 celdas por el menor n (106);
   Ridge tiene 1 DM no calculable en fechas comunes.

## 3. Cambios que implicará la Fase 2 (no ejecutados)

RECOMENDACIÓN, para tu decisión:

- Reencuadrar el mensaje central según D1: el skill frente a persistencia
  certifica pronósticos que, desde h≈4, han convergido a la climatología.
- Sustituir la lectura «α≈ρ²» por la identidad α=(ρ+δ)² y comentar el
  contraste Ridge/HGB.
- Reescribir la sección de excedencias (cifras STL, umbral 50 µg/m³,
  percentiles con historia de entrenamiento).
- Usar la muestra v2 como tabla principal; IC por bloques y sensibilidad
  de umbral como robustez (material suplementario).
- Declarar como limitaciones: N6, la sensibilidad BH y el n reducido de
  SARIMA.

## 4. Decisión que necesito

¿Apruebas los resultados de la Fase 1 como base para reescribir el manuscrito
en la Fase 2?
