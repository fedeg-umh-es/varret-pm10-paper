# Paper A (EMS) — Fase 0: verificación de la revisión crítica

Fecha: 2026-12-14. Rama: `fedeg/awesome-lamport-2r6vd2`.
Estado: Fase 0 completada. **No se ha modificado el manuscrito, ni los agregados v1, ni la release `paper-a-row-level-evidence-v1`.**

Etiquetas: HECHO (comprobado, con ruta), INFERENCIA, HIPÓTESIS, RECOMENDACIÓN, PENDIENTE.

## Reproducción

```bash
pip install -r requirements-reproduction.txt
# asset de la release v1 (REST; gh release download usa GraphQL y no está disponible en este entorno)
gh api -H "Accept: application/octet-stream" \
  repos/fedeg-umh-es/varret-pm10-paper/releases/assets/493006910 > predictions_all_stations.csv
python -I scripts/16_phase0_verification.py --predictions predictions_all_stations.csv
python -I scripts/fetch_miteco_daily_pm10.py --download-dir <dir_vacio_fuera_del_repo> \
  --predictions predictions_all_stations.csv
```

Salidas en `evidence/paper_a/phase0/` (hash en `evidence/paper_a/manifests/provenance_manifest.csv`).
HECHO: dos ejecuciones de `16_phase0_verification.py` producen ficheros con SHA-256 idénticos (determinista).
HECHO: `pytest tests/` → 21 passed con las versiones de `requirements-reproduction.txt` (Python 3.13).

## 0.1 Verificación de hallazgos

Fuente común: asset v1, SHA-256 `2551b3a2…ef823`, 895.737 filas (HECHO, `phase0_summary.json:input`).
Control de coherencia: α y n recalculados desde row-level coinciden con `master_diagnostic_table.csv` (diferencia máxima 9·10⁻¹⁶ y 0); la skill de los cuatro modelos no-SARIMA también (4·10⁻¹⁶).

| # | Veredicto | Evidencia (HECHO salvo indicación) |
|---|---|---|
| H1 | Confirmado | Cuota mediana de sesgo condicional en el MSE: HGB 2,67 %, Ridge 0,26 %. corr(α, ρ²): HGB 0,971, Ridge 0,970, SARIMA 0,817. ρ mediana de HGB: 0,592 (h=1) → 0,138 (h=7). Identidad α = (ρ+δ)²: error máximo 7·10⁻¹⁶. `phase0_summary.json:H1_*`, `phase0_model_horizon_medians.csv`. |
| H2 | Confirmado, con matiz | Skill frente a la media del test (cota optimista) de HGB en h=4..7: −0,004 a −0,018; persistencia −0,28 a −0,30. Proxy con media expansiva desde 2020 (evaluación ≥ 2021): HGB −0,002 a −0,018 (positiva en el 32 % de las celdas h ≥ 4); Ridge +0,012 a +0,024 (84 %); SARIMA −0,005 a +0,015 (60 %). `phase0_expanding_climatology_skill_medians.csv`. INFERENCIA: el punto de control de 1.1 probablemente se activará para HGB y no para Ridge. |
| H3 | Confirmado y agravado | SARIMA: 1 origen cada 14 días (mediana del salto 14 d), orígenes 2018-01-04..2024-12-29, n por celda 127–180 (mediana 166) frente a 1.118–1.731 (mediana 1.469) del resto. En v1 su skill usa n=166 frente a su propia persistencia, pero su DM usa `n_pairs`=106 frente a la persistencia row-level: skill y DM sobre muestras distintas. En fechas comunes (n mediana 106, mínima 81): skill mediana 0,210, α 0,068, colapso 113/119 (HGB 112, Ridge 112). `phase0_common_dates_cells.csv`. INFERENCIA: la conclusión cualitativa sobre SARIMA no cambia. |
| H4 | Confirmado; causa identificada | `src/models/stl_ridge.py:57` (`residual = y - stl.seasonal`, conserva tendencia y nivel) y `:100` (suma el valor bruto y(t+h−7), que contiene el nivel). Sesgo medio / media de la estación: mediana 1,015, es decir, el nivel se cuenta dos veces. Cuota del sesgo incondicional en el MSE: 0,70. El componente residual aislado (STL+Ridge − seasonal naive) tiene α de 0,392 (h=1) a 0,034 (h=7) y skill de 0,003 a 0,232. `phase0_stl_by_horizon.csv`. INFERENCIA: corregido, STL+Ridge colapsará como Ridge. |
| H5 | Confirmado | Todos los parámetros son localizables: `phase0_code_anchors.csv` (fichero:línea). `config/config.yaml` describe otro diseño (horario, LightGBM, LSTM) y no es la fuente de verdad. |
| H6 | Confirmado | `references.bib`: 18 entradas; no hay Gupta/Kling, Murphy 1993 ni double penalty; Taylor 2001 se cita. |
| H7 | Confirmado | Bootstrap de α i.i.d. (`src/diagnostics/variance.py:70`); IC cruzando 0,5: HGB 10, Ridge 10, SARIMA 16. Near-ideal: 0,8–1,2 en código (`variance.py:45`) frente a "≥ 0,8" en el texto; el recuento coincide (20/119, seasonal naive). "Irreducible" en `scripts/07_murphy_decomposition.py:46` y en `paper_a_ems.tex`. α máximo 1,98 (STL), 1,31 (seasonal naive). Highlight 4: recall medio en h ≥ 3, P75 HGB 0,206 y Ridge 0,135 (falso); P90 0,023 y 0,013 (cierto). Umbral de 50 µg/m³: tasa base 1,7 %; recall HGB 0,7 %, Ridge 1,7 %, persistencia 7,7 %. "486" no aparece en el cuerpo. El título del suplemento difiere del del artículo. |

Hallazgos nuevos (HECHO):

- **N1.** El seasonal naive es y(t+h−7) (`src/models/seasonal_persistence.py:20`; coincidencia del 100 % con los valores disponibles) y en h=7 es idéntico a la persistencia (100 % de las filas). Esto explica su skill 0,000 en h=7 y los 18 p-valores DM vacíos.
- **N2.** Los umbrales P75/P90 son percentiles expansivos de las `y_true` de la tabla de predicciones, con historia desde 2020 y mezclada con filas de SARIMA desde 2018 (`scripts/03_exceedance_analysis.py:43,63`), no de la serie de entrenamiento.
- **N3.** La familia BH es cada estación (35 tests, `scripts/05_dm_significance.py:105`); el HAC es rectangular con h−1 retardos (`:34`); el p-valor es bilateral con t(n−1) (`:44`). Nada de esto se declara en el manuscrito.
- **N4.** `paper_a_ems.tex` en la raíz hace `\input{supplementary_material_ems.tex}`, pero ese fichero solo existe en `submission_package/ems/`. En el contenedor no hay LaTeX instalado (PENDIENTE para la Fase 3).
- **N5.** Las filas 9, 10, 11 y 13 de `provenance_manifest.csv` (preexistentes) tienen 14 campos por comas sin comillas, y `pandas.read_csv` falla. No se ha corregido; RECOMENDACIÓN: corregirlo en 1.6.

## 0.2 Entorno

HECHO: dependencias instaladas desde `requirements-reproduction.txt` (statsmodels 0.14.6, scikit-learn 1.8.0, pandas 2.3.3, numpy 2.4.2, scipy 1.17.1); 21/21 tests pasan.
PENDIENTE: LaTeX (texlive en el contenedor u Overleaf) en la Fase 3.

## 0.3 Series brutas de las 17 estaciones — desbloqueado

HECHO: los patrones de URL de `scripts/download_miteco_stations.py` redirigen a la página 404 de MITECO. Las páginas anuales "Datos oficiales" de MITECO (2017–2024) ofrecen ZIP diarios con otros nombres; quedan fijados en `scripts/fetch_miteco_daily_pm10.py`.
HECHO: las 14 series de MITECO más las 3 locales (`data/raw/`) coinciden **exactamente** con `y_true` row-level en todas sus fechas (0 fechas ausentes, 0 discrepancias de valor; 17/17). Hashes de ZIP y de series en `evidence/paper_a/phase0/raw_series_manifest.csv`. Una segunda descarga independiente dio los mismos hashes de ZIP.
HECHO: todas las series empiezan el 2017-01-01, salvo Alcanar Montecarlo (`43004006_10_M`), que empieza el 2018-03-27.
HECHO: los recuentos de las 3 estaciones locales (2.350, 2.679, 2.804) coinciden con los del manuscrito.
Las series reconstruidas se escriben en `data/raw/stations/` (ignorado por git); su integridad queda fijada por hash.

Consecuencias para el plan (INFERENCIA):
- 1.1 puede usar la variante principal (climatología con historia desde 2017).
- D2 = "corregir y reejecutar" es técnicamente viable.
- D3 = "reejecutar SARIMA" también lo es, aunque sigue siendo la opción más costosa.

## Pendiente de decisión (Fede)

- D1, D2 y D3 siguen abiertas. Recomendaciones del plan: D1 (b); D2 corregir y reejecutar; D3 fechas comunes más limitación declarada.
- Arranque de la Fase 1 (1.1, 1.2, 1.3 y 1.5 no dependen de D2; 1.4 sí).
