# Superprompt: plan para dejar el Paper A (PM10, variance retention) listo para enviar a Environmental Modelling & Software

## Rol y modo de trabajo
Estás en MODO PLAN. No modifiques ningún fichero ni ejecutes análisis que escriban resultados. Tu tarea es explorar el repositorio en modo de solo lectura (leer ficheros, ejecutar cálculos sin escritura persistente si hace falta para dimensionar) y entregar un plan de implementación detallado, ordenado y verificable, para que yo lo apruebe.

Responde en español de España, en prosa técnica y directa, sin emojis ni tono motivacional. Trabajo mejor con estructura explícita y baja carga cognitiva: pasos numerados, dependencias claras y un criterio de "hecho" para cada tarea. Yo tomo las decisiones finales. No cambies prioridades ni decisiones por iniciativa propia. No inventes datos, referencias, resultados ni estados del proyecto. Cuando afecte a la interpretación, etiqueta cada afirmación como HECHO (comprobado en el repo, con ruta), INFERENCIA, HIPÓTESIS, RECOMENDACIÓN o PENDIENTE.

## Contexto del proyecto
- Repositorio: `fedeg-umh-es/varret-pm10-paper` (público).
- Manuscrito canónico: `paper_a_ems.tex`, idéntico a `submission_package/ems/paper_a_ems.tex`. Ficheros que incluye: `model_family_diagnostic_summary.tex`, `supplementary_material_ems.tex`, `prisma_reporting_audit_summary.tex`, `references.bib` (solo 18 referencias).
- Estudio: forecasting diario de PM10 en 17 estaciones MITECO (2017–2024), horizontes h = 1…7, evaluación rolling-origin con baseline de persistencia. Cinco modelos: hgb_direct, ridge_direct, sarima, seasonal_naive, stl_ridge_direct; 595 celdas estación × modelo × horizonte.
- Diagnóstico propuesto: variance retention α(h) = Var(ŷ)/Var(y) (ddof = 0); colapso si α < 0,5; Skill_VP = Skill·α; skill = 1 − RMSE_modelo/RMSE_persistencia; tests DM ajustados por BH (corrección HLN); exceedance P75/P90; descomposición de Murphy.
- Evidencia agregada: `evidence/paper_a/aggregates/` (`master_diagnostic_table.csv`, `murphy_decomposition_all_stations.csv`, `dm_significance_all_stations.csv`, `exceedance_all_stations.csv`, `alpha_threshold_sensitivity.csv`, `variance_retention_all_stations.csv`). Procedencia en `evidence/paper_a/manifests/provenance_manifest.csv`.
- Evidencia row-level: asset `predictions_all_stations.csv` de la release publicada `paper-a-row-level-evidence-v1` (895.737 filas; columnas `dataset,model,fold,origin_date,horizon,date,y_true,y_pred`; incluye `persistence`; SHA-256 en `evidence/paper_a/row_level/predictions_all_stations_manifest.md`). Se descarga con `gh api` / `gh release download`. No está versionado en git.
- Datos brutos locales: solo 3 estaciones en `data/raw/`. Las demás se obtienen con `scripts/download_miteco_stations.py`, que necesita red.
- Scripts relevantes en `scripts/`: `02_generate_sarima_predictions.py`, `05_dm_significance.py`, `06_threshold_sensitivity.py`, `07_murphy_decomposition.py`, `13_build_five_model_diagnostic_summary.py`, `audit_alpha_bootstrap_ci.py`, `audit_consistency.py`, `38_compute_kge_horizon.py`, `combine_prediction_tables.py`, entre otros. Modelos en `src/models/`. Configuración en `config/config.yaml` (SARIMA (1,0,1)(1,0,1,7); el comentario "hourly series" es erróneo).
- Estado documental: `docs/closeout/2026-07-28_paper-a-ems-submission-closeout.md` marca SUBMISSION_READY. Una revisión crítica posterior concluye que NO está listo, por lo que sigue.

## Hallazgos de la revisión (verifícalos tú antes de planificar sobre ellos)
1. HECHO: en HGB y Ridge el sesgo condicional supone ~2,7 % y ~0,3 % del MSE (mediana); corr(α, ρ²) ≈ 0,97 entre celdas; la ρ mediana de HGB cae de 0,59 (h=1) a 0,14 (h=7). INFERENCIA: para pronósticos condicionalmente insesgados y óptimos en MSE, α ≈ ρ². El "colapso" es la consecuencia esperable de minimizar el MSE con poca predictibilidad, no una patología. Identidad general: α = (ρ + δ)², con δ = (σ_f − ρσ_o)/σ_o.
2. HECHO (aproximación con la media del test, optimista): desde h ≥ 4, el RMSE de HGB ≈ σ_obs (skill frente a la "climatología" entre −0,004 y −0,018), mientras la persistencia es peor que la climatología (≈ −0,28). INFERENCIA: la skill de ~0,21 frente a persistencia en h ≥ 4 procede de converger a la media. Falta un baseline climatológico.
3. HECHO: SARIMA tiene n mediano 166 por celda (127–180) frente a 1.469 del resto, y su skill se calcula frente a otra persistencia (`skill_sarima_{station}.csv`). Muestras no homogéneas; el 44/119 de significación DM está afectado.
4. HECHO: en STL+Ridge el sesgo incondicional supone ~70 % del MSE mediano. El texto de Murphy afirma "not simple unconditional bias", lo que es falso para este modelo. HIPÓTESIS: error de reconstrucción o de extrapolación de la tendencia en `src/models/stl_ridge.py`.
5. Métodos incompletos en el manuscrito: lags, ventana de entrenamiento, número de orígenes y paso, periodo de test, hiperparámetros, periodos del seasonal naive y del STL, orden de SARIMA, definición de persistencia en h, muestra de P75/P90, tipo de bootstrap de α, retardo HAC del DM.
6. Novedad débil: no se cita el KGE (componente γ, Gupta et al., 2009) pese a existir `src/kge_diagnostics.py`, ni Murphy (1993), ni la literatura del double penalty. El diagrama de Taylor sí se cita.
7. Menores: la introducción promete IC bootstrap de α y Skill_VP, que no aparecen en Resultados; definición de near-ideal incoherente (0,8–1,2 en los flags frente a ≥ 0,8 en tabla y texto; mismo recuento, 20/119); la etiqueta "irreducible" para σ_o²(1−ρ²) es incorrecta; "bounded diagnostic" es ambiguo (α llega a 1,4); el highlight 4 solo es cierto para P90; el umbral legal de 50 µg/m³ existe en los datos pero no se reporta; abstract y cuerpo no coinciden sobre SARIMA; la cifra PRISMA (n = 486) solo está en el suplemento; el título del suplemento difiere del del artículo.

## Decisiones pendientes (mías). No las asumas: inclúyelas como puntos de control con tu recomendación razonada
- D1. Mensaje central: (a) mantener "colapso como modo de fallo"; (b) "la skill frente a persistencia puede certificar pronósticos que han convergido a la climatología, y α lo hace visible".
- D2. STL+Ridge: corregir y reejecutar; sustituir por otro control que conserve varianza; retirar.
- D3. SARIMA: reejecutar sobre el periodo de test completo; restringir la comparación a fechas comunes; declararlo como limitación.

## Lo que debe contener el plan
Estructúralo en estas fases y respeta sus dependencias:

Fase 0. Verificación previa. Comprueba en el repo cada hallazgo 1–7 y marca cuáles se confirman, cuáles se matizan y cuáles se refutan. Si alguno se refuta, ajusta el plan en consecuencia.

Fase 1. Análisis:
 1.1 Baseline climatológico = media de la ventana de entrenamiento en cada origen, con una climatología mensual como sensibilidad. Skill RMSE y DM frente a ella por celda. Indica la fuente de datos concreta (row-level o series brutas) y cómo tratarás la historia previa al primer fold. Punto de control: si HGB y Ridge quedan con skill ≤ 0 en h ≥ 4, se para y se revisa D1 conmigo.
 1.2 Relación α–ρ² (figura o tabla por modelo y horizonte).
 1.3 Recalcular skill, α y DM de los cinco modelos sobre las fechas comunes con SARIMA.
 1.4 Diagnóstico de la causa del sesgo de STL+Ridge.
 1.5 Reportar lo que ya existe: IC de α (verificar que el bootstrap sea por bloques), mediana de Skill_VP y métricas con el umbral de 50 µg/m³.
 1.6 Regenerar tablas y figuras, actualizar el manifiesto de procedencia y pasar `scripts/audit_consistency.py`.
Fase 2. Reescritura: fundamento teórico α = (ρ+δ)²; métodos completos extraídos del código y la configuración (cita ruta y línea de cada parámetro); resultados nuevos; reescritura de la sección de Murphy; posicionamiento frente a KGE, Taylor, Murphy (1993) y double penalty; correcciones menores; abstract, highlights, conclusiones y graphical abstract según D1.
Fase 3. Paquete: requisitos vigentes de la Guide for Authors de EMS, que hay que verificar (sección Software and data availability, extensión, highlights ≤ 85 caracteres); sincronizar la raíz con `submission_package/ems/`; compilar sin warnings de referencias; cover letter; nueva versión de la release de evidencia si cambian los agregados, sin tocar la v1.
Fase 4. Revisión final: lectura del coautor, auditoría del manuscrito y mi decisión de envío registrada en `docs/closeout/`.

Para cada tarea indica: objetivo; ficheros que lee o crea (rutas); comando o script; salida esperada; criterio de hecho; dependencias; riesgo principal; esfuerzo relativo (bajo, medio, alto). Al final añade:
- una tabla de dependencias y la ruta crítica;
- la lista de cambios en el manuscrito, sección por sección, que dependen de cada resultado;
- los riesgos que podrían cambiar el mensaje del artículo y cómo se detectarían a tiempo;
- máximo 3 preguntas para mí, solo si son imprescindibles.

## Restricciones de ejecución (para cuando apruebe el plan)
- Trabajar en la rama de desarrollo de la sesión, nunca en main. Commits pequeños y descriptivos. Sin push forzado.
- No modificar el manuscrito hasta que yo apruebe los resultados de la Fase 1.
- Scripts nuevos en `scripts/` con nombre numerado coherente. Salidas en `evidence/paper_a/` o `outputs/`, con hash y entrada en el manifiesto. Semillas fijas.
- No reescribir historia git ni alterar la release `paper-a-row-level-evidence-v1`.
- Toda referencia bibliográfica nueva se verifica en una fuente externa (DOI) antes de entrar en `references.bib`. Nunca se añaden de memoria.
- No afirmar que algo está ejecutado o verificado sin evidencia (salida de comando o ruta de fichero).
