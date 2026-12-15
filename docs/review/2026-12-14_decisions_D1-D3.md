# Paper A (EMS) — Registro de decisiones D1–D3

Fecha: 2026-12-14. Decisor: Federico García Crespi (autor de correspondencia).
Contexto: plan de preparación para el envío a EMS, Fase 0 completada (`docs/review/2026-12-14_phase0_verification.md`, PR #26).
Confirmadas por el autor el 2026-12-14, en la sesión de trabajo, sobre las recomendaciones del plan.

| Decisión | Opción elegida | Fundamento (resumen) |
|---|---|---|
| D1. Mensaje central | (b) La skill frente a persistencia puede certificar pronósticos que han convergido a la climatología, y α lo hace visible. | α ≈ ρ² en HGB y Ridge (corr 0,97; sesgo condicional ≤ 3 % del MSE): el colapso es la consecuencia esperable de minimizar el MSE con poca predictibilidad. La persistencia es peor que la climatología en h ≥ 2. |
| D2. STL+Ridge | Corregir y reejecutar. | El defecto está localizado (`src/models/stl_ridge.py:57,100`, el nivel se cuenta dos veces). Las series brutas están disponibles y verificadas (17/17). |
| D3. SARIMA | Restringir la comparación a fechas comunes y declararlo como limitación. | Es viable con datos row-level y no cambia la conclusión cualitativa (colapso 113/119 en fechas comunes). Reejecutar SARIMA queda como opción no elegida. |

Punto de control vigente (del plan): si en 1.1 HGB y Ridge quedan con skill mediana ≤ 0 frente a la climatología en h ≥ 4, se para y se revisa D1 con el autor.

Restricción vigente: el manuscrito no se modifica hasta que el autor apruebe los resultados de la Fase 1.

## Aprobación de la Fase 1 (registro)

- 2026-12-15: Fede aprueba los resultados de la Fase 1
  (`docs/review/2026-12-14_phase1_results.md`, commit 4194144) como base para
  la reescritura del manuscrito (Fase 2). Respuesta literal: «Si».
- Fuente canónica del manuscrito para la Fase 2:
  `submission_package/ems/paper_a_ems.tex` (commit 05ac70b la declara
  canónica); la copia de la raíz se sincroniza después de cada cambio.

## Aprobación de la Fase 2 (registro)

- 2026-12-15: Fede aprueba el texto de la Fase 2
  (`docs/review/2026-12-15_phase2_rewrite_report.md`, commit 2b576ca).
  Respuesta literal: «Apruebo; mantén título y Skill_VP, sigue con Fase 3».
- Título: se mantiene. Skill_VP: se mantiene como resumen descriptivo.
- Sin decisión explícita: redacción de agradecimientos (IA y código) y citas
  sin DOI (Directiva 2008/50/CE, Cleveland et al. 1990). Siguen PENDIENTES.

## Decisiones de la Fase 3 (registro)

- 2026-12-15: SARIMA y STL se desarrollan en el abstract («Desarrolla SARIMA y STL en el abstract»).
- 2026-12-15: la declaración de IA se mantiene con la redacción actual («Mantén la declaración de IA tal como está»).
