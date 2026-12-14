# Registro de decisiones — fase P4 (preparación del envío a EMS)

Referencia: `docs/superprompt_plan_envio_ems.md`.

| Id | Fecha | Decisión | Base | Fuente |
|---|---|---|---|---|
| D1 | 2026-12-14 | Mensaje central (opción b): "la skill frente a persistencia puede certificar pronósticos que han convergido a la climatología, y α lo hace visible". | `audit/p4_climatology_baseline/REPORT.md` (tarea 1.1) | Aprobada por el autor en la sesión de Claude Code del 2026-12-14. |
| D2 | 2026-12-14 | Retirar STL+Ridge del análisis principal por el defecto de reconstrucción. Conservar su evidencia histórica y usar seasonal naive como control de retención. | `outputs/p4_existing_diagnostics/REPORT.md` (tarea 1.4). | Aprobación del autor en Codex del 2026-12-14. |
| D3 | 2026-12-14 | Mantener SARIMA en el análisis descriptivo sobre su calendario original, indicando su cobertura. Usar las fechas comunes como análisis de sensibilidad para la comparación con los demás modelos. | `outputs/p4_sarima_common_support/REPORT.md` (tarea 1.3). | Aprobación del autor en Codex del 2026-12-14. |
| IC de α | 2026-12-14 | Conservar los intervalos históricos en la auditoría. Presentar estimaciones puntuales e IQR descriptivos entre celdas en el análisis principal. | `outputs/p4_existing_diagnostics/REPORT.md` (tarea 1.5). | Aprobación del autor en Codex del 2026-12-14. |
