# Paper A · P4 · Cierre técnico de la Fase 1

14 de diciembre de 2026. Paquete para revisión del autor. Decisiones D1, D2 y D3 e intervalos de α en [el registro](../../docs/decisiones_p4.md). La revisión de la Fase 1 precede a la reescritura del manuscrito de EMS.

## Resultados para revisar

La [tabla principal](tables/four_model_diagnostic_summary.csv) usa 119 celdas por modelo y los calendarios de cada evaluación congelada. Para SARIMA, skill usa la persistencia emparejada de su evaluación histórica de 2018–2024. DM usa el solape con la persistencia exportada para 2020–2024. La [sensibilidad común](tables/sarima_common_summary.csv) empareja fechas exactas de los cuatro modelos y persistencia en la intersección congelada de la tarea 1.3, que incluía también STL+Ridge histórico. Usa 81–125 pares por estación y horizonte (mediana 106). Los p-valores se ajustaron de nuevo por estación dentro de la familia de cuatro modelos en cada análisis. La calibración de DM en la secuencia irregular de orígenes del soporte común queda sin verificar.

| Modelo | Skill mediana histórica | α mediana histórica | DM favorable histórico | Skill en fechas comunes | α en fechas comunes | DM favorable en fechas comunes |
|---|---:|---:|---:|---:|---:|---:|
| HGB | 0,205 | 0,151 | 111 | 0,193 | 0,181 | 26 |
| Ridge | 0,219 | 0,087 | 117 | 0,212 | 0,090 | 32 |
| SARIMA | 0,208 | 0,095 | 43 | 0,210 | 0,068 | 31 |
| Seasonal naive | −0,026 | 1,000 | 5 | −0,041 | 1,021 | 0 |

DM favorable significa p ajustado < 0,05 y menor pérdida cuadrática que persistencia. En fechas comunes, los denominadores definidos para DM son 119, 118, 119 y 102 en el orden de la tabla. Los recuentos todavía incluyen los mismos estadísticos DM calculados en la tarea 1.3, con el ajuste por multiplicidad correspondiente a la familia aprobada.

A h ≥ 4, la skill mediana frente a la [climatología móvil de 365 días](tables/climatology_support.csv) es −0,006 en HGB, +0,019 en Ridge y +0,011 en SARIMA (68 celdas por modelo). Para este contraste se conserva el calendario de la tarea 1.1. El ajuste BH se hizo por estación y variante climatológica.

La [tabla α, ρ y β](tables/alpha_rho_beta_by_cell.csv) y su [figura](figures/alpha_rho2_four_models.pdf) leen conjuntamente amplitud, asociación y fiabilidad lineal. La identidad α = (ρ + δ)² se verifica en las 595 celdas de los cuatro modelos más persistencia. Se mantiene la corrección de las tres celdas SARIMA en h=1 con ρ² ≥ 0,5. El término σ² observado por (1 − ρ²) se rotula como *Lack of association* en la [figura de Murphy](figures/figure_murphy_decomposition.pdf).

Los [resultados con PM10 > 50 µg/m³](tables/fixed_50_by_cell.csv) incluyen recuentos de casos, eventos y alarmas. Los intervalos históricos de α se conservan en [la auditoría de la tarea 1.5](../p4_existing_diagnostics/REPORT.md). Las bandas y barras de dispersión de los perfiles muestran el IQR entre celdas.

## Control de consistencia

Se regeneraron nueve figuras PDF, una versión PNG y sus tablas de origen. El [manifiesto](provenance_manifest.json) registra la procedencia y los hashes SHA-256 de los activos. Se reutilizó el generador auditado del PR #25 para el núcleo de cuatro modelos. El [control de consistencia](consistency_report.md) comprueba las 476 celdas y las claves de la sensibilidad y localiza en el manuscrito de EMS los pasajes que aún describen cinco modelos, STL+Ridge o la etiqueta antigua de Murphy.

```bash
python scripts/20_build_p4_phase1.py --out-dir outputs/p4_phase1
python scripts/audit_consistency.py --phase1 outputs/p4_phase1 \
  --manuscript submission_package/ems/paper_a_ems.tex
```
