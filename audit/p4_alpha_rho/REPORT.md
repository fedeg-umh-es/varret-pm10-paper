# P4 · Tarea 1.2 — Relación entre variance retention y correlación

Fecha: 2026-12-14. Script: `scripts/17_alpha_rho_relation.py`. Entrada: `evidence/paper_a/aggregates/murphy_decomposition_all_stations.csv` (595 celdas de modelo + 119 de persistencia). Decisión de encuadre: D1 opción (b) (`docs/decisiones_p4.md`).

## Identidad

A partir de la descomposición de Murphy:

α = σ_f²/σ_o² = (ρ + δ)², con δ = (σ_f − ρσ_o)/σ_o = √α − ρ.

- δ²σ_o² es exactamente el término de sesgo condicional de Murphy.
- β = ρ/√α es la pendiente de la regresión de y sobre ŷ (fiabilidad).
- Un pronóstico condicionalmente insesgado (δ = 0, β = 1), como el óptimo en MSE, tiene α = ρ². Por tanto, bajo esa condición, α < 0,5 cuando ρ² < 0,5.

HECHO: las cuatro identidades se cumplen con error ≤ 6·10⁻¹³ (`identity_checks.csv`). El término `irreducible_sq` es exactamente σ_o²(1−ρ²), es decir, el término de falta de asociación, no un error irreducible.

## Resultados (HECHO)

| Modelo | α mediana | ρ² mediana | δ mediana | β mediana | Sesgo condicional / MSE | corr(α, ρ²) | Celdas con ρ < 0,707 |
|---|---|---|---|---|---|---|---|
| HGB | 0,151 | 0,043 | 0,162 | 0,559 | 2,7 % | 0,971 | 119/119 |
| Ridge | 0,087 | 0,062 | 0,050 | 0,837 | 0,3 % | 0,970 | 119/119 |
| SARIMA | 0,095 | 0,056 | 0,081 | 0,715 | 1,1 % | 0,817 | 116/119 |
| Seasonal naive | 1,000 | 0,026 | 0,835 | 0,161 | 41,8 % | −0,217 | 119/119 |
| STL+Ridge | 1,399 | 0,042 | 0,978 | 0,173 | 15,3 % | 0,668 | 119/119 |
| Persistencia | 0,998 | 0,039 | 0,787 | 0,199 | 39,2 % | 0,091 | 119/119 |

Por horizonte (`summary_by_model_horizon.csv`):
- Ridge tiene β entre 0,76 y 0,92 en todos los horizontes y |δ| < 0,1 en 12–15 de 17 estaciones.
- La β de HGB cae de 0,88 (h=1) a 0,41 (h=7): HGB es cada vez más sobredisperso respecto al óptimo en MSE.

Figura: `figure_alpha_vs_rho2.pdf` / `.png`.

## Interpretación

1. INFERENCIA: en Ridge y SARIMA, α es prácticamente ρ² más un pequeño término. El "colapso" es la firma esperable de un pronóstico próximo al óptimo en MSE con correlación baja. En 592 de 595 celdas, ρ² < 0,5. Las tres excepciones corresponden a SARIMA en h=1 (08019028_10_M, 22125001_10_M y Zarra EMEP). Bajo α = ρ², el umbral de colapso se alcanzaría en esas 592 celdas.
2. INFERENCIA: HGB retiene más varianza de la que justifica su correlación (β ≈ 0,4–0,6 en h ≥ 3). Esa varianza adicional no es señal: es sobredispersión que penaliza el MSE. Concuerda con la tarea 1.1, donde HGB queda por debajo de la climatología en h ≥ 4 y Ridge ligeramente por encima. Consecuencia para el artículo: α por sí sola no distingue entre varianza útil y ruido, y debe leerse junto a ρ (o β).
3. INFERENCIA: los modelos que conservan varianza (persistencia, seasonal naive, STL+Ridge) lo consiguen con β ≈ 0,16–0,20. Su varianza es en gran medida no condicionada a la observación, de ahí sus FAR altas.
4. RECOMENDACIÓN para la Fase 2:
   - presentar la tríada (α, ρ, β), o equivalentemente (α, ρ, δ), como lectura diagnóstica;
   - reformular el umbral α < 0,5 como referencia frente a α = ρ²;
   - renombrar el término "irreducible" de la figura de Murphy como término de falta de asociación.

## Pendiente

- Comprobar en la bibliografía, con DOI, el origen de la identidad (Murphy 1988, Murphy y Winkler) antes de citarla. No se ha añadido ninguna referencia.
