# Comparación de los dos manuscritos de Paper A

Fecha: 2026-12-15. Solo lectura de `main`; no se ha fusionado nada.

- **Rama** = `fedeg/awesome-lamport-2r6vd2` (PR #26), `submission_package/ems/paper_a_ems.tex` tras el commit de esta revisión.
- **Main** = `origin/main` en 984a996 (PR #25 y #27 fusionados), `submission_package/ems/paper_a_ems.tex`, con `docs/decisiones_p4.md` y `docs/closeout/pce_climatology_2026-12-14.md`.

## 0. Conclusión

HECHO. Las dos líneas parten de los mismos hallazgos de auditoría y comparten el mensaje central (D1 opción b), pero **difieren en tres decisiones metodológicas y en la revista de destino**:

1. STL+Ridge: la rama lo corrige y lo reejecuta; main lo excluye.
2. Referencia climatológica: la rama usa la media expansiva desde el inicio de la serie; main, la media móvil de 365 días.
3. Incertidumbre de α: la rama usa bootstrap estacionario; main da solo estimaciones puntuales e IQR descriptivos.
4. Revista: la rama prepara el envío a EMS; el cierre de main elige *Physics and Chemistry of the Earth* (PCE) y dice que `submission_package/ems/` «es un borrador anterior y no es el paquete de envío para PCE».

HECHO. Las dos líneas registran decisiones D1–D3 con los mismos identificadores y la misma fecha (2026-12-14), aprobadas en sesiones distintas (Claude Code y Codex). D1 coincide; D2 y D3 no.

INFERENCIA. Las cifras centrales coinciden en lo esencial; las diferencias proceden del soporte de fechas y de la referencia elegida, no de errores. La decisión pendiente es sobre todo editorial (revista) y de alcance (cuatro o cinco comparadores).

## 1. Decisiones registradas

| Tema | Rama (`docs/review/2026-12-14_decisions_D1-D3.md`) | Main (`docs/decisiones_p4.md`) |
| --- | --- | --- |
| D1 mensaje central | Opción b: la skill frente a persistencia puede certificar pronósticos que han convergido a la climatología | Idéntica |
| D2 STL+Ridge | Corregir el doble conteo de nivel y reejecutarlo desde las series brutas | Retirarlo del análisis principal; conservar su evidencia histórica |
| D3 SARIMA | Comparación principal en fechas comunes con persistencia; se declara como limitación | Análisis descriptivo en su calendario original; fechas comunes como sensibilidad |
| IC de α | Bootstrap estacionario (Politis–Romano), L = max(h, n^1/3) | IC históricos solo en la auditoría; en el texto, puntos e IQR |
| Revista | EMS | PCE (cierre del 2026-12-14) |
| Fase 2–3 | Aprobadas por Fede el 2026-12-15 | Manuscrito «pending author review» en los agradecimientos |

## 2. Encuadre y estructura del texto

| Aspecto | Rama | Main |
| --- | --- | --- |
| Título | Variance Retention: A Forecast-Verification Diagnostic for Skilful-but-Smoothed Point Forecasts of Daily PM10 (se mantiene por decisión tuya) | When persistence-relative skill approaches climatology: Variance retention in daily PM10 forecasts |
| Extensión de la fuente | 308 líneas, ~5180 palabras | 300 líneas, ~3940 palabras |
| Abstract | 145 palabras (EMS ≤ 150) | ~251 unidades (PCE ≤ 250 según una copia de 2025, no verificada) |
| Keywords | 7 | 7 |
| Highlights | 5 (71–82 caracteres) | 4 en el paquete EMS; 5 provisionales para PCE en el cierre |
| Teoría | Subsección 3.3: Murphy, α=(ρ+δ)², óptimo α=ρ², persistencia 2σ²(1−r_h) frente a climatología σ² | α=(ρ+δ)² y además la pendiente de calibración β=ρ/√α; el óptimo condicional tiene β=1 y α=ρ² |
| Tabla interpretativa (Tabla 1) | Se mantiene, reinterpretada | Eliminada |
| Skill_VP y near-ideal | Se mantienen como resumen descriptivo | Se mantienen como resumen descriptivo |
| Discusión | 5 subsecciones (convergencia a climatología, colapso esperado, no específico de ML, conservar varianza no basta, implicaciones operativas) + lista de prácticas de reporte | 2 subsecciones (qué establece la skill frente a persistencia; relación con otros diagnósticos) |
| Tono | Afirmativo, con cifras de robustez | Muy acotado («descriptive», «unverified», «no test of...») |

## 3. Métodos

| Elemento | Rama | Main |
| --- | --- | --- |
| Comparadores | 5: HGB, Ridge, SARIMA, seasonal naive, STL+Ridge corregido | 4: STL+Ridge excluido |
| Celdas | 595 | 476 |
| Climatología principal | Media expansiva de todas las observaciones ≤ origen, desde 2017; orígenes 2020–2024 | Media móvil de (t−365, t] con ≥ 180 observaciones; orígenes desde 2021 |
| Climatología de sensibilidad | Mensual expansiva | Expansiva |
| SARIMA | Restringido a fechas comunes con persistencia (n mediano 106) en todas las métricas | Soporte original (2018–2024, 166 pares de mediana) como principal; fechas comunes como sensibilidad |
| Familia BH | Por estación, 5 comparadores | Por estación y referencia, 4 comparadores |
| Excedencias | P75/P90 de la serie bruta ≤ origen (historia de entrenamiento) + 50 µg/m³ | P75/P90 de «observations available through each forecast origin» según el texto; INFERENCIA: los valores coinciden con los de v1, así que la definición efectiva puede ser distinta de la de la rama + 50 µg/m³ |
| Supuesto de disponibilidad | No se explicita | Párrafo explícito: el agregado diario del origen se considera disponible |
| Huecos | Limitación: seasonal naive y STL indexan por observación | SARIMA cuenta observaciones a través de huecos |

## 4. Cifras principales

| Cifra | Rama | Main | Comentario |
| --- | --- | --- | --- |
| Skill mediana vs persistencia HGB / Ridge / SARIMA | 0.205 / 0.219 / 0.210 (SARIMA en fechas comunes) | 0.205 / 0.219 / 0.208 (SARIMA en soporte original) | Iguales en HGB y Ridge |
| α mediana HGB / Ridge / SARIMA | 0.151 / 0.087 / 0.068 | 0.151 / 0.087 / 0.095 | Difiere solo SARIMA (soporte) |
| Colapso α < 0.5 | 118 / 118 / 113 de 119 | 118 / 118 / 110 de 119 | Ídem |
| Skill vs climatología, h ≥ 4 | Expansiva: 0.001 / 0.019 / «near zero» (SARIMA sin cifra en el texto) | Móvil 365 d: −0.006 / 0.019 / 0.011; expansiva: −0.008 / 0.014 / 0.008 | Coinciden en el signo salvo HGB, que está en torno a 0 en ambas |
| DM vs climatología, h ≥ 4 (mejor/peor) | HGB 11/5, Ridge 34/0, SARIMA 4/1 | HGB 4/6, Ridge 10/0, SARIMA 7/0 | Difieren mucho: otra referencia, otro periodo (2021–) y otra familia BH |
| DM vs persistencia (mejor) | 111 / 117 / 43 | 111 / 117 / 43 | Iguales |
| DM en fechas comunes | 25 / 31 / 29 | 26 / 32 / 31 | Difiere la familia BH (5 frente a 4 comparadores) |
| IC de α entero < 0.5 | 108 / 114 / 104 | No se reporta | Solo la rama |
| Recall P75 medio HGB / Ridge / SARIMA / persistencia | 24.6 / 18.6 / 12.8 / 38.4 % | 26.9 / 21.0 / 15.6 / 40.0 % | Distinta definición del percentil |
| 50 µg/m³ | Recall medio 0.7 / 1.7 / 2.2 % frente a 7.7 % de persistencia | Recall mediano 0; aciertos sumados 26/3045, 51/3045, 7/313 | Mismo mensaje con otra métrica |
| Calibración β | No se reporta | HGB 0.56, Ridge 0.84, SARIMA 0.72; HGB baja de 0.88 a 0.41 con el horizonte | Solo main |
| Cuota de sesgo condicional (Murphy) | HGB 2.7 %, Ridge 0.3 % | HGB 2.7 %, Ridge 0.3 %, SARIMA 1.1 % | Iguales |

## 5. Referencias

HECHO. Main: 23 entradas; rama: 24. Comunes: las 18 originales más murphy1993, gupta2009, gilleland2009 y benjamini1995.

- Solo en main: **murphy1992** (*Climatology, persistence, and their linear combination as standards of reference in skill scores*, Weather and Forecasting 7, 692–698, DOI 10.1175/1520-0434(1992)007<0692:CPATLC>2.0.CO;2). Es la referencia más directa para el argumento central. PENDIENTE: no la he verificado en Crossref.
- Solo en la rama: politis1994 (bootstrap estacionario) y mass2002 (doble penalización), ambas verificadas en Crossref.

## 6. Paquete y estado editorial

| Aspecto | Rama | Main |
| --- | --- | --- |
| Paquete | `submission_package/ems/` reconstruido, comprobado contra la guía EMS (PDF del 2026-12-15) | `submission_package/ems/` declarado borrador anterior; el envío a PCE se prepara en Overleaf, fuera del repositorio |
| Compilación | Script reproducible, 18 páginas, sin avisos | Según el cierre, compila sin errores en Overleaf (no verificado aquí) |
| Disponibilidad de datos | Sección EMS «Software and data availability» con todos los campos | Breve; incluye rutas internas (`outputs/p4_phase1/...`) |
| Declaración de IA | Sección propia con el título exigido por EMS, aprobada por ti | Dentro de agradecimientos: «The revised manuscript is pending author review» |
| Release de predicciones corregidas | Preparada; no publicada (`paper-a-row-level-evidence-v2` no existe) | No necesaria (STL excluido) |
| Release publicada | — | `paper-a-v1.1.0` (2026-12-14, sin ficheros adjuntos) |

## 7. Puntos fuertes de cada línea

**Rama**
- STL+Ridge corregido y verificado: reproduce v1 en modo `raw`, con diferencia máxima de 8.7·10⁻⁹. Responde mejor a un revisor que excluir el modelo.
- Intervalos de α que respetan la dependencia temporal.
- Una sola muestra coherente para SARIMA, sin mezclar soportes.
- Cumplimiento verificado de la guía EMS.

**Main**
- murphy1992 y la pendiente de calibración β: refuerzan el argumento sin cifras nuevas discutibles.
- Media móvil de 365 días: una referencia operativamente más natural, con la expansiva como sensibilidad.
- Supuesto de disponibilidad del agregado diario y advertencias sobre el denominador del FAR, ambos explícitos.
- Texto más corto y más prudente.

## 8. Opciones

A. **La rama como canónica (EMS).** Se fusiona `main` en la rama y los conflictos se resuelven con la versión de la rama. De main se incorporan: murphy1992 (tras verificarla), β, la media de 365 días como sensibilidad, el supuesto de disponibilidad y las advertencias del FAR. Coste: medio. Hay que regenerar una tabla y un párrafo.

B. **Main como canónica (PCE).** El PR #26 queda como referencia. A main se trasladan la corrección de STL (al menos como nota) y, si se quieren, los IC por bloques. Coste: medio. El paquete EMS se descarta.

C. **Mantener las dos.** No recomendable: dos versiones del mismo artículo con recuentos DM distintos frente a la climatología.

## 9. Recomendación

RECOMENDACIÓN. Decide primero la revista, porque condiciona el resto: abstract ≤ 150 palabras y sección de software en EMS, frente a ≤ 250 en PCE.

- Si es **EMS**, opción A: la rama ya cumple la guía y su análisis es más completo; las aportaciones de main se integran sin cambiar el mensaje.
- Si es **PCE**, la opción A sigue siendo la base analítica más sólida, pero habría que adaptar el paquete a la guía de PCE.

En los dos casos conviene unificar un único registro de decisiones D1–D3, porque ahora hay dos contradictorios.
