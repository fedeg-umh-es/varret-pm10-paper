# Paper A · Registro del defecto de reconstrucción de STL+Ridge

Revisión iniciada el 11 de diciembre de 2026 desde `4a49b08b041c578ec5981dc1472125b2af0a4d59` en la rama `revision/paper-a-four-models`.

`src/models/stl_ridge.py:55–57` calcula `residual = y - stl.seasonal`, que contiene tendencia y residuo. En las líneas 97–101, `seasonal_pred = float(self._raw.loc[seasonal_source_date])` recupera una observación completa, que el modelo suma a la predicción del componente desestacionalizado. El plan histórico `codex_experiment_plan_atm_research.txt:43–55` prescribe esa reconstrucción. La corrección conceptual sería añadir únicamente una estimación de la componente estacional del horizonte. La revisión excluye el comparador después de detectar el defecto de especificación. La exclusión se basa en la reconstrucción y se aplica a los resultados comparativos y a la familia BH.

Se conservan los [pasajes originales](original_manuscript_passages.md), el código y los archivos históricos de predicción y evaluación. El caso queda reservado para explicar cómo el sesgo multiplicativo de KGE y el sesgo incondicional de Murphy permiten detectar errores de reconstrucción. Los resultados del caso no evalúan el rendimiento de STL ni una relación inherente entre varianza y precisión.

## Procedencia y alcance editorial

El checkout del HP Victus estaba en main, con HEAD y origin/main idénticos al commit base. La versión canónica y su espejo compartían el blob indicado en el registro de pasajes. La rama remota de la auditoría de inicios a un día añade documentación y scripts propios, sin sustituir el manuscrito canónico. El estado PARK de esa línea se tomó como antecedente y se aplicó el encargo actual a la revisión técnica del manuscrito diario. El worktree aisló cinco rutas no versionadas del checkout original. La prueba git push --dry-run confirmó la ruta de publicación y GitHub identificó el acceso como ADMIN.

Se verificaron los SHA-256 de las cuatro tablas contra el manifiesto histórico y los blobs del commit base. También se verificaron los bytes y las 895.737 filas de datos del CSV publicado en el release de GitHub contra la copia histórica local y su manifiesto. El SHA-256 de ambos archivos es 2551b3a2acf549e94cd92e39386b96aca2358cca41fed7f85c933d35c77ef823. La revisión de Zenodo 10.5281/zenodo.20185328 sigue pendiente como tarea independiente.

## Evidencia histórica del caso

- KGE. En results/kge_components_summary.csv, las medianas de beta para horizontes 1 a 7 son 2,011329, 2,017916, 2,015270, 2,014911, 2,013713, 2,013649 y 2,015003, con 17 estaciones por horizonte.
- Murphy. En evidence/paper_a/aggregates/murphy_decomposition_all_stations.csv, la mediana de bias_sq/mse es 70,0454% en las 119 celdas históricas del caso.
- P75. En evidence/paper_a/aggregates/exceedance_all_stations.csv, las medias por celda del caso son 98,3796% de recall, 24,1503% de precisión, 95,0749% de frecuencia de alarma y 23,2059% de tasa base, con 119 celdas por métrica. La frecuencia de alarma del 95,07% contextualiza el recall histórico. Estos valores se reservan para la auditoría.
- Los pasajes del manuscrito, el código, el plan y los agregados históricos dan acceso a la evidencia original. Los archivos históricos permanecen en sus rutas o en el commit base cuando un activo de presentación fue reemplazado en el paquete.

## Diebold–Mariano y ajuste BH posterior al diagnóstico

El ajuste por dataset reproduce los q originales desde los p crudos finitos, con error absoluto máximo de 3,25 × 10⁻¹⁶ en la comprobación independiente inicial. Tras excluir el comparador, el máximo teórico es 28 pruebas. Hay 26 pruebas en una estación y 27 en otras 16, para un total de 458 p válidos. Las 18 celdas restantes pertenecen a seasonal naive. El signo del estadístico se interpreta sobre pérdidas cuadráticas emparejadas. Un signo positivo indica menor pérdida del modelo.

| Comparador | Mejora original → revisada | Degradación original → revisada |
|---|---:|---:|
| HGB | 111 → 111 | 0 → 0 |
| Ridge | 117 → 117 | 0 → 0 |
| SARIMA | 44 → 43 | 0 → 0 |
| Seasonal naive | 5 → 5 | 34 → 33 |

| Estación · comparador · h | Pares | DM | p crudo | q original | q revisado |
|---|---:|---:|---:|---:|---:|
| daily · SARIMA · 4 | 88 | 2,1380096195 | 0,0353202324007178 | 0,0480355160649762 | 0,0529803486010767 |
| 08019043_10_M · seasonal naive · 2 | 1.148 | −2,1079591824 | 0,0352510176752571 | 0,0460974846522593 | 0,05009355143326009 |

Ambas celdas pasan de significativas a no significativas con q < 0,05. La lectura con los q originales sigue disponible como sensibilidad. Los p, los estadísticos y el número de pares permanecen iguales. La interpretación de DM de SARIMA es descriptiva porque la dependencia temporal en orígenes espaciados no se ha verificado.

## Tabla de trabajo comprobada

Las medianas de CSI y FAR agrupan celdas con valor definido en P75, P90 y 50 µg/m³. Near-ideal exige skill > 0 y 0,8 ≤ α ≤ 1,2. Retained indica α ≥ 0,8.

| Comparador | Skill mediano | α mediana | Colapso | Retained | Near-ideal | DM + | DM − | CSI mediano | FAR mediano |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HGB | 0,205 | 0,151 | 99,2% | 0,0% | 0,0% | 111 | 0 | 0,121 | 0,647 |
| Ridge | 0,219 | 0,087 | 99,2% | 0,0% | 0,0% | 117 | 0 | 0,104 | 0,595 |
| SARIMA | 0,208 | 0,095 | 92,4% | 0,0% | 0,0% | 43 | 0 | 0,118 | 0,500 |
| Seasonal naive | −0,026 | 1,000 | 0,0% | 98,3% | 16,8% | 5 | 33 | 0,111 | 0,822 |

## Soporte temporal y artefactos de evaluación y reporte

El generador SARIMA (scripts/02_generate_sarima_predictions.py:57–95,104–111) toma un origen cada 14 observaciones, omite fechas sin observación al entrenar y evalúa contra origen más h días naturales. Su frecuencia estacional interna es de siete observaciones. El skill de 2018–2024 usa su propia persistencia emparejada. El DM usa el solape con la persistencia exportada para 2020–2024. Las medias de excedencias describen los soportes propios de cada serie. El script base de seasonal naive reindexa el calendario, exige lags 0–6 completos y recupera las últimas siete observaciones hasta el origen (scripts/01_generate_e1_rr_lags_only_predictions.py:48,73–87,112–114,145–159 y src/models/seasonal_persistence.py:14–25). Ahí, las siete observaciones corresponden a siete días consecutivos.

En P90, SARIMA tiene 6,858% de recall medio y 1,301% de frecuencia media de alarmas, ambos sobre 119/119 celdas. Su FAR medio de 46,714% es complementario y usa 63 celdas con precisión definida. Las otras 56 no emitieron alarmas. HGB aporta 115/119 celdas a FAR en P90, Ridge 91/119 y seasonal naive y persistencia 119/119 cada uno. En P75, SARIMA aporta 100/119 y las otras series 119/119. El FAR usa la proporción de alarmas que son falsas, con un denominador distinto al de la tasa de falsas alarmas sobre no-eventos. Se conserva este caso para la futura discusión de artefactos de evaluación y reporte. La selección de celdas para calcular el FAR condicionado impide interpretar su valor aislado como una ventaja operacional demostrada.

## Activos y fuentes

Las rutas CSV de la tabla son relativas a evidence/paper_a/four_model_revision/.

| Activo de EMS | Fuente |
|---|---|
| figure3_skill_profiles.pdf | horizon_profiles.csv, columnas de skill |
| figure4_alpha_profiles.pdf | horizon_profiles.csv, columnas de α |
| figure5_scatter_skill_alpha.pdf | graphical_abstract_source.csv |
| figure_threshold_sensitivity.pdf | threshold_sensitivity.csv |
| figure_exceedance_recall.pdf | exceedance_summary.csv, medias de recall y flag rate |
| figure_murphy_decomposition.pdf | murphy_summary.csv, a partir de murphy_cell_shares.csv |
| graphical_abstract.pdf y graphical_abstract.png | graphical_abstract_source.csv, también incluido en EMS |
| model_family_diagnostic_summary.tex | four_model_diagnostic_summary.csv |
| station_map_ml_only_collapse_rate.pdf | mapa histórico HGB/Ridge, recuento cotejado en station_map_ml_only_counts.csv |
| figure1_reporting_gap_audit.pdf y suplemento | PRISMA y metadatos de estaciones históricos |

## Comprobaciones de cierre local

| Control | Resultado |
|---|---|
| 376 archivos históricos versionados de datos, resultados, código previo, configuración y evidencia | PASS, SHA-256 antes y después idénticos |
| CSV histórico local y del release | PASS, tamaño 77.080.400 bytes, 895.737 filas, mismo SHA-256 |
| Modelos, claves, denominadores y equivalencia de los campos heredados | PASS, 476 de varianza, 476 de DM, 595 de Murphy, 1.785 de excedencias |
| BH original y revisado, signos y p ausentes | PASS, dos cambios de decisión y 18 p ausentes |
| Tabla adjunta y near-ideal | PASS, las cuatro filas concuerdan y seasonal naive cumple en 20/119 celdas |
| Sensibilidad a 0,4/0,5/0,6 | PASS, HGB 92,4/99,2/100%, Ridge 89,9/99,2/100%, SARIMA 89,9/92,4/96,6%, seasonal naive 0/0/0% |
| P75/P90 y soporte de FAR | PASS, todas las medias y los denominadores especificados |
| Pasajes retirados | PASS, los bloques coinciden literalmente con el commit base e incluyen todas las menciones a STL+Ridge |
| Activos del paquete de trabajo | PASS, seis figuras analíticas y resumen gráfico revisados visualmente, referencias al comparador excluido limitadas a auditoría y procedencia |
| Reproducción | PASS, una ejecución independiente produjo CSV, tabla LaTeX y figuras PDF/PNG idénticos byte a byte |
| Compilación y revisión del PDF | PASS, 16 páginas, con texto extraído idéntico desde raíz y paquete. Se revisaron visualmente las 16 páginas, las dos del suplemento y los activos PDF/PNG. Sin referencias indefinidas, advertencias LaTeX ni cajas desbordadas |
| Manifiesto EMS | PASS, 30 activos verificados por tamaño y SHA-256. El manifiesto se excluye de su propio inventario |

Los activos alternativos del paquete que dependían del conjunto histórico se retiraron del paquete actual, incluidos los dos resúmenes de colapso por estación. Los activos de la variante histórica paper_a.tex de la raíz se conservan para esa variante. El espejo paper_a_ems.tex de la raíz resuelve las figuras y la tabla actuales directamente desde EMS. Se conservó la copia del PDF actual en ambos puntos de entrada y el PDF anterior en Git. No existía un AI_LOG con ese nombre. La declaración de IA del manuscrito registra la preparación asistida y la revisión pendiente del autor.

### Comandos de comprobación ejecutados

- Git: git rev-parse, git status, git remote -v, git remote get-url, git fetch origin, git cat-file, git log, git ls-remote, git worktree add, git show, git diff --stat y git diff --check. GitHub: gh auth status, gh repo view, gh pr list, gh release view y gh release download. La comprobación de escritura usó git push --dry-run.
- Análisis: python scripts/build_paper_a_four_models.py con las rutas declaradas en el [README de la vista revisada](../../evidence/paper_a/four_model_revision/README.md). La segunda ejecución usó directorios temporales como destino y se cotejó con diff -qr y una comparación de bytes en Python. Los fragmentos Python independientes verificaron el BH histórico, las cifras históricas del caso, el texto preservado y los valores de la tabla adjunta. No se ejecutó ningún generador de predicciones ni se entrenaron modelos.
- Compilación: latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/tmp/paper-a-four-latex/package paper_a_ems.tex desde EMS y el mismo comando con destino /tmp/paper-a-four-latex/root desde la raíz. Se emplearon pdftotext -layout, pdfinfo, pdftoppm -r 95 -png y una hoja de contacto de Pillow para cotejar el texto y revisar la presentación.
- Integridad: git ls-files combinado con sha256sum y comparación de listados con cmp, sha256sum y wc -l para el CSV histórico, y comprobación del inventario y los hashes del paquete con Python.

### Inventario de cambios

- Registro de auditoría y pasajes literales en audit/paper_a_four_models/.
- Script scripts/build_paper_a_four_models.py y vista tabular, fuentes gráficas y manifiesto en evidence/paper_a/four_model_revision/.
- README.md, highlights.txt y espejo paper_a_ems.tex/.pdf en la raíz.
- Paquete EMS: manuscrito LaTeX/PDF, tabla diagnóstica, seis figuras, resumen gráfico PDF/PNG/CSV, README, cover letter, highlights, disponibilidad de datos y código, y manifiesto. Se retiraron figure2_skill_variance_retention.pdf, figure6_station_collapse_rates.pdf, figure7_station_map_spain.pdf y figure_skill_alpha_five_models.pdf de este paquete.

La revisión narrativa, el examen de la dependencia temporal de SARIMA, la aprobación de coautores y la revisión del depósito de Zenodo quedan pendientes.
