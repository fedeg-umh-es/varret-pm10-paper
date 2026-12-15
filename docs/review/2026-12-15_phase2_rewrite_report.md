# Fase 2 — Informe de reescritura

Fecha: 2026-12-15. Rama: `fedeg/awesome-lamport-2r6vd2` (PR #26).
Fuente canónica: `submission_package/ems/paper_a_ems.tex`; la copia de la raíz
(`paper_a_ems.tex`, `model_family_diagnostic_summary.tex`) está sincronizada.

## Estado

HECHO. El manuscrito compila con pdflatex + bibtex (TeX Live instalado en el
contenedor): 17 páginas, 0 errores, 0 referencias o citas indefinidas, 0 avisos
de BibTeX; quedan dos cajas desbordadas menores (0.6 pt y 6.8 pt) en la
Data Availability Statement. `pytest tests`: 33 pasan.

HECHO. Todas las cifras del texto proceden de `evidence/paper_a/aggregates/v2/`;
la tabla 2 y el graphical abstract los genera `scripts/26_manuscript_assets_v2.py`
sin valores tecleados a mano.

## Cambios por tarea del plan

- 2.1 Fundamento teórico: nueva subsección 3.3 con la descomposición de Murphy,
  α=(ρ+δ)², óptimo α=ρ², consecuencia para el umbral 0.5 (ρ<0.71) y
  RMSE de persistencia 2σ²(1−r_h) frente a climatología σ². «Irreducible» se
  sustituye por «residual» (se explica el cambio); «bounded» se elimina como
  calificativo del diagnóstico.
- 2.2 Métodos: subsecciones 4.1–4.5 con todos los parámetros (retardos 0–6,
  mínimo 365 filas, HGB 100/0.05/15/42, Ridge 1.0 con escalado en
  entrenamiento, SARIMA (1,0,1)(1,0,1)_7 cada 14 orígenes, seasonal naive y su
  equivalencia con persistencia en h=7, STL robusto periodo 7 y corrección,
  DM-HLN bilateral con h−1 retardos y t(n−1), BH por estación, bootstrap
  estacionario, umbrales de excedencia). Rutas de código en la tabla
  suplementaria S3 (rutas de fichero, sin números de línea, porque cambian).
- 2.3 Resultados nuevos: climatología, α–ρ², espacio skill–α, controles,
  robustez (IC por bloques, umbral), DM con sensibilidad a la familia BH,
  excedencias con 50 µg/m³, Murphy. Seis figuras v2 sustituyen a las v1; el
  mapa de estaciones se mantiene (HGB y Ridge no cambian).
- 2.4 Posicionamiento: discusión 7.2 frente a KGE, Taylor, Murphy (1993) y
  doble penalización. Seis referencias nuevas verificadas en Crossref
  (`docs/review/2026-12-15_reference_verification.md`); DOI añadido a
  murphy1988 y taylor2001. references.bib: 18 → 24 entradas.
- 2.5 Correcciones menores: highlights reescritos (71–82 caracteres); near-ideal
  definido como 0.8 ≤ α ≤ 1.2 en todo el texto; título del suplemento igual al
  del artículo; numeración S1–S3 en el suplemento; 486 estudios y porcentajes
  PRISMA en el cuerpo; SARIMA descrito de forma coherente (fechas comunes).

## Cifras que difieren del informe de Fase 1 (y por qué)

HECHO. El texto usa la tabla maestra v2 (script 23) como fuente única. En DM
frente a climatología (h≥4) da HGB 11 mejor / 5 peor y SARIMA 4 / 1, frente a
10 / 4 y 5 / 0 del resumen de 1.1 (script 17). La diferencia procede de la
familia BH (en v2, SARIMA entra restringido a fechas comunes). Las medianas de
skill no cambian.

## Decisiones que te corresponden

1. Título: lo he mantenido. El encuadre D1 encaja con él, pero «certify
   convergence to climatology» podría ir al título si lo prefieres.
2. Agradecimientos: he añadido que el asistente de IA ayudó también con
   código de análisis. Es una declaración de autoría y tú decides su
   redacción.
3. Skill_VP: queda como resumen descriptivo, con la advertencia de que
   penaliza el comportamiento óptimo. Alternativa: retirarlo del texto
   principal.
4. Cita del valor límite de 50 µg/m³ (Directiva 2008/50/CE): sin DOI, no
   añadida. PENDIENTE: decidir si se cita por CELEX.
5. STL (Cleveland et al., 1990): sin DOI, no citado. PENDIENTE: lo mismo.

## Pendiente para la Fase 3 (no ejecutado)

- PDF del paquete (`paper_a_ems.pdf`), `README.md`, `file_manifest.csv`,
  `cover_letter_draft.md`, `data_availability_statement.txt` y
  `code_availability_statement.txt`: siguen con contenido v1.
- Figuras v1 que ya no se citan siguen en el paquete (figure3/4/5,
  figure_exceedance_recall, figure_murphy_decomposition,
  figure_threshold_sensitivity, figure_skill_alpha_five_models).
- Guía para autores de EMS (extensión del abstract, formato del graphical
  abstract —ahora 1200×800 px—, sección de disponibilidad de software).
- Release v2 de predicciones corregidas (la DAS lleva un comentario
  PENDIENTE).
