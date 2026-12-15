# Fase 3 — Informe del paquete de envío

Fecha: 2026-12-15. Rama: `fedeg/awesome-lamport-2r6vd2` (PR #26).

## 3.1 Guía para autores de EMS — HECHO (con pendientes)

Comprobada con el PDF de la guía aportado por Fede; detalle en
`docs/review/2026-12-15_ems_guide_compliance.md`. Quedan pendientes la
dirección postal completa de las afiliaciones y la redacción de la
declaración de IA.

## 3.2 Sincronización y compilación — HECHO

- `bash scripts/27_build_submission_pdfs.sh` compila el manuscrito (17 páginas)
  y el suplemento independiente (3 páginas); tras los cambios de 3.1, 18 páginas y 0 cajas desbordadas. El script falla si hay errores de
  LaTeX, referencias indefinidas o avisos de BibTeX; la ejecución terminó sin
  fallos. Quedan 2 cajas desbordadas menores (0.6 pt y 6.8 pt).
- Copias de la raíz sincronizadas: `paper_a_ems.tex`,
  `model_family_diagnostic_summary.tex` y el `supplementary_material_ems.tex`
  que faltaba (N4). La raíz es un espejo de texto: no contiene las figuras v2 y
  se compila desde `submission_package/ems/`.
- Retiradas del paquete 10 figuras v1 que ya no se citan (siguen en el
  historial de git).
- `file_manifest.csv` regenerado: 31 ficheros con tamaño y SHA-256.
- `README.md`, `data_availability_statement.txt`,
  `code_availability_statement.txt` y `graphical_abstract_source.csv`
  actualizados a v2.

## 3.3 Cover letter — HECHO (con dos huecos)

`cover_letter_draft.md` reescrita con los resultados v2 y el encuadre D1.
Huecos marcados: fecha de envío y confirmación de que el coautor aprueba el
manuscrito (Fase 4).

## 3.4 Release `paper-a-row-level-evidence-v2` — BLOQUEADA

HECHO. La API de GitHub rechaza crear releases desde esta sesión (HTTP 403,
«not permitted for this session type»). Las notas y las instrucciones están en
`docs/release/paper-a-row-level-evidence-v2_notes.md`. El asset
(`stl_ridge_direct_v2.csv`, SHA-256 `82502625…a0b167`) se ha entregado aparte
porque no está versionado. La release v1 no se ha tocado.

## Sin cambios en esta fase

`paper_a.tex` y `supplementary_material.tex` (versión anterior, no EMS) quedan
como estaban; la auditoría de consistencia los sigue encontrando.
