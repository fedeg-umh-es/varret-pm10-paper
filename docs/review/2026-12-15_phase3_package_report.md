# Fase 3 — Informe del paquete de envío

Fecha: 2026-12-15. Rama: `fedeg/awesome-lamport-2r6vd2` (PR #26).

## 3.1 Guía para autores de EMS — PENDIENTE

HECHO. No se ha podido leer: ScienceDirect devuelve HTTP 403 al acceso
automatizado (URL del guide y redirección desde elsevier.com); la página de la
tienda de Elsevier no contiene el guide. No se ha completado nada de memoria.

Comprobaciones que quedan por hacer contra el guide vigente:
- longitud máxima del abstract (el actual tiene unas 225 palabras, contando tokens LaTeX);
- highlights: número y límite de caracteres (ahora 5, de 71 a 82);
- graphical abstract: tamaño mínimo y formato (ahora 1200×800 px, PNG y PDF);
- sección obligatoria «Software and data availability» y sus campos;
- declaración de IA generativa: título y ubicación exigidos;
- extensión máxima del artículo (ahora 17 páginas con el suplemento incluido).

## 3.2 Sincronización y compilación — HECHO

- `bash scripts/27_build_submission_pdfs.sh` compila el manuscrito (17 páginas)
  y el suplemento independiente (3 páginas). El script falla si hay errores de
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
