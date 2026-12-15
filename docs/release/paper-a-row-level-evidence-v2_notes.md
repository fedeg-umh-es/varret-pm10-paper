Corrected STL+Ridge row-level predictions for Paper A (draft, pending author approval).

- Asset: `stl_ridge_direct_v2.csv`, 175,285 rows, same keys (dataset, horizon, origin_date, date) as `stl_ridge_direct` in `paper-a-row-level-evidence-v1`.
- SHA-256: `82502625549053762ecbc3aba7f631645ea46d0797d04a46d0f9046801a0b167`
- Change: the STL seasonal component at t+h-7 is added back instead of the raw observation y(t+h-7), which counted the series level twice (`src/models/stl_ridge.py`).
- Regeneration: `scripts/fetch_miteco_daily_pm10.py` + `scripts/20_rerun_stl_ridge.py --mode component`; see `evidence/paper_a/row_level/stl_ridge_direct_v2_manifest.md`.
- Release `paper-a-row-level-evidence-v1` is unchanged; together the two releases contain every prediction used in the manuscript.

---
Instrucciones para el autor (no forman parte de las notas):
la sesión de Claude no puede crear releases (HTTP 403). Crear a mano en GitHub
una release con tag `paper-a-row-level-evidence-v2` sobre la rama de trabajo,
pegar el texto anterior y adjuntar `stl_ridge_direct_v2.csv`; comprobar antes
que `sha256sum` da el valor indicado. Tras publicarla, añadir el tag a la Data
Availability Statement (comentario PENDIENTE en `paper_a_ems.tex`).
