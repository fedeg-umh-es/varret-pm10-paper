# Integración de Paper A para PCE · 2026-12-14

Rama de integración y verificación, **no paquete de envío**. No actualiza `main`, no cierra ni fusiona las PR originales en GitHub y no publica un depósito.

## Conciliación

- Primer padre: PR #27, `e0aa58bf73502dab9a2c71d21d56aae24e7e18fa` (fase P4, comparación con media móvil de 365 días).
- Segundo padre: PR #25, `c14620a15f5b3eac6d82fff8f983f4c74abcf260` (exclusión de STL+Ridge y cuatro comparadores).
- Se incorporaron, sin modificar sus blobs, los 18 archivos exclusivos de #25: README, dos notas de auditoría y 15 activos de `evidence/paper_a/four_model_revision/`.
- De las 26 rutas comunes, cinco tenían el mismo estado o blob. En las otras 21 prevalece #27: conserva de forma coherente su fuente, PDF, figuras, manifiesto, paquete histórico y el generador ampliado de cuatro comparadores. Esto mantiene también la supresión de la figura antigua que no está en el paquete P4.
- Para reproducir exactamente el paquete previo a P4, usar el generador del segundo padre y su propio manifiesto. La revisión P4 incluye una opción adicional para omitir los intervalos históricos de varianza; no se sustituye el archivo de la PR #25 por las tablas P4.
- Los originales archivados y los datos de entrada no se modifican. Esta rama no incorpora archivos de la campaña privada, predicciones diarias de esa campaña, resultados nuevos ni una copia de la versión final de Overleaf.

## Estado y traspaso

La comparación publicada en el borrador P4 se empareja por fecha dentro de cada celda. La interpretación aprobada para edición y los límites del resultado están en el [registro de cierre](pce_climatology_2026-12-14.md). El archivo de Overleaf con las correcciones y la campaña exploratoria sigue siendo la copia editorial de trabajo; los PDF y fuentes bajo `submission_package/ems/` son un paquete histórico P4, no una copia de esa versión ni un paquete listo para PCE.

La siguiente tarea es regenerar un paquete PCE desde la versión editorial aprobada, verificar sus archivos y hashes y mantener separados los materiales reproducibles públicos de cualquier insumo privado. No añadir un DOI hasta que exista un depósito autorizado. No consta una nueva compilación de esta rama de integración: los artefactos P4 se conservan byte a byte.
