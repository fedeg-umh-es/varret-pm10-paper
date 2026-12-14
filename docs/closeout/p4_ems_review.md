# Paper A · revisión de autor del borrador EMS

14 de diciembre de 2026. La revisión parte de la Fase 1 aprobada y del diagnóstico de cuatro comparadores del PR #25. El título, el resumen, los resultados y la discusión se alinean con D1. La tarea 1.3 se presenta como sensibilidad sobre fechas comunes y los IC históricos quedan en la auditoría.

## Evidencia y fuentes

- El resultado principal contrapone skill frente a persistencia y frente a la climatología móvil sobre pares de fechas. Las estimaciones por celda, la sensibilidad con media expansiva y los valores a cuatro a siete días salen de `outputs/p4_phase1/tables/climatology_support.csv`.
- El soporte común de SARIMA y los DM recalculados tras D2 se toman de `sarima_common_support.csv`. Las medianas de α, ρ y β, los recuentos de excedencia fija y las contribuciones de Murphy se cotejan con las tablas de la Fase 1.
- La identidad α = (ρ + δ)² se presenta como reordenación del término de sesgo condicional de [Murphy (1988)](https://doi.org/10.1175/1520-0493%281988%29116%3C2417%3ASSBOTM%3E2.0.CO%3B2). Se verificaron también [Murphy (1992)](https://doi.org/10.1175/1520-0434%281992%29007%3C0692%3ACPATLC%3E2.0.CO%3B2), [Murphy (1993)](https://doi.org/10.1175/1520-0434%281993%29008%3C0281%3AWIAGFA%3E2.0.CO%3B2), [Taylor (2001)](https://doi.org/10.1029/2000JD900719), [Gupta et al. (2009)](https://doi.org/10.1016/j.jhydrol.2009.08.003), [Gilleland et al. (2009)](https://doi.org/10.1175/2009WAF2222269.1) y [Benjamini y Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).

## Comprobaciones y revisión editorial

- El manuscrito compila desde la raíz y desde `submission_package/ems/`, con el mismo contenido textual. El suplemento tiene compilación autónoma. Los dos manuscritos fuente, los PDF distribuidos, las bibliografías y los highlights están sincronizados.
- El resumen gráfico para revisión se genera con Matplotlib mediante `scripts/21_build_p4_graphical_abstract.py`. Usa estimaciones emparejadas de 68 celdas por modelo a cuatro a siete días.
- La release histórica de GitHub está publicada y mantiene la predicción congelada de 77.080.400 bytes. La versión revisada de las tablas y del código se conserva en la rama local para aprobación del autor. El [manifiesto del paquete](../../submission_package/ems/file_manifest.csv) identifica los archivos del borrador.
- Se comprobó que los cuatro highlights cumplen el intervalo general de tres a cinco y el límite de 85 caracteres cada uno y el tamaño de la imagen contra las instrucciones de Elsevier. La guía específica de EMS devolvió HTTP 403. Quedan por cotejar sus requisitos vigentes de extensión, disponibilidad y elementos suplementarios. Los elementos principales se distinguen en el [README del paquete](../../submission_package/ems/README.md).
- Pendientes de la Fase 4: revisión del coautor, auditoría editorial final y decisión de envío del autor. La carta adjunta es un borrador de trabajo.
