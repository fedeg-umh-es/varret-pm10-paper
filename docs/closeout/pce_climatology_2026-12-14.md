> **Sustituido (2026-12-15).** La revista elegida es EMS y la línea canónica es la del PR #26 (`docs/review/2026-12-14_decisions_D1-D3.md`). Este cierre se conserva como registro histórico.

# Paper A · PM10 · Cierre de la referencia climatológica y preenvío PCE

Fecha: 2026-12-14. Destino elegido: *Physics and Chemistry of the Earth, Parts A/B/C* (PCE). Estado: evaluación de referencia cerrada; preenvío no cerrado y manuscrito no enviado. Este registro no modifica datos, modelos ni la evidencia histórica, y no selecciona ni publica una versión final.

## Resultado que se incorpora al manuscrito

- Referencia principal: media móvil de observaciones diarias válidas en `(t−365 días, t]`, con al menos 180 observaciones. Usa únicamente fechas hasta el origen, incluida la observación de ese día si consta; su disponibilidad real en ese momento no se ha verificado. Orígenes desde 2021-01-01. No es una climatología estacional por mes ni día del año.
- Dentro de cada celda estación–modelo–horizonte se emparejan orígenes y objetivos con ambas referencias. Son 476 celdas, 17 estaciones × cuatro comparadores × siete horizontes. Las celdas SARIMA tienen soporte más escaso; no es una comparación de todos los modelos sobre las mismas fechas.
- A 4–7 días (68 celdas por comparador), medianas y recuentos en la familia de cuatro comparadores:

| Modelo | Skill vs persistencia | Skill vs media móvil | Skill puntual positiva | DM/BH favorable / desfavorable |
|---|---:|---:|---:|---:|
| HGB | 0.216 | −0.006 | 25/68 | 4 / 6 |
| Ridge | 0.238 | 0.019 | 60/68 | 10 / 0 |
| SARIMA | 0.207 | 0.011 | 43/68 | 7 / 0 |
| Seasonal naive | −0.003 | −0.293 | 0/68 | 0 / 68 |

- BH se recalcula por estación y referencia sobre los contrastes definidos (cuatro comparadores × hasta siete horizontes); se usa p ajustado < 0.05 y el signo del estadístico DM. Los 12 favorables de Ridge corresponden al ajuste histórico con cinco comparadores, incluido STL+Ridge. Ese número no se usa en el texto revisado.
- Sobre los soportes de HGB y Ridge, la media móvil sola obtiene una skill mediana de 0.221 frente a persistencia a 4–7 días. La media expansiva da medianas de −0.008, 0.014 y 0.008 para HGB, Ridge y SARIMA. A un día, las tres medianas frente a la principal son 0.175, 0.182 y 0.165.
- Interpretación: batir a la persistencia no basta para demostrar un aporte frente a la referencia histórica. Ridge sí conserva una ganancia pequeña y no uniforme. No se afirma equivalencia, un límite de predictibilidad ni superioridad a igual carga de falsas alarmas.

Trazabilidad: [PR #27](https://github.com/fedeg-umh-es/varret-pm10-paper/pull/27), base de evidencia `7230b506b9060573917a6bb68e18dd88ea68c7a1`; [script de referencia](../../scripts/16_climatology_baseline.py), [tabla de soporte](../../outputs/p4_phase1/tables/climatology_support.csv), [DM/BH de cuatro comparadores](../../outputs/p4_phase1/tables/climatology_dm_four_models.csv), [DM/BH histórico](../../audit/p4_climatology_baseline/dm_vs_climatology.csv). La versión de trabajo en Overleaf incorpora el contraste y distingue 60 estimaciones positivas de 10 contrastes favorables; compila sin errores ni avisos. El paquete `submission_package/ems/` es un borrador anterior y **no es el paquete de envío para PCE**.

## Lista de cierre editorial

1. **Autores y campaña independiente.** Confirmar aprobación de la versión final, metadatos/CRediT y unidades de la campaña. Hasta confirmación, las unidades de esa columna se mantienen sin verificar y el retardo de disponibilidad es hipotético. Los datos originales y predicciones diarias de la campaña no forman parte del depósito público.
2. **Una versión reproducible.** Las PR #25 y #27 divergen desde `4a49b08`; #27 no contiene el commit de #25 como ancestro. Conciliar las dos ramas, revisar conflictos y regenerar el paquete desde una versión canónica antes de integrar. Verificar los archivos autorizados, excluir los insumos privados y obtener un DOI para el paquete público antes de citarlo. No confundir las dos ramas ni un DOI pendiente con un depósito ya disponible.
3. **Edición final.** Unificar «low variance» en texto, tabla y figura; quitar lenguaje de revisión interna y las rutas de trabajo del texto visible; revisar disponibilidad y declaración de IA con el autor y la política vigente. No quitar información sobre usos reales de IA ni prometer acceso a datos no autorizados.
4. **PCE.** La ficha oficial no fija un máximo para el cuerpo. Una copia de la guía de noviembre de 2025 indicaba resumen ≤250 palabras, 1–7 palabras clave, 3–5 highlights de hasta 85 caracteres en archivo editable y resumen gráfico recomendado. Verificar los requisitos en la [guía vigente](https://www.sciencedirect.com/journal/physics-and-chemistry-of-the-earth-parts-a-b-c/publish/guide-for-authors) o el portal antes del envío; no se han confirmado en la guía viva. El abstract de trabajo tiene 251 unidades separadas por espacios en la fuente TeX y siete palabras clave; confirmar el recuento en el texto renderizado y acortar si procede. Carta dirigida a PCE y aprobación final pendientes.

### Highlights provisionales para PCE

- Daily PM10 forecasts are evaluated across 17 monitoring stations.
- A trailing 365-day mean narrows the gains seen against persistence.
- Ridge has positive skill in 60 of 68 cells at leads of 4 to 7 days.
- Ten Ridge improvements pass within-station BH adjustment.
- Lower RMSE does not guarantee better detection of high PM10.
