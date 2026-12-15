# Cumplimiento de la Guía para autores de EMS (Fase 3.1)

Fuente: PDF de la guía aportado por Fede el 2026-12-15 (impreso el
15/12/26 desde
https://www.sciencedirect.com/journal/environmental-modelling-and-software/publish/guide-for-authors,
18 páginas). Paquete comprobado: `submission_package/ems/` tras el commit de
esta revisión.

| Requisito (guía) | Estado antes | Acción | Estado ahora |
| --- | --- | --- | --- |
| Abstract ≤ 150 palabras | ~225 | Reescrito con los mismos mensajes | 145 palabras con SARIMA y STL desarrollados (fórmulas como 1 palabra); 155 tokens en el texto del PDF, porque los símbolos de las fórmulas cuentan por separado |
| 1–7 keywords, sin términos con «and»/«of» | 8 | Retirada «deterministic point forecasts» | 7 |
| Highlights: 3–5, ≤ 85 caracteres, fichero aparte con «highlights» en el nombre | 5; 71–82; `highlights.txt` | — | Cumple |
| Graphical abstract obligatorio, ≥ 1328 px de ancho, legible a 13 cm; preferidos TIFF, EPS, PDF | PNG 1200×800 | PNG a 400 ppp | PDF vectorial + PNG 2400×1600 |
| Declaración de IA en sección nueva antes de las referencias, con título fijo | Dentro de Acknowledgments | Sección «Declaration of generative AI and AI-assisted technologies in the manuscript preparation process» antes de la bibliografía | Cumple el formato; redacción PENDIENTE de tu decisión |
| Funding: frase literal si no hay financiación | «received no specific grant» | Frase literal de la guía, sección «Funding» | Cumple |
| Sección «Software and/or data availability» con nombre, desarrollador y contacto, año, hardware, software, lenguaje, tamaño, disponibilidad y coste; repositorio en línea | Solo DAS | Sustituida por «Software and data availability» con esos campos | Cumple; añadir el tag v2 al publicarse |
| Research data, opción C: depositar datos y dar el enlace | GitHub + release v1 | — | Cumple; enlace también en el formulario de envío |
| CRediT con roles de la taxonomía | Grafía británica | «Conceptualization», «Visualization» | Cumple |
| Fuente LaTeX + PDF; figuras como ficheros aparte; vectoriales en PDF/EPS | Sí | — | Cumple |
| Referencias: formato libre en el envío si es coherente; DOI donde exista | Numérico, coherente | — | Cumple (ver nota 2) |
| Página de título con dirección postal completa de cada afiliación | Sin calle ni código postal | — | PENDIENTE (nota 1) |
| Material suplementario citado en el texto, con pie | S1–S3 citadas | — | Cumple |

Notas:
1. La guía pide la dirección postal completa de cada afiliación. No la he
   añadido para no introducir datos sin verificar; necesito la dirección
   exacta de cada departamento.
2. La guía describe el estilo autor-año como estilo de la revista, pero dice
   que en el envío vale cualquier estilo coherente y que el suyo se aplica en
   pruebas. Se mantiene el numérico.
3. SARIMA y STL se desarrollan en el abstract (decisión de Fede, 2026-12-15).
