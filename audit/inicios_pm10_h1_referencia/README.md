# Auditoría de inicios locales de PM10 a h=1

**Estado de la línea — PARK.** Preservación documental de la [fila 93 de DECISIONES](https://docs.google.com/spreadsheets/d/1gLrOAF8TcEOEg4NLzd6hMIQ1uLyGy5e0vd2mi1w0gfM/edit#gid=1627217585&range=A93:I93). La [evaluación de avisos de Ridge y HGB](../inicios_pm10_h1_models/README.md) es posterior y se documenta por separado.

## Evidencia del Victus

| Pieza | Procedencia y estado |
|---|---|
| [CSV original preservado](auditoria_inicios_h1_v2.csv) | Copia byte a byte de `/home/fede/auditoria_inicios_h1_v2.csv`. El original tiene 688 bytes y fecha de modificación local del 7 de diciembre de 2026 a las 12:58:13 CET. La copia se dejó con permisos de solo lectura el 9 de diciembre. Véase [SHA256SUMS](SHA256SUMS). |
| [Comandos históricos](comandos_historial_bash.txt) | Extracto literal de las líneas 1962–1963 de `/home/fede/.bash_history` en el Victus. Conserva el comando con que se invocó el script de referencia y el comando que mostró el CSV. El historial conserva las órdenes, sin su salida. |
| Registro contemporáneo | Una lectura de DECISIONES guardada el 7 de diciembre a las 13:26:37 CET recoge los resultados de la fila 93. Registro local `/home/fede/.codex/sessions/2026/12/04/rollout-2026-12-04T18-46-09-01a24229-dca5-7c03-882c-75257c5fbbc6.jsonl`, línea 423. |
| Consola histórica | No preservada. El comando del 7 de diciembre (línea 1962 del historial) no redirigió la salida de error, así que la consola solo se mostró en el terminal y nunca se escribió en disco. Se revisaron sin resultado el historial de Bash, los archivos y adjuntos candidatos y los registros de sesiones disponibles. Las entradas del script tienen seguimiento en Git, sin modificaciones locales desde el 27 de julio de 2026, y el script es determinista. Las cifras que la fila 93 registró ese día coinciden con la [consola reproducida](consola_reproducida_2026-12-09.txt), que la sustituye. |
| [Consola reproducida](consola_reproducida_2026-12-09.txt) | Salida de la comprobación del 9 de diciembre de 2026. Se ejecutó el blob registrado y su CSV coincidió byte a byte con el original. |

## Método y resultados comprobados

Se usó el blob Git `7670eeb2386365954083ce93cfcedcbc683adce8` de `scripts/auditoria_inicios_pm10.py`, registrado en `audit/inicios-pm10-h1`. Sobre las observaciones archivadas y el soporte común de persistencia, Ridge y HGB, el script cuenta días-estación elegibles e inicios observados. Las predicciones delimitan el soporte común. La evaluación de avisos queda fuera de este script.

El soporte cubre 857 orígenes, del 28 de enero de 2020 al 29 de diciembre de 2024. Todos tienen las seis observaciones de contexto. Con el umbral estricto `>45 µg/m³`, hay 28 inicios entre 2.500 días-estación elegibles: 23/2.424 sin superación previa en otra estación y 5/76 con ella. Los 28 inicios se distribuyen en 23 fechas objetivo. Nueve inicios ocurrieron en fechas compartidas. Con `≥45 µg/m³`, hay 33 inicios en 29 fechas objetivo, con siete inicios en fechas compartidas.

## Reproducir la comprobación

Desde la raíz del repositorio y con los archivos de observaciones y predicciones archivadas disponibles:

```bash
set -euo pipefail
tmp_dir=$(mktemp -d)
git cat-file blob 7670eeb2386365954083ce93cfcedcbc683adce8 > "$tmp_dir/auditoria_inicios_pm10.py"
python3 -B "$tmp_dir/auditoria_inicios_pm10.py" --repo "$PWD" --salida "$tmp_dir/referencia.csv" 2>&1 | tee "$tmp_dir/consola.txt"
cmp "$tmp_dir/referencia.csv" audit/inicios_pm10_h1_referencia/auditoria_inicios_h1_v2.csv
cmp "$tmp_dir/consola.txt" audit/inicios_pm10_h1_referencia/consola_reproducida_2026-12-09.txt
```
