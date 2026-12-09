# Evaluación local de avisos de Ridge y HGB a h=1

**Estado de la línea — PARK.** Este análisis retrospectivo local se documentó por separado de la [auditoría de recuentos del Victus](../inicios_pm10_h1_referencia/README.md) registrada en DECISIONES. Su documentación y sus tablas quedan en el área de auditoría.

## Método

Se reutilizan observaciones y predicciones archivadas a un día. Los tres modelos, incluida persistencia, definen el soporte común. Solo Ridge y HGB se evalúan como sistemas de aviso. En los días-estación elegibles, un aviso es una predicción estrictamente superior a 45 µg/m³ para el día siguiente. Un acierto exige un inicio observado en la misma estación y fecha objetivo. El script contrasta los seis recuentos de elegibilidad e inicios por estación y estrato con el CSV preservado. Las tablas de avisos corresponden al umbral estricto.

## Resultados reproducidos el 9 de diciembre de 2026

| Modelo | Inicios detectados | Sin superación previa en otra estación | Con superación previa en otra estación | Falsas alarmas | Avisos |
|---|---:|---:|---:|---:|---:|
| Ridge | 0/28 | 0/23 | 0/5 | 0 | 0 |
| HGB | 1/28 | 1/23 | 0/5 | 0 | 1 |

El único acierto de HGB ocurrió en Zarra. Son recuentos descriptivos de detección retrospectiva. Con un solo aviso de HGB y cinco inicios en el estrato con superación previa en otra estación, estos resultados no sustentan una estimación del valor predictivo incremental.

Se reprodujeron byte a byte el [resumen](onset_alerts_h1.csv), el [detalle por estación y estrato](onset_alerts_h1_by_station_stratum.csv) y la [tabla LaTeX de auditoría](onset_alerts_h1.tex).

## Procedencia y reproducción

[El evaluador local](../../scripts/evaluar_avisos_inicios_pm10.py) importa funciones de [la versión local del script de recuentos](../../scripts/auditoria_inicios_pm10.py), blob calculado `3d350e21ad13330ccb325f255796a300cfab80df`. Esta versión conserva los valores de las predicciones y su blob difiere del registrado para el análisis del Victus. Las sumas SHA-256 fijan los dos scripts locales y sus tres salidas.

Desde la raíz del repositorio:

```bash
set -euo pipefail
sha256sum -c audit/inicios_pm10_h1_models/SHA256SUMS
tmp_dir=$(mktemp -d)
python3 -B scripts/evaluar_avisos_inicios_pm10.py --repo "$PWD" \
  --referencia audit/inicios_pm10_h1_referencia/auditoria_inicios_h1_v2.csv \
  --salida "$tmp_dir"
for file in onset_alerts_h1.csv onset_alerts_h1_by_station_stratum.csv onset_alerts_h1.tex; do
  cmp "audit/inicios_pm10_h1_models/$file" "$tmp_dir/$file"
done
```
