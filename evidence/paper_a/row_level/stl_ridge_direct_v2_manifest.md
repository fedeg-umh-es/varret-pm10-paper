# `stl_ridge_direct_v2.csv` — predicciones corregidas de STL+Ridge (tarea 1.4)

No versionado en git (tamaño). Se regenera de forma determinista con:

```bash
python scripts/fetch_miteco_daily_pm10.py --download-dir <dir>   # series brutas (hashes en evidence/paper_a/phase0/raw_series_manifest.csv)
python scripts/20_rerun_stl_ridge.py --predictions predictions_all_stations.csv \
  --mode component --n-jobs 4 --output outputs/v2_predictions/stl_ridge_direct_v2.csv
```

| Campo | Valor |
|---|---|
| SHA-256 | `82502625549053762ecbc3aba7f631645ea46d0797d04a46d0f9046801a0b167` |
| Filas | 175.285 (las mismas claves dataset/horizon/origin_date/date que `stl_ridge_direct` en v1) |
| Columnas | `dataset,model,fold,origin_date,horizon,date,y_true,y_pred` |
| Cambio respecto a v1 | se suma el componente estacional STL de t+h−7 en lugar del valor bruto y(t+h−7) (`src/models/stl_ridge.py`) |
| Verificación del arnés | con `--mode raw --verify`, las 175.285 predicciones v1 se reproducen con una diferencia máxima de 8,7·10⁻⁹ |
| Sesgo medio por estación (mediana) | v1: 21,11 µg/m³; v2: 0,20 µg/m³ |

Destino previsto: asset de una release nueva (`paper-a-row-level-evidence-v2`, tarea 3.4). La release v1 no se modifica.
