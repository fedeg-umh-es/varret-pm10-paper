#!/usr/bin/env python3
"""Auditoría descriptiva de inicios locales de PM10 a un día (Python 3.8+).

Uso desde la raíz del repositorio:
    python3 /ruta/a/auditoria_inicios_pm10.py --repo .
Para guardar la tabla, añadir --salida /ruta/nueva/auditoria.csv.
Sin --salida, la tabla CSV va a stdout. Los controles van a stderr.

El soporte común exige tres modelos por tres estaciones en el mismo origen.
Las fechas son días de calendario del archivo. Las concentraciones se comparan
tal como están archivadas, sin redondearlas. No se estiman aciertos de modelos.
Las columnas sin sufijo aplican >45; las de sufijo ge45 aplican >=45.
El cambio porcentual absoluto de inicios toma >45 como referencia.
Las tasas y los porcentajes con denominador cero quedan vacíos.
"""
import argparse
import csv
import math
import operator
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

FILES = {
    "Elche": ("pm10_daily.csv", "predictions.csv", "e1_rr_daily"),
    "València-Vivers": ("pm10_valencia_vivers.csv", "predictions_valencia_vivers.csv",
                      "e1_rr_valencia_vivers"),
    "Zarra": ("pm10_zarra_emep.csv", "predictions_zarra_emep.csv", "e1_rr_zarra_emep"),
}
MODELS = {"persistence", "ridge_direct", "hgb_direct"}
RULES = {"gt": operator.gt, "ge": operator.ge}
STRATA = ("sin_superacion_previa", "con_superacion_previa")
DAY = timedelta(days=1)
THRESHOLD = 45


def records(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: faltan columnas {sorted(missing)}")
        yield from reader


def number(value):
    """Vacíos y marcadores NA quedan fuera del soporte; texto inesperado es error."""
    if value is None or value.strip().lower() in {"", "na", "n/a", "nan", "null"}:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def read_observations(path):
    observations = {}
    for row in records(path, {"date", "pm10"}):
        day = date.fromisoformat(row["date"])
        if day in observations:
            raise ValueError(f"{path}: fecha de observación duplicada {day}")
        value = number(row["pm10"])
        if value is not None and value < 0:
            raise ValueError(f"{path}: PM10 negativo en {day}; comprueba el indicador de validez")
        observations[day] = value
    return observations


def read_predictions(path, dataset, observations):
    models_by_origin = defaultdict(dict)
    seen = set()
    required = {"dataset", "model", "origin_date", "horizon", "date", "y_pred", "y_true"}
    for row in records(path, required):
        if row["dataset"] != dataset:
            raise ValueError(f"{path}: dataset inesperado {row['dataset']!r}")
        model = row["model"]
        if int(row["horizon"]) != 1 or model not in MODELS:
            continue
        origin = date.fromisoformat(row["origin_date"])
        target = date.fromisoformat(row["date"])
        if target != origin + DAY:
            raise ValueError(f"{path}: fecha objetivo incoherente en {origin}, {model}")
        key = (origin, model)
        if key in seen:
            raise ValueError(f"{path}: predicción duplicada en {origin}, {model}")
        seen.add(key)
        observed = observations.get(target)
        archived = number(row["y_true"])
        predicted = number(row["y_pred"])
        if observed is None or archived is None or predicted is None:
            continue
        if observed != archived:
            raise ValueError(f"{path}: y_true y PM10 bruto difieren en {target}")
        models_by_origin[origin][model] = predicted
    return {t: models for t, models in models_by_origin.items() if models.keys() == MODELS}


def read_origins(path, dataset, observations):
    return set(read_predictions(path, dataset, observations))


def load_common_support(repo):
    obs = {}
    predictions = {}
    for station, (raw, prediction, dataset) in FILES.items():
        obs[station] = read_observations(repo / "data/raw" / raw)
        predictions[station] = read_predictions(
            repo / "outputs/metrics" / prediction, dataset, obs[station]
        )
    common = set.intersection(*(set(series) for series in predictions.values()))
    if not common:
        raise ValueError("No hay orígenes válidos simultáneos para los tres modelos y estaciones.")

    return obs, predictions, common


def complete_contexts(obs, common):
    for t in sorted(common):
        context = {s: (series.get(t - DAY), series.get(t)) for s, series in obs.items()}
        if any(value is None for pair in context.values() for value in pair):
            continue
        yield t, context


def eligible_stations(context, exceeds):
    active = {s for s, pair in context.items() if any(exceeds(v, THRESHOLD) for v in pair)}
    stratum = STRATA[1] if active else STRATA[0]
    for station in FILES:
        if station not in active:
            yield station, stratum


def audit(repo):
    obs, _, common = load_common_support(repo)
    eligible = Counter()
    starts = Counter()
    by_target = {rule: Counter() for rule in RULES}
    full = 0
    for t, context in complete_contexts(obs, common):
        full += 1
        target = t + DAY
        for rule, exceeds in RULES.items():
            for station, stratum in eligible_stations(context, exceeds):
                key = (rule, station, stratum)
                eligible[key] += 1
                if exceeds(obs[station][target], THRESHOLD):
                    starts[key] += 1
                    by_target[rule][target] += 1

    print(f"h=1, tres estaciones × tres modelos: {len(common)} orígenes; "
          f"primero {min(common)}, último {max(common)}. "
          f"Con las seis observaciones de contexto: {full}.", file=sys.stderr)
    for rule, dates in by_target.items():
        freq = Counter(dates.values())
        total_starts = sum(dates.values())
        shared_starts = 2 * freq[2] + 3 * freq[3]
        share = f"{shared_starts / total_starts:.2%}" if total_starts else "indefinido"
        print(f"{rule} | fechas objetivo únicas con inicio: {len(dates)} | "
              f"exactamente 1 estación: {freq[1]} | 2: {freq[2]} | 3: {freq[3]} | "
              f"inicios locales en fechas compartidas: {shared_starts}/{total_starts} ({share})",
              file=sys.stderr)

    rows = []
    for station in FILES:
        for stratum in STRATA:
            primary = ("gt", station, stratum)
            n = eligible[primary]
            n_starts = starts[primary]
            sensitivity = ("ge", station, stratum)
            n_ge = eligible[sensitivity]
            starts_ge = starts[sensitivity]
            delta = starts_ge - n_starts
            rate = f"{n_starts/n:.6f}" if n else ""
            rate_ge = f"{starts_ge/n_ge:.6f}" if n_ge else ""
            change_pct = f"{100 * abs(delta) / n_starts:.6f}" if n_starts else ""
            rows.append((station, stratum, n, n_starts, n - n_starts, rate, delta,
                         n_ge, starts_ge, n_ge - starts_ge, rate_ge, change_pct))
    return rows


def write_table(stream, rows):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("estacion", "estrato", "dias_elegibles", "inicios", "dias_sin_inicio",
                     "tasa_base_inicio", "delta_inicios_ge45_menos_gt45",
                     "dias_elegibles_ge45", "inicios_ge45", "dias_sin_inicio_ge45",
                     "tasa_base_inicio_ge45", "cambio_absoluto_inicios_pct_sobre_gt45"))
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Raíz del repositorio")
    parser.add_argument("--salida", type=Path, help="Fichero CSV nuevo. Por defecto: stdout")
    args = parser.parse_args()
    try:
        rows = audit(args.repo)
        if args.salida:
            with args.salida.open("x", encoding="utf-8", newline="") as stream:
                write_table(stream, rows)
        else:
            write_table(sys.stdout, rows)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Auditoría interrumpida: {exc}\n")


if __name__ == "__main__":
    main()
