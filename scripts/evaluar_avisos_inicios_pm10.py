#!/usr/bin/env python3
"""Evalúa avisos retrospectivos con las predicciones archivadas de PM10 a un día."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from auditoria_inicios_pm10 import (
    DAY,
    FILES,
    RULES,
    STRATA,
    THRESHOLD,
    complete_contexts,
    eligible_stations,
    load_common_support,
    records,
)

MODELS = {"ridge_direct": "Ridge", "hgb_direct": "HGB"}
EXPECTED = {
    ("Elche", STRATA[0]): (808, 10),
    ("Elche", STRATA[1]): (21, 2),
    ("València-Vivers", STRATA[0]): (808, 9),
    ("València-Vivers", STRATA[1]): (20, 3),
    ("Zarra", STRATA[0]): (808, 4),
    ("Zarra", STRATA[1]): (35, 0),
}
DETAIL_HEADER = (
    "model", "station", "stratum", "eligible_days", "observed_onsets",
    "alerts", "TP", "FP", "FN", "TN",
)
SUMMARY_HEADER = (
    "Model",
    "All onsets detected (n/28)",
    "Detected without prior exceedance elsewhere (n/23)",
    "Detected with prior exceedance elsewhere (n/5)",
    "False alarms (n)",
    "Total alerts (n)",
)


def verify_reference(path, origins, days, onsets):
    if origins != 857:
        raise ValueError(f"Soporte común: {origins} orígenes, se esperaban 857.")

    reference = {}
    for row in records(path, {"estacion", "estrato", "dias_elegibles", "inicios"}):
        key = (row["estacion"], row["estrato"])
        if key in reference or key not in EXPECTED:
            raise ValueError(f"{path}: fila duplicada o inesperada para {key}.")
        reference[key] = (int(row["dias_elegibles"]), int(row["inicios"]))

    for key, expected in EXPECTED.items():
        if reference.get(key) != expected:
            raise ValueError(
                f"{path}: {key}, referencia={reference.get(key)}, "
                f"esperado={expected} (días, inicios)."
            )
        actual = (days[key], onsets[key])
        if actual != expected:
            raise ValueError(f"{key}: obtenido={actual}, esperado={expected} (días, inicios).")

    stratum_totals = [
        (sum(days[s, stratum] for s in FILES), sum(onsets[s, stratum] for s in FILES))
        for stratum in STRATA
    ]
    if stratum_totals != [(2424, 23), (76, 5)]:
        raise ValueError(f"Totales por estrato inesperados (días, inicios): {stratum_totals}.")


def evaluate(repo, reference):
    obs, predictions, common = load_common_support(repo)
    exceeds = RULES["gt"]
    eligible_pairs = []
    days = Counter()
    onsets = Counter()
    for origin, context in complete_contexts(obs, common):
        for station, stratum in eligible_stations(context, exceeds):
            onset = exceeds(obs[station][origin + DAY], THRESHOLD)
            key = (station, stratum)
            days[key] += 1
            onsets[key] += onset
            eligible_pairs.append((station, stratum, origin, onset))
    verify_reference(reference, len(common), days, onsets)

    detail = []
    summary = []
    for model, label in MODELS.items():
        outcomes = Counter()
        alerts = Counter()
        for station, stratum, origin, onset in eligible_pairs:
            alert = exceeds(predictions[station][origin][model], THRESHOLD)
            outcomes[station, stratum, onset, alert] += 1
            alerts[station, stratum] += alert

        detected = Counter()
        false_alarms = 0
        for station, stratum in EXPECTED:
            key = (station, stratum)
            tp = outcomes[station, stratum, True, True]
            fp = outcomes[station, stratum, False, True]
            fn = outcomes[station, stratum, True, False]
            tn = outcomes[station, stratum, False, False]
            if (tp + fn, tp + fp, tp + fp + fn + tn) != (
                onsets[key], alerts[key], days[key]
            ):
                raise ValueError(f"Recuentos incoherentes para {model}, {station}, {stratum}.")
            detail.append((model, station, stratum, days[key], onsets[key], alerts[key],
                           tp, fp, fn, tn))
            detected[stratum] += tp
            false_alarms += fp

        total_detected = sum(count for (_, _, onset, alert), count in outcomes.items()
                             if onset and alert)
        total_alerts = sum(alerts.values())
        without_prior, with_prior = (detected[stratum] for stratum in STRATA)
        if (
            without_prior + with_prior != total_detected
            or total_detected + false_alarms != total_alerts
        ):
            raise ValueError(f"Totales incoherentes para {model}.")
        summary.append((label, f"{total_detected}/28", f"{without_prior}/23",
                        f"{with_prior}/5", false_alarms, total_alerts))

    return detail, summary


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def latex_table(rows):
    # The manuscript already loads booktabs.
    row_end = r" \\"
    header = " & ".join(
        r"\parbox[t]{\linewidth}{\raggedright " + title + "}" for title in SUMMARY_HEADER
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Detection of local PM\(_{10}\) onsets in a retrospective evaluation"
        r" of archived one-day-ahead predictions.}",
        r"\label{tab:pm10_onset_alerts_h1}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}p{.08\linewidth}p{.16\linewidth}p{.23\linewidth}"
        r"p{.22\linewidth}p{.10\linewidth}p{.11\linewidth}@{}}",
        r"\toprule",
        header + row_end,
        r"\midrule",
        *(" & ".join(map(str, row)) + row_end for row in rows),
        r"\bottomrule",
        r"\end{tabular}\par\smallskip",
        r"\begin{minipage}{\linewidth}",
        r"\footnotesize",
        r"\textit{Note.} The evaluation unit is the target station and target date."
        r" A station--date was eligible when observed PM\(_{10}\) at the target station"
        r" was \(\leq 45\,\mu\mathrm{g}\,\mathrm{m}^{-3}\) on both context days,"
        r" \(t-1\) and \(t\). An onset was an observation above that threshold on"
        r" \(t+1\), and an alert was an archived prediction above the same threshold."
        r" Prior exceedance elsewhere means that another station exceeded the threshold"
        r" on either context day. False alarms and total alerts are counts across all"
        r" 2,500 eligible station--dates.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Raíz del repositorio")
    parser.add_argument("--referencia", type=Path, default=Path.home() / "auditoria_inicios_h1_v2.csv",
                        help="CSV de referencia de la auditoría")
    parser.add_argument("--salida", type=Path, help="Directorio de las tres tablas")
    args = parser.parse_args()
    output_dir = args.salida or args.repo / "audit/inicios_pm10_h1_models"
    try:
        detail, summary = evaluate(args.repo, args.referencia)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "onset_alerts_h1_by_station_stratum.csv", DETAIL_HEADER, detail)
        write_csv(output_dir / "onset_alerts_h1.csv", SUMMARY_HEADER, summary)
        (output_dir / "onset_alerts_h1.tex").write_text(latex_table(summary), encoding="utf-8")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Evaluación interrumpida: {exc}\n")
    print(f"Control superado: 857 orígenes, 2.500 días-estación elegibles, 28 inicios. Tablas en {output_dir}")


if __name__ == "__main__":
    main()
