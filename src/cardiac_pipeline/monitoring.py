"""Monitoring des patients arrivés (TP6) : les données sont-elles à jour, complètes, stables ?

On compare le dernier lot de patients arrivés à l'historique (lot 0).

uv run python -m cardiac_pipeline.monitoring
    écrit reports/monitoring.html et reports/monitoring.json
uv run python -m cardiac_pipeline.monitoring --check
    pareil, et code de sortie 1 si un contrôle échoue
"""

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from cardiac_pipeline.config import ARRIVED_PATH, REPORTS_DIR, load_config

logger = logging.getLogger(__name__)

MONITORING = load_config("monitoring.toml")["monitoring"]
REPLAY = load_config("replay.toml")["replay"]
BATCH = REPLAY["batch_column"]
DATE = REPLAY["date_column"]
COLUMNS = MONITORING["columns"]


def split_reference_current(arrived: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Référence = l'historique (lot 0). Actuel = le dernier lot arrivé.

    Si seul l'historique est arrivé, le tableau « actuel » est vide.
    """
    reference = arrived[arrived[BATCH] == 0]
    last_batch = arrived[BATCH].max()
    current = arrived[(arrived[BATCH] == last_batch) & (arrived[BATCH] > 0)]
    return reference, current


def freshness(arrived: pd.DataFrame, today: date | None = None) -> dict:
    """Âge du dernier lot arrivé, en jours."""
    today = today or date.today()
    last_date = arrived[DATE].max().date()
    age_days = (today - last_date).days
    return {
        "last_batch": int(arrived[BATCH].max()),
        "last_date": last_date.isoformat(),
        "age_days": age_days,
        "ok": age_days <= MONITORING["max_age_days"],
    }


def completeness(current: pd.DataFrame) -> dict:
    """Part de valeurs manquantes dans le dernier lot, sur les colonnes surveillées."""
    if current.empty:
        # Pas encore de nouveau lot : rien à contrôler
        return {"patients": 0, "missing_share": 0.0, "ok": True}

    missing_share = float(current[COLUMNS].isna().mean().mean())
    return {
        "patients": len(current),
        "missing_share": round(missing_share, 4),
        "ok": missing_share <= MONITORING["max_missing_share"],
    }


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    """Lance Evidently sur les colonnes surveillées, enregistre la page HTML,
    et renvoie la dérive de chaque colonne."""
    if current.empty:
        return {}

    report = Report(
        [
            DataDriftPreset(
                columns=COLUMNS,
                method=MONITORING["drift_method"],
                threshold=MONITORING["drift_threshold"],
            ),
            DataSummaryPreset(),
        ]
    )
    snapshot = report.run(current[COLUMNS], reference[COLUMNS])
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    # On récupère, pour chaque colonne, le score de dérive et le seuil d'Evidently
    drift = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if str(config.get("type", "")).endswith("ValueDrift"):
            score = float(metric["value"])
            threshold = float(config["threshold"])
            drift[config["column"]] = {
                "score": round(score, 4),
                "threshold": threshold,
                "drifted": score > threshold,
            }
    return drift


def run(
    arrived_path: Path = ARRIVED_PATH,
    reports_dir: Path = REPORTS_DIR,
    today: date | None = None,
) -> dict:
    """Calcule tous les contrôles et écrit reports/monitoring.html et reports/monitoring.json."""
    today = today or date.today()
    arrived = pd.read_parquet(arrived_path)
    reference, current = split_reference_current(arrived)

    summary = {
        "generated_on": today.isoformat(),
        "patients_arrived": len(arrived),
        "reference_patients": len(reference),
        "freshness": freshness(arrived, today),
        "completeness": completeness(current),
        "drift": drift_report(reference, current, reports_dir / "monitoring.html"),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(summary, indent=2, ensure_ascii=False)
    (reports_dir / "monitoring.json").write_text(json_text, encoding="utf-8")
    return summary


def failed_checks(summary: dict) -> list[str]:
    """Les contrôles qui doivent arrêter le workflow. La dérive est signalée, mais ne bloque pas."""
    problems = []
    if not summary["freshness"]["ok"]:
        age = summary["freshness"]["age_days"]
        problems.append(f"données périmées : le dernier lot a {age} jours")
    if not summary["completeness"]["ok"]:
        share = summary["completeness"]["missing_share"]
        problems.append(f"trop de valeurs manquantes dans le dernier lot : {share:.0%}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitoring des patients arrivés.")
    parser.add_argument(
        "--check", action="store_true", help="code de sortie 1 si un contrôle échoue"
    )
    args = parser.parse_args()

    summary = run()
    logger.info("Fraîcheur : %s", summary["freshness"])
    logger.info("Complétude : %s", summary["completeness"])
    for column, result in summary["drift"].items():
        logger.info("Dérive %s : %s", column, result)

    problems = failed_checks(summary)
    for problem in problems:
        logger.error("CONTRÔLE ÉCHOUÉ : %s", problem)
    if args.check and problems:
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
