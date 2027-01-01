"""Tests du monitoring et de l'alerte simulée.

On fabrique une petite table de patients arrivés : on connaît la bonne réponse à l'avance.
Les noms de colonnes et les seuils sont lus dans la configuration.
"""

import json
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cardiac_pipeline import monitoring
from cardiac_pipeline.config import load_config

MONITORING = load_config("monitoring.toml")["monitoring"]
REPLAY = load_config("replay.toml")["replay"]
LOT = REPLAY["batch_column"]
DATE = REPLAY["date_column"]
COLONNES = MONITORING["columns"]
AGE_MAX = MONITORING["max_age_days"]

JOUR_HISTORIQUE = date(2026, 12, 28)
JOUR_LOT_1 = date(2026, 12, 29)


def table_arrivee(lot_1: bool = True) -> pd.DataFrame:
    """60 patients d'historique (lot 0), et 20 patients du lot 1 si demandé."""
    hasard = np.random.default_rng(0)
    morceaux = []
    for lot, nombre, jour in [(0, 60, JOUR_HISTORIQUE), (1, 20, JOUR_LOT_1)]:
        if lot == 1 and not lot_1:
            continue
        morceau = pd.DataFrame(
            hasard.normal(100, 10, size=(nombre, len(COLONNES))), columns=COLONNES
        )
        morceau[LOT] = lot
        morceau[DATE] = pd.Timestamp(jour)
        morceaux.append(morceau)
    return pd.concat(morceaux, ignore_index=True)


def test_reference_is_history_and_current_is_last_batch():
    reference, actuel = monitoring.split_reference_current(table_arrivee())

    assert set(reference[LOT]) == {0}
    assert set(actuel[LOT]) == {1}
    assert len(reference) == 60
    assert len(actuel) == 20


def test_current_is_empty_when_only_history_has_arrived():
    reference, actuel = monitoring.split_reference_current(table_arrivee(lot_1=False))

    assert len(reference) == 60
    assert actuel.empty


def test_freshness_ok_the_day_after_the_last_batch():
    resultat = monitoring.freshness(table_arrivee(), today=date(2026, 12, 30))

    assert resultat["last_batch"] == 1
    assert resultat["age_days"] == 1
    assert resultat["ok"]


def test_freshness_fails_when_no_batch_arrives_for_too_long():
    # Le dernier lot date du 29/12 : quelques jours plus tard que le maximum, c'est périmé
    trop_tard = JOUR_LOT_1 + timedelta(days=AGE_MAX + 1)

    resultat = monitoring.freshness(table_arrivee(), today=trop_tard)

    assert not resultat["ok"]


def test_completeness_fails_when_the_last_batch_is_too_incomplete():
    _, actuel = monitoring.split_reference_current(table_arrivee())
    actuel = actuel.copy()
    actuel[COLONNES] = np.nan  # 100 % de valeurs manquantes

    resultat = monitoring.completeness(actuel)

    assert resultat["missing_share"] == 1.0
    assert not resultat["ok"]


def test_completeness_is_ok_when_there_is_no_new_batch():
    resultat = monitoring.completeness(pd.DataFrame(columns=COLONNES))

    assert resultat["patients"] == 0
    assert resultat["ok"]


def test_drift_does_not_block_the_workflow():
    # Une dérive est signalée dans le rapport, mais ce n'est pas une erreur des données
    resume = {
        "freshness": {"ok": True, "age_days": 0},
        "completeness": {"ok": True, "missing_share": 0.0},
        "drift": {COLONNES[0]: {"score": 0.9, "threshold": 0.35, "drifted": True}},
    }

    assert monitoring.failed_checks(resume) == []


def test_failed_checks_lists_stale_and_incomplete_data():
    resume = {
        "freshness": {"ok": False, "age_days": 10},
        "completeness": {"ok": False, "missing_share": 0.8},
        "drift": {},
    }

    problemes = monitoring.failed_checks(resume)

    assert len(problemes) == 2


def test_run_writes_the_json_and_html_reports(tmp_path):
    chemin_table = tmp_path / "patients_arrives.parquet"
    table_arrivee().to_parquet(chemin_table, index=False)
    dossier_rapports = tmp_path / "reports"

    resume = monitoring.run(chemin_table, dossier_rapports, today=JOUR_LOT_1)

    assert (dossier_rapports / "monitoring.html").exists()
    contenu = json.loads((dossier_rapports / "monitoring.json").read_text(encoding="utf-8"))
    assert contenu["patients_arrived"] == 80
    assert contenu["reference_patients"] == 60
    # Une dérive calculée pour chaque colonne surveillée
    assert set(resume["drift"]) == set(COLONNES)


def test_simulated_alert_check_exits_with_code_1(monkeypatch):
    # Alerte simulée : des données périmées, le workflow doit devenir rouge (code de sortie 1)
    resume_perime = {
        "freshness": {"ok": False, "age_days": 10},
        "completeness": {"ok": True, "missing_share": 0.0},
        "drift": {},
    }
    monkeypatch.setattr(monitoring, "run", lambda: resume_perime)
    monkeypatch.setattr(sys, "argv", ["monitoring", "--check"])

    with pytest.raises(SystemExit) as sortie:
        monitoring.main()

    assert sortie.value.code == 1
