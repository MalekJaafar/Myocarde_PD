"""Tests des indicateurs clés (KPIs).

On utilise de petits tableaux inventés : on connaît la bonne réponse à l'avance.
"""

import pandas as pd
import pytest

from cardiac_pipeline import kpis
from cardiac_pipeline.config import load_config

KPIS = load_config("kpis.toml")["kpis"]
CIBLE = load_config("data.toml")["selection"]["target"]
AGE = KPIS["age_column"]
HYPERTENSION = KPIS["hypertension_column"]
SEUIL = KPIS["hypertension_min"]


def petite_table() -> pd.DataFrame:
    """4 patients inventés : 1 malade sur 4, et 2 hypertendus sur 3 valeurs connues."""
    return pd.DataFrame(
        {
            AGE: [50.0, 60.0, 70.0, None],
            HYPERTENSION: [0, SEUIL, SEUIL + 1, None],
            CIBLE: [0, 1, 0, 0],
            "lot": [0, 0, 1, 1],
        }
    )


def test_patient_count():
    assert kpis.patient_count(petite_table()) == 4


def test_heart_failure_rate():
    # 1 patient sur 4 a la cible à 1
    assert kpis.heart_failure_rate(petite_table()) == pytest.approx(0.25)


def test_mean_age_ignores_missing_values():
    # (50 + 60 + 70) / 3 = 60 : l'âge manquant n'est pas compté comme 0
    assert kpis.mean_age(petite_table()) == pytest.approx(60.0)


def test_hypertension_share_among_known_values():
    # 3 valeurs connues : 0 (non), SEUIL (oui), SEUIL + 1 (oui) -> 2 sur 3
    assert kpis.hypertension_share(petite_table()) == pytest.approx(2 / 3)


def test_heart_failure_rate_by_batch():
    # lot 0 : cibles 0 et 1 -> 0.5 ; lot 1 : cibles 0 et 0 -> 0.0
    taux = kpis.heart_failure_rate_by_batch(petite_table(), batch_column="lot")
    assert taux[0] == pytest.approx(0.5)
    assert taux[1] == pytest.approx(0.0)
