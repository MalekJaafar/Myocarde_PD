"""Indicateurs clés (KPIs) calculés sur la table des patients.

Chaque indicateur est une petite fonction, testée dans tests/test_kpis.py.
Les noms de colonnes viennent de config/kpis.toml et config/data.toml.
"""

import pandas as pd

from cardiac_pipeline.config import load_config

KPIS = load_config("kpis.toml")["kpis"]
TARGET = load_config("data.toml")["selection"]["target"]


def patient_count(table: pd.DataFrame) -> int:
    """Nombre de patients dans la table."""

    return len(table)


def heart_failure_rate(table: pd.DataFrame) -> float:
    """Part des patients qui ont développé une insuffisance cardiaque chronique (cible = 1)."""
    return float(table[TARGET].mean())


def mean_age(table: pd.DataFrame) -> float:
    """Âge moyen des patients, sans compter les âges manquants."""
    return float(table[KPIS["age_column"]].mean())


def hypertension_share(table: pd.DataFrame) -> float:
    """Part des patients hypertendus, parmi ceux dont la valeur est connue."""
    hypertension = table[KPIS["hypertension_column"]].dropna()

    return float((hypertension >= KPIS["hypertension_min"]).mean())


def heart_failure_rate_by_batch(table: pd.DataFrame, batch_column: str) -> pd.Series:
    """Taux d'insuffisance cardiaque dans chaque lot de patients (0 = historique)."""
    return table.groupby(batch_column)[TARGET].mean()
