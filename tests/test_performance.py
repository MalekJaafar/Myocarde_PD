"""Tests des performances du modèle sur les nouveaux lots."""

import numpy as np
import pandas as pd
import pytest

from cardiac_pipeline.config import load_config
from cardiac_pipeline.performance import evaluate_batches

BATCH = load_config("replay.toml")["replay"]["batch_column"]
TARGET = load_config("data.toml")["selection"]["target"]

CARD = {
    "input_features": ["score"],
    "target": TARGET,
    "default_threshold": 0.5,
}


class FakeModel:
    """Modèle fictif pour tester les calculs."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        probabilites = X["score"].to_numpy()
        return np.column_stack([1 - probabilites, probabilites])


def test_no_new_patients():
    donnees = pd.DataFrame(
        {
            BATCH: [0, 0],
            TARGET: [0, 1],
            "score": [0.2, 0.8],
        }
    )

    resultat = evaluate_batches(donnees, FakeModel(), CARD)

    assert resultat.empty


def test_performance_excludes_historical_patients():
    donnees = pd.DataFrame(
        {
            BATCH: [0, 1, 1, 1, 1],
            TARGET: [1, 1, 0, 1, 0],
            "score": [0.1, 0.9, 0.8, 0.4, 0.1],
        }
    )

    resultat = evaluate_batches(donnees, FakeModel(), CARD).iloc[0]

    assert resultat["lot"] == 1
    assert resultat["patients"] == 4
    assert resultat["precision"] == pytest.approx(0.5)
    assert resultat["recall"] == pytest.approx(0.5)
    assert resultat["f1"] == pytest.approx(0.5)
    assert resultat["roc_auc"] == pytest.approx(0.75)


def test_auc_unavailable_with_one_class():
    donnees = pd.DataFrame(
        {
            BATCH: [1, 1],
            TARGET: [0, 0],
            "score": [0.1, 0.2],
        }
    )

    resultat = evaluate_batches(donnees, FakeModel(), CARD).iloc[0]

    assert pd.isna(resultat["roc_auc"])
