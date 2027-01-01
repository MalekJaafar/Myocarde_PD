"""Évaluation du modèle sur les nouveaux patients."""

import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cardiac_pipeline.config import load_config

BATCH = load_config("replay.toml")["replay"]["batch_column"]


def evaluate_batches(arrived: pd.DataFrame, modele, card: dict) -> pd.DataFrame:
    """Calcule les performances du modèle pour chaque nouveau lot."""
    nouveaux = arrived[arrived[BATCH] > 0]

    features = card["input_features"]
    target = card["target"]
    seuil = card["default_threshold"]

    resultats = []

    for lot, patients in nouveaux.groupby(BATCH):
        patients = patients.dropna(subset=[target])

        if patients.empty:
            continue

        X = patients[features]
        y = patients[target]

        indice = list(modele.classes_).index(1)
        probabilites = modele.predict_proba(X)[:, indice]
        predictions = (probabilites >= seuil).astype(int)

        auc = None

        if y.nunique() == 2:
            auc = roc_auc_score(y, probabilites)

        resultats.append(
            {
                "lot": int(lot),
                "patients": len(patients),
                "precision": precision_score(y, predictions, zero_division=0),
                "recall": recall_score(y, predictions, zero_division=0),
                "f1": f1_score(y, predictions, zero_division=0),
                "roc_auc": auc,
            }
        )

    return pd.DataFrame(resultats)
