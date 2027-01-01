"""Export du modèle MLflow et de sa carte descriptive."""

import argparse
import json

import joblib
import mlflow.sklearn
from mlflow import MlflowClient

from cardiac_pipeline.config import (
    MODEL_CARD_PATH,
    MODEL_FILE,
    MODELS_DIR,
    load_config,
)
from cardiac_pipeline.train import setup_mlflow


def export_model(version: str) -> None:
    """Exporte une version du modèle enregistré dans MLflow."""

    setup_mlflow()

    config = load_config("model.toml")["mlflow"]
    nom = config["registered_model_name"]

    client = MlflowClient()

    version_modele = client.get_model_version(nom, version)

    if version_modele.status != "READY":
        raise RuntimeError("Le modèle n'est pas disponible.")

    # Récupération des résultats de l'expérimentation
    run = client.get_run(version_modele.run_id)

    # Chargement du pipeline complet
    modele = mlflow.sklearn.load_model(f"models:/{nom}/{version}")

    # Récupération des hyperparamètres
    parametres = modele.named_steps["modele"].get_params(deep=False)

    cible = load_config("data.toml")["selection"]["target"]

    # Construction de la carte du modèle
    carte = {
        "model_name": nom,
        "model_version": version,
        "algorithm": type(modele.named_steps["modele"]).__name__,
        "run_id": version_modele.run_id,
        "target": cible,
        "training_patients": int(run.data.params["nb_train"]),
        "test_patients": int(run.data.params["nb_test"]),
        "input_features": modele.feature_names_in_.tolist(),
        "hyperparameters": parametres,
        "selection_metric": "cv_f1",
        "metrics": run.data.metrics,
        "classes": modele.classes_.tolist(),
        "default_threshold": 0.5,
        "intended_use": "Projet universitaire de classification",
        "limitations": [
            "Jeu de données historique de taille limitée.",
            "Classes déséquilibrées.",
            "Présence de faux négatifs.",
            "Absence de validation clinique externe.",
            "Modèle non destiné à une utilisation clinique réelle.",
        ],
    }

    # Création du dossier d'export
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Sauvegarde du pipeline
    joblib.dump(modele, MODEL_FILE, compress=3)

    # Sauvegarde de la carte au format JSON
    MODEL_CARD_PATH.write_text(
        json.dumps(carte, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Modèle exporté :", MODEL_FILE)
    print("Model Card :", MODEL_CARD_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exporter un modèle depuis MLflow.")

    parser.add_argument(
        "--version",
        required=True,
        help="Version du modèle MLflow à exporter.",
    )

    args = parser.parse_args()

    export_model(args.version)
