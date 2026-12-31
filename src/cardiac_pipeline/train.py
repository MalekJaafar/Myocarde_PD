"""Entraînement et comparaison des modèles de classification."""

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from cardiac_pipeline.config import (
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_DB_PATH,
    load_config,
)
from cardiac_pipeline.features import (
    build_preprocessor,
    load_historical_table,
    split_data,
)

MODEL = load_config("model.toml")

TRAINING = MODEL["training"]
CV = MODEL["cv"]
MLFLOW = MODEL["mlflow"]


def build_cv(internal: bool = True) -> StratifiedKFold:
    """Construit la validation croisée stratifiée."""

    prefix = "inner" if internal else "outer"

    return StratifiedKFold(
        n_splits=CV[f"{prefix}_folds"],
        shuffle=True,
        random_state=CV[f"{prefix}_random_state"],
    )


def build_models() -> dict:
    """Construit les modèles standards, équilibrés et optimisés."""

    algorithmes = {
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "svm": SVC,
    }

    modeles = {}

    for nom, algorithme in algorithmes.items():
        config = MODEL["models"][nom]

        parametres = {cle: valeur for cle, valeur in config.items() if cle != "grid"}

        # Modèle standard
        modeles[f"{nom}_standard"] = Pipeline(
            [
                ("pretraitement", build_preprocessor()),
                ("modele", algorithme(**parametres)),
            ]
        )

        # Modèle équilibré
        parametres_equilibres = {
            **parametres,
            "class_weight": TRAINING["class_weight"],
        }

        modeles[f"{nom}_balanced"] = Pipeline(
            [
                ("pretraitement", build_preprocessor()),
                ("modele", algorithme(**parametres_equilibres)),
            ]
        )

        # Grille des hyperparamètres
        grille = {
            f"modele__{cle}": [None if valeur == "none" else valeur for valeur in valeurs]
            for cle, valeurs in config["grid"].items()
        }

        # Modèle optimisé
        pipeline = Pipeline(
            [
                ("pretraitement", build_preprocessor()),
                ("modele", algorithme(**parametres_equilibres)),
            ]
        )

        modeles[f"{nom}_optimized"] = GridSearchCV(
            pipeline,
            param_grid=grille,
            cv=build_cv(),
            scoring=TRAINING["scoring"],
            n_jobs=TRAINING["n_jobs"],
        )

    return modeles


def evaluate_cv(modele, X_train, y_train) -> dict:
    """Évalue un modèle par validation croisée."""

    metriques = {
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

    scores = cross_validate(
        modele,
        X_train,
        y_train,
        cv=build_cv(internal=False),
        scoring=metriques,
        error_score="raise",
    )

    return {
        "cv_f1": float(scores["test_f1"].mean()),
        "cv_f1_std": float(scores["test_f1"].std()),
        "cv_precision": float(scores["test_precision"].mean()),
        "cv_recall": float(scores["test_recall"].mean()),
        "cv_roc_auc": float(scores["test_roc_auc"].mean()),
        "cv_fit_time": float(scores["fit_time"].mean()),
        "cv_score_time": float(scores["score_time"].mean()),
    }


def select_best_model(resultats: dict) -> str:
    """Sélectionne le modèle ayant le meilleur F1 moyen."""

    return max(
        resultats,
        key=lambda nom: resultats[nom]["cv_f1"],
    )


def setup_mlflow() -> str:
    """Configure le suivi local des expérimentations."""

    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    MLFLOW_ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    nom = MLFLOW["experiment_name"]

    if mlflow.get_experiment_by_name(nom) is None:
        mlflow.create_experiment(
            nom,
            artifact_location=MLFLOW_ARTIFACTS_DIR.as_uri(),
        )

    experiment = mlflow.set_experiment(nom)

    return experiment.experiment_id


def evaluate_test(modele, X_test, y_test) -> dict:
    """Calcule les performances du modèle sur le jeu de test."""

    predictions = modele.predict(X_test)

    if hasattr(modele, "decision_function"):
        scores = modele.decision_function(X_test)
    else:
        scores = modele.predict_proba(X_test)[:, 1]

    return {
        "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
        "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, scores)),
    }


def log_confusion_matrix(modele, X_test, y_test) -> None:
    """Enregistre la matrice de confusion dans MLflow."""

    predictions = modele.predict(X_test)

    affichage = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        cmap="Blues",
    )

    affichage.ax_.set_title("Matrice de confusion")
    affichage.figure_.tight_layout()

    mlflow.log_figure(
        affichage.figure_,
        "matrice_confusion.png",
    )

    plt.close(affichage.figure_)


def train_and_log(
    nom,
    modele,
    X_train,
    y_train,
    X_test,
    y_test,
    scores_cv,
    meilleur,
) -> None:
    """Entraîne un modèle et enregistre ses résultats dans MLflow."""

    with mlflow.start_run(run_name=nom):
        mlflow.log_metrics(scores_cv)

        mlflow.log_params(MODEL["split"])
        mlflow.log_params(MODEL["preprocessing"])
        mlflow.log_params(CV)

        mlflow.log_param("nb_train", len(X_train))
        mlflow.log_param("nb_test", len(X_test))

        # Entraînement sur toutes les données d'apprentissage
        modele.fit(X_train, y_train)

        # Récupération du pipeline optimisé si GridSearchCV
        if isinstance(modele, GridSearchCV):
            modele_final = modele.best_estimator_
            mlflow.log_dict(
                modele.param_grid,
                "grille_hyperparametres.json",
            )
        else:
            modele_final = modele

        parametres = modele_final.named_steps["modele"].get_params(deep=False)

        mlflow.log_params({f"modele_{cle}": valeur for cle, valeur in parametres.items()})

        # Évaluation sur le test
        scores_test = evaluate_test(
            modele_final,
            X_test,
            y_test,
        )

        mlflow.log_metrics(scores_test)

        log_confusion_matrix(modele_final, X_test, y_test)

        mlflow.set_tag("meilleur_modele", str(meilleur).lower())

        # Sauvegarde du pipeline complet
        signature = infer_signature(
            X_train,
            modele_final.predict(X_train),
        )

        model_info = mlflow.sklearn.log_model(
            modele_final,
            name="model",
            signature=signature,
            serialization_format="cloudpickle",
        )

        # Seul le meilleur modèle est ajouté au registre
        if meilleur:
            version = mlflow.register_model(
                model_uri=model_info.model_uri,
                name=MLFLOW["registered_model_name"],
            )

            print("Version du modèle enregistré :", version.version)

        print(nom, "- F1 test :", round(scores_test["test_f1"], 3))


def main() -> None:
    """Exécute le processus complet d'entraînement."""

    setup_mlflow()

    table = load_historical_table()

    X_train, X_test, y_train, y_test = split_data(table)

    print("Historique :", table.shape)
    print("Train :", X_train.shape)
    print("Test :", X_test.shape)

    modeles = build_models()

    resultats = {}

    # Comparaison des modèles sur les données d'apprentissage
    for nom, modele in modeles.items():
        print(f"Validation croisée : {nom}", flush=True)

        resultats[nom] = evaluate_cv(
            modele,
            X_train,
            y_train,
        )

        print("F1 moyen :", round(resultats[nom]["cv_f1"], 3))

    # Sélection avant toute évaluation sur le test
    meilleur = select_best_model(resultats)

    print("Meilleur modèle :", meilleur)

    # Entraînement final et enregistrement des résultats
    for nom, modele in modeles.items():
        print(f"Entraînement final : {nom}", flush=True)

        train_and_log(
            nom,
            modele,
            X_train,
            y_train,
            X_test,
            y_test,
            resultats[nom],
            meilleur=nom == meilleur,
        )

    print("Entraînement terminé.")


if __name__ == "__main__":
    main()
