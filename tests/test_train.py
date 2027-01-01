"""Tests de l'entraînement des modèles (train.py).

On ne lance pas les 9 entraînements complets (trop long) : on teste les fonctions
une par une, sur de petits tableaux inventés. Les paramètres sont lus dans model.toml.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from cardiac_pipeline import train
from cardiac_pipeline.config import load_config

MODEL = load_config("model.toml")
CV = MODEL["cv"]
ALGORITHMES = list(MODEL["models"])
TYPES = load_config("variables.toml")["types"]
NUMERIQUE = TYPES["numeric"][0]
BINAIRE = TYPES["binary"][0]


def test_select_best_model_takes_the_highest_f1():
    resultats = {
        "modele_a": {"cv_f1": 0.40},
        "modele_b": {"cv_f1": 0.55},
        "modele_c": {"cv_f1": 0.31},
    }

    assert train.select_best_model(resultats) == "modele_b"


def test_cross_validation_follows_the_configuration():
    interne = train.build_cv(internal=True)
    externe = train.build_cv(internal=False)

    assert interne.n_splits == CV["inner_folds"]
    assert externe.n_splits == CV["outer_folds"]
    # Des graines différentes : les deux découpages ne sont pas les mêmes
    assert interne.random_state == CV["inner_random_state"]
    assert externe.random_state == CV["outer_random_state"]


def test_build_models_gives_three_versions_of_each_algorithm():
    modeles = train.build_models()

    # 3 algorithmes x (standard, équilibré, optimisé) = 9 modèles
    assert len(modeles) == 3 * len(ALGORITHMES)
    for nom in ALGORITHMES:
        assert isinstance(modeles[f"{nom}_standard"], Pipeline)
        assert isinstance(modeles[f"{nom}_balanced"], Pipeline)
        assert isinstance(modeles[f"{nom}_optimized"], GridSearchCV)


def test_every_model_starts_with_the_preprocessing():
    # Le prétraitement est DANS le pipeline : il est réappris à chaque pli (pas de fuite)
    for nom, modele in train.build_models().items():
        pipeline = modele.estimator if isinstance(modele, GridSearchCV) else modele
        assert pipeline.steps[0][0] == "pretraitement", nom


def test_balanced_models_use_the_configured_class_weight():
    modeles = train.build_models()

    for nom in ALGORITHMES:
        equilibre = modeles[f"{nom}_balanced"].named_steps["modele"]
        assert equilibre.class_weight == MODEL["training"]["class_weight"]


def test_grid_replaces_none_text_by_python_none():
    # Dans le TOML, on ne peut pas écrire None : on écrit "none", et train.py le convertit
    grille = train.build_models()["random_forest_optimized"].param_grid

    assert None in grille["modele__max_depth"]
    assert "none" not in grille["modele__max_depth"]


def test_evaluate_test_returns_scores_between_0_and_1():
    hasard = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            NUMERIQUE: hasard.normal(60, 10, 80),
            BINAIRE: hasard.integers(0, 2, 80).astype(float),
        }
    )
    y = pd.Series([1 if i % 4 == 0 else 0 for i in range(80)])
    modele = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)

    scores = train.evaluate_test(modele, X, y)

    assert set(scores) == {"test_f1", "test_precision", "test_recall", "test_roc_auc"}
    assert all(0 <= valeur <= 1 for valeur in scores.values())
