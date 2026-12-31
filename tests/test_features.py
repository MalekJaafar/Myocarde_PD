"""Tests du prétraitement des données (features.py).

On utilise surtout de petits tableaux inventés : on connaît la bonne réponse à l'avance.
Les noms de colonnes et les paramètres sont lus dans la configuration.
"""

import math

import numpy as np
import pandas as pd

from cardiac_pipeline import features
from cardiac_pipeline.config import load_config
from cardiac_pipeline.ingest import load_data
from cardiac_pipeline.replay import batch_numbers

MODEL = load_config("model.toml")
SELECTION = load_config("data.toml")["selection"]
TYPES = load_config("variables.toml")["types"]

CIBLE = SELECTION["target"]
IDENTIFIANT = SELECTION["identifier"]
SEUIL_MANQUANTS = MODEL["preprocessing"]["missing_threshold"]

# Une colonne de chaque type, prise dans variables.toml
NUMERIQUE = TYPES["numeric"][0]
BINAIRE = TYPES["binary"][0]
ORDINALE = TYPES["ordinal"][0]
NOMINALE = TYPES["nominal"][0]


def petite_table(nombre_patients: int = 40) -> pd.DataFrame:
    """Tableau inventé : 1 patient malade sur 4, avec quelques valeurs manquantes."""
    lignes = []
    for i in range(nombre_patients):
        lignes.append(
            {
                NUMERIQUE: np.nan if i % 7 == 0 else float(40 + i),
                BINAIRE: np.nan if i % 9 == 0 else float(i % 2),
                ORDINALE: float(i % 4),
                NOMINALE: np.nan if i % 11 == 0 else float(i % 3),
                CIBLE: 1 if i % 4 == 0 else 0,
            }
        )
    return pd.DataFrame(lignes)


def test_historical_table_keeps_only_batch_zero():
    # Les patients du rejeu (lots 1, 2, ...) ne doivent pas servir à l'entraînement
    donnees = load_data()
    lots = batch_numbers(donnees[IDENTIFIANT])
    identifiants_historique = set(donnees.loc[lots == 0, IDENTIFIANT])

    table = features.load_historical_table()

    assert len(table) == len(identifiants_historique)
    # La table finale n'a plus l'identifiant : on vérifie donc le nombre de lignes,
    # et que la cible est bien présente
    assert CIBLE in table.columns


def test_split_sizes_follow_the_configuration():
    table = petite_table(40)

    X_train, X_test, y_train, y_test = features.split_data(table)

    # scikit-learn arrondit la taille du test vers le haut
    taille_test = math.ceil(len(table) * MODEL["split"]["test_size"])
    assert len(X_test) == taille_test
    assert len(X_train) == len(table) - taille_test
    # La cible ne doit jamais rester dans les variables explicatives
    assert CIBLE not in X_train.columns
    assert CIBLE not in X_test.columns


def test_split_is_stratified_and_test_has_both_classes():
    table = petite_table(40)

    X_train, X_test, y_train, y_test = features.split_data(table)

    # Les deux classes (malade et non malade) sont dans le test
    assert set(y_test) == {0, 1}
    # Même proportion de malades dans le train, le test et le tableau complet (25 %)
    assert y_train.mean() == table[CIBLE].mean()
    assert y_test.mean() == table[CIBLE].mean()


def test_select_columns_drops_too_incomplete_variables():
    X = pd.DataFrame(
        {
            "complete": [1.0, 2.0, 3.0, 4.0],
            "vide": [np.nan, np.nan, np.nan, np.nan],
        }
    )

    gardees = features.select_columns(
        X,
        columns=["complete", "vide", "absente_du_tableau"],
        missing_threshold=SEUIL_MANQUANTS,
    )

    # 100 % de valeurs manquantes : au-dessus du seuil, donc retirée
    assert "vide" not in gardees
    assert "complete" in gardees
    # Une colonne qui n'existe pas est simplement ignorée
    assert "absente_du_tableau" not in gardees


def test_preprocessor_leaves_no_missing_values():
    X_train, X_test, y_train, y_test = features.split_data(petite_table(40))
    pretraitement = features.build_preprocessor()

    resultat = pretraitement.fit_transform(X_train)

    assert not np.isnan(resultat).any()
    assert not np.isnan(pretraitement.transform(X_test)).any()


def test_imputation_is_learned_on_train_only():
    # Pas de fuite de données : la médiane vient du train, jamais du test
    X_train, X_test, y_train, y_test = features.split_data(petite_table(40))
    X_test = X_test.copy()
    X_test[NUMERIQUE] = 1000.0  # des valeurs du test très différentes

    pretraitement = features.build_preprocessor()
    pretraitement.fit(X_train)
    pretraitement.transform(X_test)

    imputation = pretraitement.named_transformers_["num"].named_steps["imputation"]
    mediane_apprise = imputation.statistics_[0]

    assert mediane_apprise == X_train[NUMERIQUE].median()
    assert mediane_apprise != pd.concat([X_train, X_test])[NUMERIQUE].median()


def test_unknown_category_does_not_crash():
    X_train, X_test, y_train, y_test = features.split_data(petite_table(40))
    X_test = X_test.copy()
    X_test[NOMINALE] = 99.0  # une catégorie jamais vue pendant l'entraînement

    pretraitement = features.build_preprocessor()
    colonnes_train = pretraitement.fit_transform(X_train).shape[1]
    resultat_test = pretraitement.transform(X_test)

    # Même nombre de colonnes, et aucune erreur
    assert resultat_test.shape[1] == colonnes_train
