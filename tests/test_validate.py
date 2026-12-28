"""Tests des schémas de validation."""

import pandas as pd
import pandera.errors
import pytest

from cardiac_pipeline.config import load_config
from cardiac_pipeline.validate import RAW_SCHEMA, validate_main_table, validate_raw


def petit_tableau_brut() -> pd.DataFrame:
    """Trois patients corrects, avec les colonnes vérifiées par le schéma brut."""
    return pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "AGE": [77.0, 55.0, None],
            "SEX": [1, 0, 1],
            "S_AD_KBRIG": [170.0, 130.0, None],
            "D_AD_KBRIG": [100.0, 80.0, None],
            "S_AD_ORIT": [180.0, 120.0, None],
            "D_AD_ORIT": [100.0, 90.0, None],
            "ZSN": [0, 1, 0],
        }
    )


def test_validate_raw_accepts_correct_data():
    validate_raw(petit_tableau_brut())


def test_validate_raw_refuses_question_marks():
    # Le problème du projet : "?" lu comme du texte au lieu d'une case vide
    tableau = petit_tableau_brut()
    tableau["AGE"] = ["77", "55", "?"]
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(tableau)


def test_validate_main_table_refuses_post_admission_variable():
    tableau = pd.DataFrame({"AGE": [60.0, 70.0], "R_AB_1_n": [0, 1], "ZSN": [0, 1]})
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_main_table(tableau)


def test_validate_main_table_refuses_missing_target():
    tableau = pd.DataFrame({"AGE": [60.0, 70.0], "ZSN": [0, None]})
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_main_table(tableau)


@pytest.mark.parametrize(
    "column, value",
    [
        ("AGE", 17.0),
        ("AGE", 111.0),
        ("S_AD_KBRIG", -1.0),
        ("D_AD_KBRIG", 301.0),
        ("S_AD_ORIT", -1.0),
        ("S_AD_ORIT", 301.0),
        ("D_AD_ORIT", -1.0),
        ("D_AD_ORIT", 301.0),
        ("SEX", 2),
        ("ZSN", 2),
    ],
)
def test_validate_raw_refuses_invalid_values(column, value):
    """Vérifie le rejet des valeurs non conformes aux contraintes."""
    tableau = petit_tableau_brut()
    tableau.loc[0, column] = value

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(tableau)


def test_validate_raw_refuses_duplicate_identifier():
    """Vérifie le rejet des identifiants en double."""
    tableau = petit_tableau_brut()
    tableau["ID"] = [1, 1, 3]

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(tableau)


def test_validate_main_table_refuses_invalid_target():
    """Vérifie le rejet des valeurs non autorisées pour la cible."""
    tableau = pd.DataFrame({"AGE": [60.0, 70.0], "ZSN": [0, 2]})

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_main_table(tableau)


def test_validate_main_table_accepts_correct_data():
    """Vérifie l'acceptation d'une table principale valide."""
    tableau = pd.DataFrame({"AGE": [60.0, 70.0], "ZSN": [0, 1]})

    validate_main_table(tableau)


def test_raw_schema_checks_every_blood_pressure_of_the_group():
    """Les 4 pressions du groupe de variables.toml sont toutes vérifiées."""
    groupe = load_config("variables.toml")["groups"]["blood_pressure"]

    for colonne in groupe:
        assert colonne in RAW_SCHEMA.columns


def test_raw_schema_follows_the_column_rules():
    """Chaque colonne citée dans les règles de validation.toml est dans le schéma."""
    validation = load_config("validation.toml")

    for nom_regle in validation["schema"]["column_rules"]:
        for colonne in validation[nom_regle].get("columns", []):
            assert colonne in RAW_SCHEMA.columns
