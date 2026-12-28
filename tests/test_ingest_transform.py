"""Tests des fonctions de lecture et de transformation des données."""

import pandas as pd

from cardiac_pipeline.config import RAW_DATA_PATH, VARIABLES_PATH, load_config
from cardiac_pipeline.ingest import load_data
from cardiac_pipeline.transform import build_main_table

# Toutes les valeurs attendues viennent de la configuration, pas du code
SELECTION = load_config("data.toml")["selection"]
TYPES = load_config("variables.toml")["types"]


def test_load_data_reads_all_patients_and_columns():
    donnees = load_data()

    # Autant de lignes que dans le fichier brut, autant de colonnes que de noms
    nombre_de_lignes = len(RAW_DATA_PATH.read_text().splitlines())
    nombre_de_noms = len(pd.read_csv(VARIABLES_PATH))

    assert donnees.shape == (nombre_de_lignes, nombre_de_noms)
    assert donnees.columns[0] == SELECTION["identifier"]


def test_load_data_turns_question_marks_into_missing_values():
    # Dans MI.data, les cases vides sont écrites "?" : elles doivent devenir NaN
    donnees = load_data()

    # Si un "?" était resté du texte, ces colonnes ne seraient pas numériques
    for colonne in TYPES["numeric"]:
        assert pd.api.types.is_numeric_dtype(donnees[colonne])
    assert donnees[TYPES["numeric"]].isna().sum().sum() > 0


def test_build_main_table_keeps_only_admission_variables():
    # Aucune information connue APRÈS l'admission ne doit entrer dans la table
    table = build_main_table(load_data())

    assert table.shape[1] == len(SELECTION["features"]) + 1  # les variables + la cible
    assert SELECTION["identifier"] not in table.columns
    assert table.columns[-1] == SELECTION["target"]
    for variable in SELECTION["post_admission_variables"] + SELECTION["other_outcomes"]:
        assert variable not in table.columns


def test_build_main_table_independent_of_column_order():
    """Vérifie que l'ordre des colonnes sources n'affecte pas la transformation."""
    df = load_data()

    expected = build_main_table(df)

    # Inversion de l'ordre des colonnes sources
    reordered_df = df.loc[:, df.columns[::-1]]

    result = build_main_table(reordered_df)

    assert result.equals(expected)


def test_build_main_table_matches_previous_selection():
    """Vérifie l'absence de régression par rapport à l'ancienne sélection, sans positions."""
    df = load_data()

    # Les groupes de colonnes exclues, rangés dans un dictionnaire par nom de groupe
    excluded_groups = {
        "identifiant": [SELECTION["identifier"]],
        "variables_apres_admission": SELECTION["post_admission_variables"],
        "autres_resultats": SELECTION["other_outcomes"],
        "cible": [SELECTION["target"]],
    }
    excluded_columns = [column for group in excluded_groups.values() for column in group]

    # L'ancienne sélection : toutes les autres colonnes, dans l'ordre du fichier, puis la cible
    kept_columns = [column for column in df.columns if column not in excluded_columns]
    expected = df[kept_columns + [SELECTION["target"]]].copy()

    result = build_main_table(df)

    assert result.equals(expected)
