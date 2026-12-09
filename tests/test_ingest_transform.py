"""Tests des fonctions de lecture et de transformation des données."""

import pandas as pd

from cardiac_pipeline.ingest import load_data
from cardiac_pipeline.transform import build_main_table

# Les 9 variables mesurées APRÈS l'admission (numéros UCI 93 à 95 et 100 à 105)
VARIABLES_APRES_ADMISSION = [
    "R_AB_1_n", "R_AB_2_n", "R_AB_3_n", "NA_R_1_n", "NA_R_2_n",
    "NA_R_3_n", "NOT_NA_1_n", "NOT_NA_2_n", "NOT_NA_3_n",
]  # fmt: skip


def test_load_data_reads_all_patients_and_columns():
    donnees = load_data()

    assert donnees.shape == (1700, 124)
    assert donnees.columns[0] == "ID"


def test_load_data_turns_question_marks_into_missing_values():
    # Dans MI.data, les cases vides sont écrites "?" : elles doivent devenir NaN
    donnees = load_data()

    assert pd.api.types.is_numeric_dtype(donnees["AGE"])
    assert donnees["AGE"].isna().sum() > 0


def test_build_main_table_keeps_only_admission_variables():
    # Aucune information connue APRÈS l'admission ne doit entrer dans la table
    table = build_main_table(load_data())

    assert table.shape[1] == 103  # 102 variables + la cible
    assert "ID" not in table.columns
    assert table.columns[-1] == "ZSN"
    for variable in VARIABLES_APRES_ADMISSION:
        assert variable not in table.columns
