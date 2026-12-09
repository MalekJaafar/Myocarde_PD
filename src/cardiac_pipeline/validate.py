"""Vérifier les données avant de s'en servir et avant de les enregistrer."""

import pandas as pd
import pandera.pandas as pa

# Les variables mesurées après l'admission : elles ne doivent jamais entrer dans la table
VARIABLES_APRES_ADMISSION = [
    "R_AB_1_n", "R_AB_2_n", "R_AB_3_n", "NA_R_1_n", "NA_R_2_n",
    "NA_R_3_n", "NOT_NA_1_n", "NOT_NA_2_n", "NOT_NA_3_n",
]  # fmt: skip

# Schéma des données brutes (MI.data avec ses noms de colonnes)
RAW_SCHEMA = pa.DataFrameSchema(
    {
        "ID": pa.Column(int, unique=True, nullable=False),
        # Problème rencontré pendant le projet : les cases vides sont écrites "?".
        # Si on oublie na_values="?", AGE devient du texte et la validation échoue.
        "AGE": pa.Column(float, pa.Check.in_range(18, 110), nullable=True),
        "SEX": pa.Column(int, pa.Check.isin([0, 1])),
        "S_AD_ORIT": pa.Column(float, pa.Check.in_range(0, 300), nullable=True),
        "D_AD_ORIT": pa.Column(float, pa.Check.in_range(0, 300), nullable=True),
        "ZSN": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=False,  # les 118 autres colonnes sont autorisées
)

# Schéma de la table principale, juste avant de l'enregistrer
MAIN_TABLE_SCHEMA = pa.DataFrameSchema(
    {
        "ZSN": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),  # pas de cible vide
    },
    strict=False,
    checks=pa.Check(
        lambda df: not any(colonne in df.columns for colonne in VARIABLES_APRES_ADMISSION),
        error="aucune variable mesurée après l'admission",
    ),
)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifier les données brutes. lazy=True donne tous les problèmes d'un coup."""
    return RAW_SCHEMA.validate(df, lazy=True)


def validate_main_table(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifier la table principale avant de l'écrire sur le disque."""
    return MAIN_TABLE_SCHEMA.validate(df, lazy=True)
