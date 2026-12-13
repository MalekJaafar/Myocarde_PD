"""Vérification des données avant leur utilisation et leur enregistrement."""

import pandas as pd
import pandera.pandas as pa

from cardiac_pipeline.config import load_config

# Chargement des configurations
VALIDATION = load_config("validation.toml")
SELECTION = load_config("data.toml")["selection"]

# Récupération des paramètres de sélection
IDENTIFIER = SELECTION["identifier"]
TARGET = SELECTION["target"]
VARIABLES_APRES_ADMISSION = SELECTION["post_admission_variables"]

# Schéma des données brutes
RAW_SCHEMA = pa.DataFrameSchema(
    {
        IDENTIFIER: pa.Column(
            int,
            unique=VALIDATION["identifier"]["unique"],
            nullable=VALIDATION["identifier"]["nullable"],
        ),
        "AGE": pa.Column(
            float,
            pa.Check.in_range(
                VALIDATION["age"]["min"],
                VALIDATION["age"]["max"],
            ),
            nullable=VALIDATION["age"]["nullable"],
        ),
        "SEX": pa.Column(
            int,
            pa.Check.isin(VALIDATION["sex"]["allowed_values"]),
            nullable=VALIDATION["sex"]["nullable"],
        ),
        "S_AD_ORIT": pa.Column(
            float,
            pa.Check.in_range(
                VALIDATION["blood_pressure"]["min"],
                VALIDATION["blood_pressure"]["max"],
            ),
            nullable=VALIDATION["blood_pressure"]["nullable"],
        ),
        "D_AD_ORIT": pa.Column(
            float,
            pa.Check.in_range(
                VALIDATION["blood_pressure"]["min"],
                VALIDATION["blood_pressure"]["max"],
            ),
            nullable=VALIDATION["blood_pressure"]["nullable"],
        ),
        TARGET: pa.Column(
            int,
            pa.Check.isin(VALIDATION["target"]["allowed_values"]),
            nullable=VALIDATION["target"]["nullable"],
        ),
    },
    strict=VALIDATION["schema"]["strict"],
)

# Schéma de la table principale
MAIN_TABLE_SCHEMA = pa.DataFrameSchema(
    {
        TARGET: pa.Column(
            int,
            pa.Check.isin(VALIDATION["target"]["allowed_values"]),
            nullable=VALIDATION["target"]["nullable"],
        ),
    },
    strict=VALIDATION["schema"]["strict"],
    checks=pa.Check(
        lambda df: not any(colonne in df.columns for colonne in VARIABLES_APRES_ADMISSION),
        error="aucune variable mesurée après l'admission",
    ),
)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifie les données brutes."""
    return RAW_SCHEMA.validate(df, lazy=VALIDATION["schema"]["lazy"])


def validate_main_table(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifie la table principale avant son enregistrement."""
    return MAIN_TABLE_SCHEMA.validate(df, lazy=VALIDATION["schema"]["lazy"])
