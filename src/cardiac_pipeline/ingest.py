"""Chargement des données brutes du projet."""

import pandas as pd

from cardiac_pipeline.config import RAW_DATA_PATH, VARIABLES_PATH, load_config

INGESTION = load_config("data.toml")["ingestion"]


def load_data() -> pd.DataFrame:
    """Charge les données brutes selon la configuration d'ingestion."""

    # Récupération des noms des colonnes
    variables = pd.read_csv(
        VARIABLES_PATH,
        sep=INGESTION["separator"],
        encoding=INGESTION["encoding"],
    )

    column_names = variables[INGESTION["variable_name_column"]].tolist()

    # Chargement des données brutes
    df = pd.read_csv(
        RAW_DATA_PATH,
        header=0 if INGESTION["has_header"] else None,
        names=column_names,
        na_values=INGESTION["missing_values"],
        sep=INGESTION["separator"],
        encoding=INGESTION["encoding"],
    )

    return df
