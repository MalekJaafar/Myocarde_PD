"""Chargement des données brutes du projet."""

import pandas as pd

from cardiac_pipeline.config import RAW_DATA_PATH, VARIABLES_PATH


def load_data() -> pd.DataFrame:
    """Charge les données brutes avec les noms des variables."""

    # Récupération des noms des colonnes
    variables = pd.read_csv(VARIABLES_PATH)
    column_names = variables["nom"].tolist()

    # Chargement des données et identification des valeurs manquantes
    df = pd.read_csv(
        RAW_DATA_PATH,
        header=None,
        names=column_names,
        na_values="?",
    )

    return df
