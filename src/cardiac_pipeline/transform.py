import pandas as pd

from cardiac_pipeline.config import load_config

SELECTION = load_config("data.toml")["selection"]


def build_main_table(df: pd.DataFrame) -> pd.DataFrame:
    """Sélectionne les variables explicatives et la cible configurées."""

    # Récupération des variables depuis la configuration
    features = SELECTION["features"]
    target = SELECTION["target"]

    # Construction de la table principale par nom de colonne
    table = df.loc[:, features + [target]].copy()

    return table
