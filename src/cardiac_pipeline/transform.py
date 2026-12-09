"""Transformation des données pour construire la table principale."""

import pandas as pd


def build_main_table(df: pd.DataFrame) -> pd.DataFrame:
    """Sélectionne les variables disponibles à l'admission et la cible ZSN."""

    # Numéros UCI des variables mesurées après l'admission
    numeros_exclus_uci = [93, 94, 95, 100, 101, 102, 103, 104, 105]

    # Conversion des numéros UCI en indices Python
    positions_exclues = [numero - 1 for numero in numeros_exclus_uci]

    # Sélection des variables explicatives sans l'identifiant
    positions_gardees = [
        position
        for position in range(1, 112)
        if position not in positions_exclues
    ]

    # Construction de la table principale
    table = df.iloc[:, positions_gardees].copy()

    # Ajout de la variable cible
    table["ZSN"] = df["ZSN"]

    return table