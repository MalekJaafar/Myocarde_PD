"""Vérification des données avant leur utilisation et leur enregistrement."""

import pandas as pd
import pandera.pandas as pa

from cardiac_pipeline.config import load_config

# Chargement des configurations
VALIDATION = load_config("validation.toml")
SELECTION = load_config("data.toml")["selection"]
GROUPES = load_config("variables.toml")["groups"]

# Récupération des paramètres de sélection
IDENTIFIER = SELECTION["identifier"]
TARGET = SELECTION["target"]
VARIABLES_APRES_ADMISSION = SELECTION["post_admission_variables"]

# Les types écrits dans validation.toml, traduits en types Python
TYPES = {"int": int, "float": float}


def colonnes_de_la_regle(regle: dict) -> list[str]:
    """Donne les colonnes vérifiées par une règle (liste directe ou groupe de variables.toml)."""
    if "group" in regle:
        return GROUPES[regle["group"]]
    return regle["columns"]


def verification_de_la_regle(regle: dict) -> pa.Check:
    """Construit la vérification pandera : une plage de valeurs ou une liste de valeurs permises."""
    if "allowed_values" in regle:
        return pa.Check.isin(regle["allowed_values"])
    return pa.Check.in_range(regle["min"], regle["max"])


def construire_colonnes_brutes() -> dict[str, pa.Column]:
    """Construit le dictionnaire {nom de colonne: règle pandera} à partir de validation.toml."""
    colonnes = {}

    # L'identifiant et la cible ont leurs propres sections
    colonnes[IDENTIFIER] = pa.Column(
        int,
        unique=VALIDATION["identifier"]["unique"],
        nullable=VALIDATION["identifier"]["nullable"],
    )
    colonnes[TARGET] = pa.Column(
        int,
        pa.Check.isin(VALIDATION["target"]["allowed_values"]),
        nullable=VALIDATION["target"]["nullable"],
    )

    # Une boucle sur les règles : aucun nom de colonne n'est écrit dans le code
    for nom_regle in VALIDATION["schema"]["column_rules"]:
        regle = VALIDATION[nom_regle]
        for colonne in colonnes_de_la_regle(regle):
            colonnes[colonne] = pa.Column(
                TYPES[regle["dtype"]],
                verification_de_la_regle(regle),
                nullable=regle["nullable"],
            )

    return colonnes


# Schéma des données brutes
RAW_SCHEMA = pa.DataFrameSchema(
    construire_colonnes_brutes(),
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
