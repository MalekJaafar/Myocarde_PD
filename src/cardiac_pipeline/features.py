"""Préparation des données pour l'entraînement des modèles."""

from functools import partial

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cardiac_pipeline.config import load_config
from cardiac_pipeline.ingest import load_data
from cardiac_pipeline.replay import batch_numbers
from cardiac_pipeline.transform import build_main_table
from cardiac_pipeline.validate import validate_main_table, validate_raw

MODEL = load_config("model.toml")
SELECTION = load_config("data.toml")["selection"]

TARGET = SELECTION["target"]
IDENTIFIER = SELECTION["identifier"]
TYPES = load_config("variables.toml")["types"]


def load_historical_table() -> pd.DataFrame:
    """Construit la table des patients historiques uniquement."""

    donnees = load_data()
    validate_raw(donnees)

    lots = batch_numbers(donnees[IDENTIFIER])

    historique = donnees.loc[lots == 0].copy()

    table = build_main_table(historique)
    validate_main_table(table)

    return table


def split_data(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les données historiques en train et test stratifiés."""

    X = table.drop(columns=TARGET)
    y = table[TARGET]

    return train_test_split(
        X,
        y,
        test_size=MODEL["split"]["test_size"],
        stratify=y,
        random_state=MODEL["split"]["random_state"],
    )


def select_columns(
    X: pd.DataFrame,
    columns: list[str],
    missing_threshold: float,
) -> list[str]:
    """Sélectionne les variables suffisamment renseignées."""

    disponibles = [col for col in columns if col in X.columns]

    taux_manquants = X[disponibles].isna().mean()

    return taux_manquants[taux_manquants <= missing_threshold].index.tolist()


def build_preprocessor() -> ColumnTransformer:
    """Construit le prétraitement sans l'entraîner."""

    config = MODEL["preprocessing"]

    etapes_num = [
        (
            "imputation",
            SimpleImputer(strategy=config["numeric_imputation"]),
        ),
    ]

    if config["scale_numeric"]:
        etapes_num.append(("standardisation", StandardScaler()))

    numerique = Pipeline(etapes_num)

    nominal = Pipeline(
        [
            (
                "imputation",
                SimpleImputer(strategy=config["categorical_imputation"]),
            ),
            (
                "encodage",
                OneHotEncoder(handle_unknown=config["handle_unknown"]),
            ),
        ]
    )

    def selection(groupe):
        return partial(
            select_columns,
            columns=TYPES[groupe],
            missing_threshold=config["missing_threshold"],
        )

    return ColumnTransformer(
        [
            ("num", numerique, selection("numeric")),
            (
                "bin",
                SimpleImputer(strategy=config["categorical_imputation"]),
                selection("binary"),
            ),
            (
                "ord",
                SimpleImputer(strategy=config["categorical_imputation"]),
                selection("ordinal"),
            ),
            ("nom", nominal, selection("nominal")),
        ],
        remainder="drop",
        sparse_threshold=config["sparse_threshold"],
    )
