from pathlib import Path

import pytest

from cardiac_pipeline.config import (
    CONFIG_DIR,
    OUTPUT_PATH,
    PATHS,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    RESULTS_DIR,
    VARIABLES_PATH,
    load_config,
)


def test_config_directory():
    """Vérifie que le dossier de configuration existe."""
    assert CONFIG_DIR.is_dir()
    assert CONFIG_DIR.parent == PROJECT_ROOT


def test_load_config():
    """Vérifie le chargement de la configuration sous forme de dictionnaire."""
    config = load_config("paths.toml")

    assert isinstance(config, dict)
    assert "paths" in config
    assert isinstance(config["paths"], dict)


def test_required_paths():
    """Vérifie la présence des clés obligatoires."""
    required_keys = {
        "data_dir",
        "processed_dir",
        "raw_data",
        "variables",
        "output",
    }

    assert required_keys.issubset(PATHS)


def test_input_files_exist():
    """Vérifie que les fichiers sources existent."""
    assert RAW_DATA_PATH.is_file()
    assert VARIABLES_PATH.is_file()


def test_output_path():
    """Vérifie la résolution du chemin de sortie."""
    assert isinstance(OUTPUT_PATH, Path)
    assert OUTPUT_PATH.is_absolute()
    assert OUTPUT_PATH.suffix == ".parquet"
    assert OUTPUT_PATH.is_relative_to(PROJECT_ROOT)


def test_missing_config():
    """Vérifie qu'une configuration inexistante déclenche une erreur."""
    with pytest.raises(FileNotFoundError):
        load_config("inexistant.toml")


def test_ingestion_config():
    """Vérifie les clés obligatoires de la configuration."""
    ingestion = load_config("data.toml")["ingestion"]

    required_keys = {
        "variable_name_column",
        "has_header",
        "missing_values",
        "separator",
        "encoding",
    }

    assert required_keys.issubset(ingestion)


def test_ingestion_config_types():
    """Vérifie les types des paramètres."""
    ingestion = load_config("data.toml")["ingestion"]

    assert isinstance(ingestion["variable_name_column"], str)
    assert isinstance(ingestion["has_header"], bool)
    assert isinstance(ingestion["missing_values"], list)
    assert isinstance(ingestion["separator"], str)
    assert isinstance(ingestion["encoding"], str)


def test_ingestion_config_values():
    """Vérifie la conformité avec les données sources."""
    ingestion = load_config("data.toml")["ingestion"]

    assert ingestion["variable_name_column"] == "nom"
    assert ingestion["has_header"] is False
    assert "?" in ingestion["missing_values"]
    assert ingestion["separator"] == ","
    assert ingestion["encoding"] == "utf-8"


def test_selection_config():
    """Vérifie les clés obligatoires de la configuration de sélection."""
    selection = load_config("data.toml")["selection"]

    required_keys = {
        "target",
        "identifier",
        "features",
        "post_admission_variables",
        "other_outcomes",
    }

    assert required_keys.issubset(selection)


def test_selection_variable_counts():
    """Vérifie le nombre de variables dans chaque catégorie."""
    selection = load_config("data.toml")["selection"]

    assert selection["target"] == "ZSN"
    assert selection["identifier"] == "ID"
    assert len(selection["features"]) == 102
    assert len(selection["post_admission_variables"]) == 9
    assert len(selection["other_outcomes"]) == 11


def test_selection_no_duplicates():
    """Vérifie l'absence de doublons dans la sélection."""
    selection = load_config("data.toml")["selection"]

    variables = (
        selection["features"]
        + selection["post_admission_variables"]
        + selection["other_outcomes"]
        + [selection["target"], selection["identifier"]]
    )

    assert len(variables) == len(set(variables))


def test_selection_no_excluded_variables():
    """Vérifie que les variables exclues ne sont pas sélectionnées."""
    selection = load_config("data.toml")["selection"]

    features = set(selection["features"])

    excluded = set(
        selection["post_admission_variables"]
        + selection["other_outcomes"]
        + [selection["identifier"], selection["target"]]
    )

    assert features.isdisjoint(excluded)


def test_validation_config():
    """Vérifie la présence des sections obligatoires."""
    validation = load_config("validation.toml")

    required_sections = {
        "identifier",
        "age",
        "sex",
        "blood_pressure",
        "target",
        "schema",
    }

    assert required_sections.issubset(validation)


def test_validation_numeric_bounds():
    """Vérifie les bornes numériques des variables médicales."""
    validation = load_config("validation.toml")

    assert validation["age"]["min"] == 18
    assert validation["age"]["max"] == 110

    assert validation["blood_pressure"]["min"] == 0
    assert validation["blood_pressure"]["max"] == 300


def test_validation_allowed_values():
    """Vérifie les valeurs autorisées des variables binaires."""
    validation = load_config("validation.toml")

    assert validation["sex"]["allowed_values"] == [0, 1]
    assert validation["target"]["allowed_values"] == [0, 1]


def test_validation_schema_parameters():
    """Vérifie les paramètres de validation des schémas."""
    validation = load_config("validation.toml")

    assert validation["identifier"]["unique"] is True
    assert validation["identifier"]["nullable"] is False
    assert validation["age"]["nullable"] is True
    assert validation["sex"]["nullable"] is False
    assert validation["blood_pressure"]["nullable"] is True
    assert validation["target"]["nullable"] is False
    assert validation["schema"]["strict"] is False
    assert validation["schema"]["lazy"] is True


def test_variable_types_config():
    """Vérifie la présence des catégories de variables."""
    config = load_config("variables.toml")

    assert "types" in config
    assert "groups" in config

    assert set(config["types"]) == {
        "numeric",
        "binary",
        "ordinal",
        "nominal",
    }


def test_variable_types_counts():
    """Vérifie le nombre de variables dans chaque catégorie."""
    types = load_config("variables.toml")["types"]

    assert len(types["numeric"]) == 12
    assert len(types["binary"]) == 78
    assert len(types["ordinal"]) == 5
    assert len(types["nominal"]) == 7


def test_variable_types_no_duplicates():
    """Vérifie l'absence de doublons entre les catégories."""
    types = load_config("variables.toml")["types"]

    variables = [variable for group in types.values() for variable in group]

    assert len(variables) == len(set(variables))


def test_variable_types_cover_all_features():
    """Vérifie la couverture de toutes les variables explicatives."""
    types = load_config("variables.toml")["types"]
    features = load_config("data.toml")["selection"]["features"]

    variables = {variable for group in types.values() for variable in group}

    assert variables == set(features)


def test_blood_pressure_group():
    """Vérifie la composition du groupe des pressions artérielles."""
    groups = load_config("variables.toml")["groups"]

    assert set(groups["blood_pressure"]) == {
        "S_AD_KBRIG",
        "D_AD_KBRIG",
        "S_AD_ORIT",
        "D_AD_ORIT",
    }


def test_blood_pressure_variables_are_numeric():
    """Vérifie que les pressions artérielles sont numériques."""
    config = load_config("variables.toml")

    pressures = set(config["groups"]["blood_pressure"])
    numeric = set(config["types"]["numeric"])

    assert pressures.issubset(numeric)


def test_validation_column_rules():
    """Chaque règle de colonne existe et vise des colonnes ou un groupe connu."""
    validation = load_config("validation.toml")
    groups = load_config("variables.toml")["groups"]

    for nom_regle in validation["schema"]["column_rules"]:
        regle = validation[nom_regle]
        assert regle["dtype"] in {"int", "float"}
        assert "columns" in regle or regle["group"] in groups


def test_results_path():
    """Vérifie le chemin du dossier des résultats graphiques."""
    paths = load_config("paths.toml")["paths"]

    assert RESULTS_DIR == PROJECT_ROOT / paths["results_dir"]
    assert RESULTS_DIR.is_absolute()
