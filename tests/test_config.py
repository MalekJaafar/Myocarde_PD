from pathlib import Path

import pytest

from cardiac_pipeline.config import (
    CONFIG_DIR,
    OUTPUT_PATH,
    PATHS,
    PROJECT_ROOT,
    RAW_DATA_PATH,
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
