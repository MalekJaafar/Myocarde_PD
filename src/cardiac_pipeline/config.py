"""Chargement des configurations du projet."""

import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_config(filename: str) -> dict:
    """Charge un fichier TOML sous forme de dictionnaire."""
    config_path = CONFIG_DIR / filename

    with config_path.open("rb") as file:
        return tomllib.load(file)


# Chargement de la configuration des chemins
PATHS = load_config("paths.toml")["paths"]

# Résolution des chemins relatifs
DATA_DIR = PROJECT_ROOT / PATHS["data_dir"]
PROCESSED_DIR = PROJECT_ROOT / PATHS["processed_dir"]
RAW_DATA_PATH = PROJECT_ROOT / PATHS["raw_data"]
VARIABLES_PATH = PROJECT_ROOT / PATHS["variables"]
OUTPUT_PATH = PROJECT_ROOT / PATHS["output"]

REPLAY_STATE_PATH = PROJECT_ROOT / PATHS["replay_state"]
ARRIVED_PATH = PROJECT_ROOT / PATHS["arrived"]
RESULTS_DIR = PROJECT_ROOT / PATHS["results_dir"]

MLFLOW_DB_PATH = PROJECT_ROOT / PATHS["mlflow_db"]
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / PATHS["mlflow_artifacts"]

MODELS_DIR = PROJECT_ROOT / PATHS["models_dir"]
MODEL_FILE = PROJECT_ROOT / PATHS["model_file"]
MODEL_CARD_PATH = PROJECT_ROOT / PATHS["model_card"]

REPORTS_DIR = PROJECT_ROOT / PATHS["reports_dir"]
