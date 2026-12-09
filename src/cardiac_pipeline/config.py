"""Configuration des chemins utilisés par le pipeline."""

from pathlib import Path

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dossiers de données
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Fichiers sources
RAW_DATA_PATH = DATA_DIR / "MI.data"
VARIABLES_PATH = DATA_DIR / "variables.csv"

# Table principale générée par le pipeline
OUTPUT_PATH = PROCESSED_DIR / "patients.parquet"
