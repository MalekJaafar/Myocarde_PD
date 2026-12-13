"""Tests du pipeline complet : de MI.data jusqu'au fichier Parquet enregistré."""

import pandas as pd

from cardiac_pipeline import pipeline
from cardiac_pipeline.config import load_config

SELECTION = load_config("data.toml")["selection"]


def lancer_le_pipeline_dans(dossier, monkeypatch):
    """Lance tout le pipeline, mais écrit le résultat dans un dossier temporaire."""
    # On remplace le chemin de sortie le temps du test : data/processed n'est pas touché
    chemin_sortie = dossier / "patients.parquet"
    monkeypatch.setattr(pipeline, "OUTPUT_PATH", chemin_sortie)

    pipeline.main()
    return chemin_sortie


def test_pipeline_writes_the_main_table(tmp_path, monkeypatch):
    # Test d'intégration : toutes les étapes s'enchaînent et le fichier est écrit
    chemin_sortie = lancer_le_pipeline_dans(tmp_path, monkeypatch)

    assert chemin_sortie.exists()

    table = pd.read_parquet(chemin_sortie)
    assert list(table.columns) == SELECTION["features"] + [SELECTION["target"]]
    assert table[SELECTION["target"]].notna().all()


def test_pipeline_is_idempotent(tmp_path, monkeypatch):
    # Idempotence : relancer le pipeline donne exactement la même table
    chemin_sortie = lancer_le_pipeline_dans(tmp_path, monkeypatch)
    premiere_table = pd.read_parquet(chemin_sortie)

    lancer_le_pipeline_dans(tmp_path, monkeypatch)
    deuxieme_table = pd.read_parquet(chemin_sortie)

    pd.testing.assert_frame_equal(premiere_table, deuxieme_table)
