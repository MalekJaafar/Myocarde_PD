"""Tests de l'interface en ligne de commande du pipeline."""

from unittest.mock import Mock

import pandas as pd
import pytest

from cardiac_pipeline import pipeline
from cardiac_pipeline.config import load_config


def test_cli_without_arguments(monkeypatch):
    """Le pipeline classique ne déclenche pas le rejeu."""
    pipeline_mock = Mock()
    replay_mock = Mock()

    monkeypatch.setattr(pipeline, "main", pipeline_mock)
    monkeypatch.setattr(pipeline.replay, "main", replay_mock)

    pipeline.cli([])

    pipeline_mock.assert_called_once_with()
    replay_mock.assert_not_called()


def test_cli_replay(monkeypatch):
    """L'option --replay déclenche l'arrivée du prochain lot."""
    pipeline_mock = Mock()
    replay_mock = Mock()

    monkeypatch.setattr(pipeline, "main", pipeline_mock)
    monkeypatch.setattr(pipeline.replay, "main", replay_mock)

    pipeline.cli(["--replay"])

    pipeline_mock.assert_called_once_with()
    replay_mock.assert_called_once_with()


def test_cli_reset(monkeypatch):
    """L'option --reset déclenche la réinitialisation du rejeu."""
    pipeline_mock = Mock()
    replay_mock = Mock()

    monkeypatch.setattr(pipeline, "main", pipeline_mock)
    monkeypatch.setattr(pipeline.replay, "main", replay_mock)

    pipeline.cli(["--reset"])

    pipeline_mock.assert_called_once_with()
    replay_mock.assert_called_once_with(reset=True)


def test_cli_rejects_conflicting_options(monkeypatch):
    """Les deux options ne peuvent pas être utilisées ensemble."""
    pipeline_mock = Mock()
    replay_mock = Mock()

    monkeypatch.setattr(pipeline, "main", pipeline_mock)
    monkeypatch.setattr(pipeline.replay, "main", replay_mock)

    with pytest.raises(SystemExit) as exc:
        pipeline.cli(["--replay", "--reset"])

    assert exc.value.code == 2

    pipeline_mock.assert_not_called()
    replay_mock.assert_not_called()


def test_cli_help(monkeypatch, capsys):
    """L'aide affiche les options sans exécuter le pipeline."""
    pipeline_mock = Mock()
    replay_mock = Mock()

    monkeypatch.setattr(pipeline, "main", pipeline_mock)
    monkeypatch.setattr(pipeline.replay, "main", replay_mock)

    with pytest.raises(SystemExit) as exc:
        pipeline.cli(["--help"])

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "--replay" in output
    assert "--reset" in output

    pipeline_mock.assert_not_called()
    replay_mock.assert_not_called()


def test_cli_replay_integration(tmp_path, monkeypatch):
    """Vérifie le rejeu et sa réinitialisation via la CLI."""
    output_path = tmp_path / "patients.parquet"
    arrived_path = tmp_path / "patients_arrives.parquet"
    state_path = tmp_path / "replay_state.json"

    monkeypatch.setattr(pipeline, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(pipeline.replay, "ARRIVED_PATH", arrived_path)
    monkeypatch.setattr(pipeline.replay, "REPLAY_STATE_PATH", state_path)

    config = load_config("replay.toml")["replay"]

    # Initialisation du rejeu
    pipeline.cli(["--reset"])

    total = len(pd.read_parquet(output_path))
    historique = int(total * config["history_share"])

    assert len(pd.read_parquet(arrived_path)) == historique

    # Arrivée du prochain lot
    pipeline.cli(["--replay"])

    attendu = min(historique + config["batch_size"], total)

    assert len(pd.read_parquet(arrived_path)) == attendu

    # Retour à l'historique seul
    pipeline.cli(["--reset"])

    assert len(pd.read_parquet(arrived_path)) == historique
    assert pipeline.replay.read_state(state_path)["arrived_batches"] == 0
