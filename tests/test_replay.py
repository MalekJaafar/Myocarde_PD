"""Tests du rejeu des données (arrivée simulée de nouveaux patients)."""

from datetime import date

import pandas as pd

from cardiac_pipeline import replay
from cardiac_pipeline.config import load_config

REPLAY = load_config("replay.toml")["replay"]
JOUR_1 = date(2026, 12, 28)
JOUR_2 = date(2026, 12, 29)


def test_history_is_batch_zero_and_batches_have_the_configured_size():
    # 1000 patients inventés : l'historique, puis des lots de batch_size patients
    identifiants = pd.Series(range(1, 1001))
    lots = replay.batch_numbers(identifiants)

    taille_historique = int(1000 * REPLAY["history_share"])
    assert (lots == 0).sum() == taille_historique
    assert (lots == 1).sum() == REPLAY["batch_size"]
    # les lots suivent l'ordre des identifiants : jamais un lot plus petit après un plus grand
    assert lots.is_monotonic_increasing


def test_next_batch_adds_exactly_one_batch_with_its_date():
    etat = replay.initial_state(JOUR_1)
    nouvel_etat = replay.next_batch(etat, total_batches=3, today=JOUR_2)

    assert nouvel_etat["arrived_batches"] == 1
    assert nouvel_etat["dates"]["1"] == "2026-12-29"
    # l'ancien état n'a pas été modifié
    assert etat["arrived_batches"] == 0


def test_next_batch_does_nothing_when_everything_has_arrived():
    etat = {"arrived_batches": 3, "dates": {"0": "2026-12-28"}}
    assert replay.next_batch(etat, total_batches=3, today=JOUR_2) == etat


def test_arrived_patients_grows_by_one_batch():
    # 10 patients inventés : on compare la table avant et après un lot
    table = pd.DataFrame({"AGE": range(10)})
    lots = pd.Series([0] * 6 + [1] * 2 + [2] * 2)
    etat = replay.initial_state(JOUR_1)

    avant = replay.arrived_patients(table, lots, etat)
    apres = replay.arrived_patients(table, lots, replay.next_batch(etat, 2, JOUR_2))

    assert len(avant) == 6
    assert len(apres) == 6 + 2
    assert set(apres[REPLAY["batch_column"]]) == {0, 1}
    assert apres[REPLAY["date_column"]].max() == pd.Timestamp(JOUR_2)


def test_main_writes_the_table_and_the_state(tmp_path, monkeypatch):
    # Rejeu complet, mais dans un dossier temporaire : data/ n'est pas touché
    monkeypatch.setattr(replay, "REPLAY_STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(replay, "ARRIVED_PATH", tmp_path / "arrived.parquet")

    premiere = replay.main(reset=True, today=JOUR_1)
    deuxieme = replay.main(today=JOUR_2)

    assert (tmp_path / "state.json").exists()
    assert len(deuxieme) == len(premiere) + REPLAY["batch_size"]
