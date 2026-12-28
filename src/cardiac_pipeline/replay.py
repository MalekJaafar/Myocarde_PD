"""Rejeu des données : simule l'arrivée de nouveaux patients, un lot par jour.

Le jeu de données est fixe. Pour que les indicateurs et le suivi évoluent, on rejoue
les patients dans l'ordre de leur identifiant :
- les premiers (history_share) forment l'historique, présent dès le départ (lot 0) ;
- les autres arrivent par lots de batch_size, un lot à chaque lancement.

python -m cardiac_pipeline.replay            fait arriver le lot suivant
python -m cardiac_pipeline.replay --reset    repart de l'historique seul
"""

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from cardiac_pipeline.config import ARRIVED_PATH, REPLAY_STATE_PATH, load_config
from cardiac_pipeline.ingest import load_data
from cardiac_pipeline.transform import build_main_table

logger = logging.getLogger(__name__)

REPLAY = load_config("replay.toml")["replay"]
IDENTIFIER = load_config("data.toml")["selection"]["identifier"]


def batch_numbers(identifiers: pd.Series) -> pd.Series:
    """Donne à chaque patient son numéro de lot : 0 pour l'historique, puis 1, 2, 3..."""
    # rang de chaque patient quand on les trie par identifiant : 0, 1, 2...

    rank = identifiers.rank(method="first").astype(int) - 1
    history_size = int(len(identifiers) * REPLAY["history_share"])

    # l'historique a le lot 0 ; ensuite, un nouveau lot tous les batch_size patients
    after_history = rank - history_size
    batches = after_history // REPLAY["batch_size"] + 1
    return batches.where(rank >= history_size, 0)


def initial_state(today: date) -> dict:
    """État de départ : seul l'historique (lot 0) est arrivé, à la date du jour."""
    return {"arrived_batches": 0, "dates": {"0": today.isoformat()}}


def read_state(path: Path) -> dict:
    """Lit l'état du rejeu ; s'il n'existe pas encore, on part de l'historique seul."""

    if not path.exists():
        return initial_state(date.today())
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state: dict, path: Path) -> None:
    """Enregistre l'état du rejeu dans un fichier JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def next_batch(state: dict, total_batches: int, today: date) -> dict:
    """Fait arriver le lot suivant. Ne fait rien si tous les lots sont déjà arrivés."""
    if state["arrived_batches"] >= total_batches:
        return state

    new_batch = state["arrived_batches"] + 1
    dates = dict(state["dates"])
    dates[str(new_batch)] = today.isoformat()
    return {"arrived_batches": new_batch, "dates": dates}


def arrived_patients(table: pd.DataFrame, batches: pd.Series, state: dict) -> pd.DataFrame:
    """Garde les patients déjà arrivés, avec leur numéro de lot et leur date d'arrivée."""
    arrived = table.loc[batches <= state["arrived_batches"]].copy()
    arrived[REPLAY["batch_column"]] = batches.loc[arrived.index]
    arrived[REPLAY["date_column"]] = pd.to_datetime(
        arrived[REPLAY["batch_column"]].astype(str).map(state["dates"])
    )
    return arrived.reset_index(drop=True)


def main(reset: bool = False, today: date | None = None) -> pd.DataFrame:
    """Fait arriver le lot suivant (ou repart de zéro) et écrit la table des patients arrivés."""
    today = today or date.today()

    # 1. Les données et le lot de chaque patient
    raw = load_data()
    table = build_main_table(raw)
    batches = batch_numbers(raw[IDENTIFIER])
    total_batches = int(batches.max())

    # 2. L'état du rejeu : on repart de zéro, ou on fait arriver le lot suivant
    if reset:
        state = initial_state(today)
    else:
        state = next_batch(read_state(REPLAY_STATE_PATH), total_batches, today)
    save_state(state, REPLAY_STATE_PATH)

    logger.info("Lots arrivés : %s sur %s", state["arrived_batches"], total_batches)

    # 3. La table des patients arrivés
    arrived = arrived_patients(table, batches, state)
    ARRIVED_PATH.parent.mkdir(parents=True, exist_ok=True)
    arrived.to_parquet(ARRIVED_PATH, index=False)
    logger.info("Patients arrivés : %s, table enregistrée : %s", len(arrived), ARRIVED_PATH)
    return arrived


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Rejeu des patients, un lot à la fois.")
    parser.add_argument("--reset", action="store_true", help="repartir de l'historique seul")
    main(reset=parser.parse_args().reset)
