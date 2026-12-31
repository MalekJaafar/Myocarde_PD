"""Exécution du pipeline de construction de la table principale."""

import argparse
import logging

from cardiac_pipeline import replay
from cardiac_pipeline.config import OUTPUT_PATH
from cardiac_pipeline.ingest import load_data
from cardiac_pipeline.transform import build_main_table
from cardiac_pipeline.validate import validate_main_table, validate_raw

logger = logging.getLogger(__name__)


def main() -> None:
    """Exécute les différentes étapes du pipeline."""

    # Chargement des données
    df = load_data()
    logger.info("Données brutes chargées : %s", df.shape)

    # Vérification des données brutes (arrête tout si un problème est trouvé)
    validate_raw(df)
    logger.info("Données brutes valides")

    # Construction de la table principale
    table = build_main_table(df)
    logger.info("Table principale construite : %s", table.shape)

    # Vérification de la table avant de l'enregistrer
    validate_main_table(table)
    logger.info("Table principale valide")

    # Création du dossier de destination
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Enregistrement au format Parquet
    table.to_parquet(OUTPUT_PATH, index=False)
    logger.info("Table enregistrée : %s", OUTPUT_PATH)


def cli(argv: list[str] | None = None) -> None:
    """Gère les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline de données Myocarde_PD")

    options = parser.add_mutually_exclusive_group()

    options.add_argument(
        "--replay",
        action="store_true",
        help="Faire arriver le prochain lot de patients",
    )

    options.add_argument(
        "--reset",
        action="store_true",
        help="Réinitialiser le rejeu à l'historique seul",
    )

    args = parser.parse_args(argv)

    main()

    if args.replay:
        replay.main()

    elif args.reset:
        replay.main(reset=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    cli()
