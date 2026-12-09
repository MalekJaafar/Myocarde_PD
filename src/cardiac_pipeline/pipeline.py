"""Exécution du pipeline de construction de la table principale."""

import logging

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


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
