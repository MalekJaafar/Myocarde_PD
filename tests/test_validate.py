"""Tests des schémas de validation.

Aucun nom de colonne ni aucune limite n'est écrit ici : tout vient de config/.
Si on change une règle dans validation.toml, les tests suivent automatiquement.
"""

import pandas as pd
import pandera.errors
import pytest

from cardiac_pipeline.config import load_config
from cardiac_pipeline.validate import RAW_SCHEMA, validate_main_table, validate_raw

# Les règles et les noms de colonnes viennent de la configuration
VALIDATION = load_config("validation.toml")
SELECTION = load_config("data.toml")["selection"]
GROUPES = load_config("variables.toml")["groups"]

IDENTIFIANT = SELECTION["identifier"]
CIBLE = SELECTION["target"]
VALEURS_CIBLE = VALIDATION["target"]["allowed_values"]
UNE_VARIABLE_APRES_ADMISSION = SELECTION["post_admission_variables"][0]


def colonnes_de_la_regle(regle: dict) -> list[str]:
    """Les colonnes d'une règle : sa liste directe, ou un groupe de variables.toml."""
    if "group" in regle:
        return GROUPES[regle["group"]]
    return regle["columns"]


def regles_de_colonnes() -> list[dict]:
    """Toutes les règles de colonnes déclarées dans validation.toml."""
    return [VALIDATION[nom] for nom in VALIDATION["schema"]["column_rules"]]


def valeur_correcte(regle: dict):
    """Une valeur acceptée par la règle : la première valeur permise, ou le minimum."""
    if "allowed_values" in regle:
        return regle["allowed_values"][0]
    return float(regle["min"])


def valeurs_interdites(regle: dict) -> list:
    """Des valeurs refusées par la règle : juste en dehors de la plage ou des valeurs permises."""
    if "allowed_values" in regle:
        return [max(regle["allowed_values"]) + 1]
    return [float(regle["min"] - 1), float(regle["max"] + 1)]


# Une variable qui a une règle de plage (min, max), pour les tests de la table principale
REGLE_PLAGE = next(regle for regle in regles_de_colonnes() if "min" in regle)
UNE_VARIABLE_NUMERIQUE = colonnes_de_la_regle(REGLE_PLAGE)[0]


def petit_tableau_brut() -> pd.DataFrame:
    """Trois patients corrects, construits à partir des règles de validation.toml."""
    tableau = {
        IDENTIFIANT: [1, 2, 3],
        CIBLE: [VALEURS_CIBLE[0], VALEURS_CIBLE[-1], VALEURS_CIBLE[0]],
    }
    for regle in regles_de_colonnes():
        for colonne in colonnes_de_la_regle(regle):
            tableau[colonne] = [valeur_correcte(regle)] * 3
    return pd.DataFrame(tableau)


def cas_invalides() -> list[tuple]:
    """La liste (colonne, valeur interdite) pour chaque colonne vérifiée, et pour la cible."""
    cas = []
    for regle in regles_de_colonnes():
        for colonne in colonnes_de_la_regle(regle):
            for valeur in valeurs_interdites(regle):
                cas.append((colonne, valeur))
    cas.append((CIBLE, max(VALEURS_CIBLE) + 1))
    return cas


def test_validate_raw_accepts_correct_data():
    validate_raw(petit_tableau_brut())


def test_validate_raw_refuses_question_marks():
    # Le problème du projet : "?" lu comme du texte au lieu d'une case vide
    tableau = petit_tableau_brut()
    tableau[UNE_VARIABLE_NUMERIQUE] = ["77", "55", "?"]
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(tableau)


def test_validate_main_table_refuses_post_admission_variable():
    tableau = pd.DataFrame(
        {
            UNE_VARIABLE_NUMERIQUE: [60.0, 70.0],
            UNE_VARIABLE_APRES_ADMISSION: [0, 1],
            CIBLE: VALEURS_CIBLE[:2],
        }
    )
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_main_table(tableau)


def test_validate_main_table_refuses_missing_target():
    tableau = pd.DataFrame({UNE_VARIABLE_NUMERIQUE: [60.0, 70.0], CIBLE: [VALEURS_CIBLE[0], None]})
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_main_table(tableau)


@pytest.mark.parametrize("column, value", cas_invalides())
def test_validate_raw_refuses_invalid_values(column, value):
    """Vérifie le rejet des valeurs non conformes aux contraintes."""
    tableau = petit_tableau_brut()
    tableau.loc[0, column] = value

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(tableau)


def test_validate_raw_refuses_duplicate_identifier():
    """Vérifie le rejet des identifiants en double."""
    tableau = petit_tableau_brut()
    tableau[IDENTIFIANT] = [1, 1, 3]

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(tableau)


def test_validate_main_table_refuses_invalid_target():
    """Vérifie le rejet des valeurs non autorisées pour la cible."""
    tableau = pd.DataFrame(
        {UNE_VARIABLE_NUMERIQUE: [60.0, 70.0], CIBLE: [VALEURS_CIBLE[0], max(VALEURS_CIBLE) + 1]}
    )

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_main_table(tableau)


def test_validate_main_table_accepts_correct_data():
    """Vérifie l'acceptation d'une table principale valide."""
    tableau = pd.DataFrame({UNE_VARIABLE_NUMERIQUE: [60.0, 70.0], CIBLE: VALEURS_CIBLE[:2]})

    validate_main_table(tableau)


def test_raw_schema_checks_every_blood_pressure_of_the_group():
    """Les 4 pressions du groupe de variables.toml sont toutes vérifiées."""
    groupe = load_config("variables.toml")["groups"]["blood_pressure"]

    for colonne in groupe:
        assert colonne in RAW_SCHEMA.columns


def test_raw_schema_follows_the_column_rules():
    """Chaque colonne citée dans les règles de validation.toml est dans le schéma."""
    validation = load_config("validation.toml")

    for nom_regle in validation["schema"]["column_rules"]:
        for colonne in validation[nom_regle].get("columns", []):
            assert colonne in RAW_SCHEMA.columns
