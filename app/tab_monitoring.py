"""Onglet « Monitoring » : fraîcheur, complétude et dérive, tâche 27."""

import json

import pandas as pd
import streamlit as st

from cardiac_pipeline.config import REPORTS_DIR
from cardiac_pipeline.monitoring import completeness, freshness, split_reference_current

RAPPORT = REPORTS_DIR / "monitoring.json"


def show(arrived: pd.DataFrame) -> None:
    """Affiche les contrôles du dernier lot, puis la dérive du dernier rapport Evidently."""
    reference, actuel = split_reference_current(arrived)
    fraicheur = freshness(arrived)
    completude = completeness(actuel)

    # 1. Les contrôles qui bloquent le workflow
    col1, col2 = st.columns(2)
    col1.metric(
        "Fraîcheur",
        f"{fraicheur['age_days']} jour(s)",
        "OK" if fraicheur["ok"] else "Périmé",
        delta_color="normal" if fraicheur["ok"] else "inverse",
        border=True,
    )
    col1.caption("Âge du dernier lot arrivé. Le workflow fait arriver un lot chaque jour.")
    col2.metric(
        "Valeurs manquantes (dernier lot)",
        f"{completude['missing_share']:.1%}",
        "OK" if completude["ok"] else "Trop incomplet",
        delta_color="normal" if completude["ok"] else "inverse",
        border=True,
    )
    col2.caption(f"Dernier lot : {completude['patients']} patients, comparé à l'historique.")

    # 2. La dérive, lue dans le dernier rapport Evidently
    st.subheader(":blue[Dérive des variables] (dernier lot contre historique)", divider="blue")
    if not RAPPORT.exists():
        st.info(
            "Pas encore de rapport : lancer `uv run python -m cardiac_pipeline.monitoring`.",
            icon=":material/info:",
        )
        return

    rapport = json.loads(RAPPORT.read_text(encoding="utf-8"))
    if not rapport["drift"]:
        st.info("Seul l'historique est arrivé : pas encore de lot à comparer.")
        return

    derive = pd.DataFrame(rapport["drift"]).T
    derive.columns = ["Score", "Seuil", "Dérive"]
    # Vert = pas de dérive, rouge = dérive (le score dépasse le seuil)
    couleurs = derive.style.apply(
        lambda ligne: (
            ["background-color: #FADBD8" if ligne["Dérive"] else "background-color: #D5F5E3"]
            * len(ligne)
        ),
        axis=1,
    )
    st.dataframe(couleurs, use_container_width=True)
    st.caption(
        f"Rapport du {rapport['generated_on']}. La dérive est signalée mais ne bloque pas "
        "le workflow : des valeurs valides mais différentes (data drift) peuvent demander "
        "de réentraîner le modèle."
    )
