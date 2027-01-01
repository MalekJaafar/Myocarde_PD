"""Onglet « Indicateurs » : les KPIs du projet , tâche 25."""

import pandas as pd
import streamlit as st

from cardiac_pipeline import kpis
from cardiac_pipeline.config import load_config

LOT = load_config("replay.toml")["replay"]["batch_column"]


def show(arrived: pd.DataFrame) -> None:
    """Affiche les 4 KPIs avec leur définition, puis le taux par lot."""
    # 1. Les 4 indicateurs, avec une définition sous chaque chiffre
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Patients", f"{kpis.patient_count(arrived)}", border=True)
    col1.caption("Nombre de patients arrivés (historique + lots du rejeu).")
    col2.metric("Insuff. cardiaque", f"{kpis.heart_failure_rate(arrived):.1%}", border=True)
    col2.caption("Part des patients qui développent une insuffisance cardiaque chronique (ZSN).")
    col3.metric("Âge moyen", f"{kpis.mean_age(arrived):.1f} ans", border=True)
    col3.caption("Âge moyen des patients, sans compter les âges manquants.")
    col4.metric("Hypertension", f"{kpis.hypertension_share(arrived):.1%}", border=True)
    col4.caption("Part des patients hypertendus, parmi ceux dont la valeur est connue.")

    # 2. Le taux d'insuffisance cardiaque dans chaque lot (0 = historique)
    st.subheader(":red[Taux d'insuffisance cardiaque] par lot", divider="red")
    taux = kpis.heart_failure_rate_by_batch(arrived, LOT).rename("Taux")
    st.bar_chart(taux, x_label="Lot (0 = historique)", y_label="Taux", color="#C0392B")
    st.caption(
        "Un lot très différent de l'historique peut signaler un changement dans les "
        "patients qui arrivent : à vérifier dans l'onglet Monitoring."
    )
