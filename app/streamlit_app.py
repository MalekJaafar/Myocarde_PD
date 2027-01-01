"""Application du projet Myocarde_PD : indicateurs, prédiction et monitoring.

Lancement : uv run streamlit run app/streamlit_app.py

Chaque onglet est dans son propre fichier (tab_indicateurs.py, tab_prediction.py,
tab_monitoring.py) : chacune travaille sur son fichier, sans conflit.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# Permet d'importer le package même s'il n'est pas installé dans l'environnement
sys.path.insert(0, str(ROOT / "src"))

import tab_indicateurs  # noqa: E402
import tab_monitoring  # noqa: E402
import tab_prediction  # noqa: E402

from cardiac_pipeline.config import REPLAY_STATE_PATH, load_config  # noqa: E402
from cardiac_pipeline.ingest import load_data  # noqa: E402
from cardiac_pipeline.monitoring import freshness  # noqa: E402
from cardiac_pipeline.replay import arrived_patients, batch_numbers, read_state  # noqa: E402
from cardiac_pipeline.transform import build_main_table  # noqa: E402

IDENTIFIANT = load_config("data.toml")["selection"]["identifier"]
AGE_MAX = load_config("monitoring.toml")["monitoring"]["max_age_days"]

st.set_page_config(page_title="Myocarde_PD", page_icon=":material/cardiology:", layout="wide")


@st.cache_data(ttl=3600)  # on relit les données au plus une fois par heure
def load_arrived() -> pd.DataFrame:
    """Patients arrivés, d'après l'état du rejeu commité (data/replay_state.json).

    On recalcule la table à partir des données brutes : l'application démarre
    donc depuis un clone neuf, sans fichier généré à l'avance.
    """
    donnees = load_data()
    table = build_main_table(donnees)
    lots = batch_numbers(donnees[IDENTIFIANT])
    return arrived_patients(table, lots, read_state(REPLAY_STATE_PATH))


arrived = load_arrived()

# Un peu de couleur : les cartes des indicateurs ont un fond rosé et une bordure rouge
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #FDEDEC;
        border-left: 6px solid #C0392B;
        border-radius: 12px;
        padding: 6px 10px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(":material/cardiology: :red[Insuffisance cardiaque] après un infarctus du myocarde")
st.caption(
    "Données : UCI Myocardial Infarction Complications. Projet M2 SID, Aix-Marseille Université."
)

# Bandeau de fraîcheur (TP5) : l'utilisateur sait de quand datent les données
fraicheur = freshness(arrived)
message = (
    f"Dernier lot arrivé : lot {fraicheur['last_batch']}, le {fraicheur['last_date']} "
    f"({fraicheur['age_days']} jour(s)). {len(arrived)} patients au total."
)
if fraicheur["ok"]:
    st.success(message, icon=":material/check_circle:")
else:
    st.error(
        f"{message} Plus de {AGE_MAX} jours sans nouveau lot : le rafraîchissement quotidien "
        "est peut-être en panne.",
        icon=":material/error:",
    )

onglet_indicateurs, onglet_prediction, onglet_monitoring = st.tabs(
    ["Indicateurs", "Prédiction", "Monitoring"]
)

with onglet_indicateurs:
    tab_indicateurs.show(arrived)

with onglet_prediction:
    tab_prediction.show(arrived)

with onglet_monitoring:
    tab_monitoring.show(arrived)
