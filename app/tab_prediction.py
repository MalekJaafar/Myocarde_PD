"""Onglet de prédiction individuelle et par lot."""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from cardiac_pipeline.config import MODEL_CARD_PATH, MODEL_FILE, load_config

VARIABLES = load_config("variables.toml")
TYPES = VARIABLES["types"]
VALIDATION = load_config("validation.toml")
INGESTION = load_config("data.toml")["ingestion"]


@st.cache_resource
def load_model():
    """Charge le modèle exporté et sa Model Card."""
    modele = joblib.load(MODEL_FILE)

    with MODEL_CARD_PATH.open(encoding="utf-8") as fichier:
        card = json.load(fichier)

    return modele, card


def get_rules():
    """Associe les contraintes de validation aux variables."""
    regles = {}

    for nom in VALIDATION["schema"]["column_rules"]:
        regle = VALIDATION[nom]

        if "group" in regle:
            colonnes = VARIABLES["groups"][regle["group"]]
        else:
            colonnes = regle["columns"]

        for colonne in colonnes:
            regles[colonne] = regle

    return regles


def get_options(colonne, arrived, regles):
    """Détermine les valeurs proposées pour une variable catégorielle."""
    regle = regles.get(colonne, {})

    if "allowed_values" in regle:
        return regle["allowed_values"]

    if colonne in TYPES["binary"]:
        return VALIDATION["target"]["allowed_values"]

    return sorted(arrived[colonne].dropna().unique().tolist())


def prepare_inputs(donnees, features, regles):
    """Vérifie et prépare les données d'entrée du modèle."""
    manquantes = [col for col in features if col not in donnees.columns]

    if manquantes:
        raise ValueError(f"Colonnes manquantes : {', '.join(manquantes)}")

    if donnees.empty:
        raise ValueError("Aucun patient à analyser.")

    X = donnees[features].apply(pd.to_numeric, errors="raise").astype(float)

    if np.isinf(X.to_numpy()).any():
        raise ValueError("Les valeurs infinies ne sont pas autorisées.")

    if X.isna().all(axis=1).any():
        raise ValueError("Un patient ne peut pas avoir toutes ses valeurs manquantes.")

    for colonne in features:
        regle = regles.get(colonne, {})
        valeurs = X[colonne].dropna()

        if not regle.get("nullable", True) and X[colonne].isna().any():
            raise ValueError(f"{colonne} doit être renseignée.")

        if "min" in regle and (valeurs < regle["min"]).any():
            raise ValueError(f"{colonne} : valeur inférieure au minimum autorisé.")

        if "max" in regle and (valeurs > regle["max"]).any():
            raise ValueError(f"{colonne} : valeur supérieure au maximum autorisé.")

        autorisees = regle.get("allowed_values")

        if colonne in TYPES["binary"] and autorisees is None:
            autorisees = VALIDATION["target"]["allowed_values"]

        if autorisees is not None and not valeurs.isin(autorisees).all():
            raise ValueError(f"{colonne} : valeur non autorisée.")

    return X


def predict(modele, X, seuil):
    """Calcule les probabilités et les classes selon le seuil choisi."""
    indice = list(modele.classes_).index(1)
    probabilites = modele.predict_proba(X)[:, indice]

    return pd.DataFrame(
        {
            "probabilite": probabilites,
            "prediction": (probabilites >= seuil).astype(int),
        },
        index=X.index,
    )


def show_patient(arrived, modele, features, regles, seuil):
    """Affiche le formulaire de prédiction individuelle."""
    st.subheader("Prédiction individuelle")

    st.caption(
        "Renseignez les variables disponibles. "
        "Les valeurs manquantes sont traitées par le pipeline."
    )

    valeurs = {}

    groupes = {
        "numeric": "Variables numériques",
        "binary": "Variables binaires",
        "ordinal": "Variables ordinales",
        "nominal": "Variables nominales",
    }

    with st.form("formulaire_patient"):
        for groupe, titre in groupes.items():
            with st.expander(titre, expanded=groupe == "numeric"):
                colonnes = st.columns(3)

                variables = [variable for variable in TYPES[groupe] if variable in features]

                for i, variable in enumerate(variables):
                    regle = regles.get(variable, {})

                    with colonnes[i % len(colonnes)]:
                        if groupe == "numeric":
                            valeurs[variable] = st.number_input(
                                variable,
                                min_value=(float(regle["min"]) if "min" in regle else None),
                                max_value=(float(regle["max"]) if "max" in regle else None),
                                value=None,
                                key=f"patient_{variable}",
                            )
                        else:
                            valeurs[variable] = st.selectbox(
                                variable,
                                options=get_options(variable, arrived, regles),
                                index=None,
                                placeholder="Non renseigné",
                                key=f"patient_{variable}",
                            )

        soumis = st.form_submit_button("Calculer la prédiction")

    if soumis:
        st.session_state.pop("patient_valide", None)

        try:
            patient = pd.DataFrame([valeurs], columns=features)
            st.session_state["patient_valide"] = prepare_inputs(patient, features, regles)
        except ValueError as erreur:
            st.error(str(erreur))

    if "patient_valide" in st.session_state:
        patient = st.session_state["patient_valide"]
        resultat = predict(modele, patient, seuil).iloc[0]

        renseignees = int(patient.notna().sum(axis=1).iloc[0])
        st.caption(f"{renseignees}/{len(features)} variables renseignées.")

        gauche, droite = st.columns(2)

        gauche.metric(
            "Probabilité estimée — classe 1",
            f"{resultat['probabilite']:.1%}",
        )
        droite.metric(
            "Classe prédite",
            int(resultat["prediction"]),
        )


def show_csv(modele, features, regles, seuil):
    """Affiche la prédiction par import CSV."""
    st.subheader("Prédiction par lot")

    st.caption(
        "Le CSV doit contenir les variables attendues par le modèle, "
        "avec leurs noms en première ligne."
    )

    modele_csv = pd.DataFrame(columns=features)

    st.download_button(
        "Télécharger le modèle de CSV",
        data=modele_csv.to_csv(index=False),
        file_name="patients_template.csv",
        mime="text/csv",
    )

    fichier = st.file_uploader(
        "Importer un fichier CSV",
        type=["csv"],
    )

    if fichier is None:
        return

    try:
        donnees = pd.read_csv(
            fichier,
            sep=INGESTION["separator"],
            na_values=INGESTION["missing_values"],
            encoding=INGESTION["encoding"],
        )

        X = prepare_inputs(donnees, features, regles)
        resultats = predict(modele, X, seuil)

    except (ValueError, UnicodeError) as erreur:
        st.error(f"Fichier invalide : {erreur}")
        return

    st.success(f"{len(resultats)} patients analysés.")

    st.dataframe(resultats)

    st.download_button(
        "Télécharger les prédictions",
        data=resultats.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
    )


def show(arrived: pd.DataFrame) -> None:
    """Affiche l'onglet Prédiction."""
    st.header("Prédiction de l'insuffisance cardiaque")

    if not MODEL_FILE.exists() or not MODEL_CARD_PATH.exists():
        st.error("Le modèle exporté ou sa Model Card est introuvable.")
        return

    modele, card = load_model()
    features = card["input_features"]
    regles = get_rules()

    st.caption(f"Modèle : {card['algorithm']} — Version : {card['model_version']}")

    st.warning(
        "Modèle développé dans le cadre d'un projet universitaire. "
        "Il n'est pas destiné à une utilisation clinique réelle."
    )

    seuil = st.slider(
        "Seuil de classification",
        min_value=0.0,
        max_value=1.0,
        value=float(card["default_threshold"]),
        step=0.01,
    )

    st.caption(
        "La classe 1 est prédite lorsque la probabilité estimée est supérieure ou égale au seuil."
    )

    mode = st.radio(
        "Mode de prédiction",
        ["Patient individuel", "Import CSV"],
        horizontal=True,
    )

    if mode == "Patient individuel":
        show_patient(arrived, modele, features, regles, seuil)
    else:
        show_csv(modele, features, regles, seuil)
