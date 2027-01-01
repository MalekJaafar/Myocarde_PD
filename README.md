# Projet de fouille de données - Groupe 6
![tests](https://github.com/MalekJaafar/Myocarde_PD/actions/workflows/tests.yml/badge.svg)


## Prédiction de l'apparition d'une insuffisance cardiaque chronique après un infarctus du myocarde

**Formation :** Master 2 Sciences et ingénierie des données  
**Université :** Aix-Marseille Université  
**Année universitaire :** 2026-2027

### Membres du groupe

- JAAFAR Malek
- ZAYNOUNE Fatima Zahrae

---

## 1. Objectif du projet

Le projet prédit si un patient hospitalisé pour un infarctus du myocarde va développer une insuffisance cardiaque chronique, à partir des informations connues dès son admission.

La variable cible est **ZSN** :

- `0` : absence d'insuffisance cardiaque chronique.
- `1` : présence d'une insuffisance cardiaque chronique.

Il s'agit d'un problème de **classification supervisée binaire**.

Nous comparons trois méthodes de types différents :

- La régression logistique (méthode linéaire).
- La forêt aléatoire (Random Forest).
- Le SVM (Support Vector Machine).

### Jeu de données

Nous utilisons le jeu de données [Myocardial Infarction Complications](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications) du UCI Machine Learning Repository.

| Caractéristique | Valeur |
|---|---:|
| Nombre de patients | 1 700 |
| Nombre de colonnes | 124 |
| Variable cible | ZSN |
| Patients sans complication ZSN | 1 306 |
| Patients avec complication ZSN | 394 |

---

## 2. Structure du projet

```text
Myocarde_PD/
├── .github/workflows/   # tests.yml et refresh-data.yml (GitHub Actions)
├── .streamlit/          # thème de l'application
├── app/                 # application Streamlit (un fichier par onglet)
├── config/              # tous les paramètres (TOML) : rien en dur dans le code
├── data/                # MI.data, variables.csv, replay_state.json, processed/
├── models/              # modèle exporté et sa Model Card
├── notebooks/           # exploration, préparation, modélisation, évaluation
├── reports/             # captures MLflow et rapport de monitoring
├── results/             # graphiques produits par les notebooks
├── src/cardiac_pipeline/# le package Python (pipeline, rejeu, KPIs, modèles, monitoring)
├── tests/               # tests automatiques (pytest)
├── pyproject.toml       # dépendances et version du projet
└── uv.lock              # versions exactes des dépendances
```

| Module (`src/cardiac_pipeline/`) | Rôle |
|---|---|
| `config.py` | chargement des fichiers TOML et des chemins |
| `ingest.py`, `validate.py`, `transform.py`, `pipeline.py` | pipeline de données |
| `replay.py` | rejeu : arrivée des patients par lots |
| `kpis.py` | indicateurs clés |
| `features.py`, `train.py`, `export_models.py` | prétraitement, entraînement MLflow, export du modèle |
| `monitoring.py` | fraîcheur, complétude et dérive des patients arrivés |

Les fichiers générés dans `data/processed/` ne sont pas versionnés sur GitHub.

---

## 3. Installation

### Prérequis

- Python 3.12
- Git
- uv
- Visual Studio Code ou Jupyter Notebook

### Cloner le projet

```bash
git clone https://github.com/MalekJaafar/Myocarde_PD.git
cd Myocarde_PD
```

### Installer les dépendances

```bash
uv sync --locked
```

Les dépendances sont définies dans `pyproject.toml` et leurs versions
sont verrouillées dans `uv.lock`. L'option `--locked` installe exactement
ces versions : l'environnement est identique sur tous les ordinateurs
(testé depuis un clone neuf sur un autre PC, sous Linux / WSL).

Les outils de développement (pytest, ruff, ipykernel) sont séparés dans
le groupe `dev` de `pyproject.toml`. La version de Python est fixée dans
`.python-version` (3.12).

### Vérifier l'installation

```bash
uv run python --version
uv run ruff check
uv run ruff format --check
uv run pytest
```

Les mêmes vérifications sont lancées automatiquement par le workflow
`tests` à chaque push et à chaque pull request.

### Lancer l'application

```bash
uv run streamlit run app/streamlit_app.py
```

L'application s'ouvre sur http://localhost:8501 (voir la partie Application).

## 4. Exécution du projet

Les notebooks doivent être exécutés dans l'ordre suivant, car chacun utilise des fichiers créés par le précédent.

| Ordre | Notebook |
|---:|---|
| 1 | `00_noms_variables.ipynb` |
| 2 | `01_audit_exploration.ipynb` |
| 3 | `02_preparation.ipynb` |
| 4 | `03_modelisation.ipynb` |
| 5 | `04_evaluation.ipynb` |

Chaque notebook se lance depuis le dossier `notebooks/`.

Pour démarrer Jupyter Notebook :

```bash
cd notebooks
jupyter notebook
```

> Le notebook `00_noms_variables.ipynb` nécessite une connexion Internet, car il récupère les noms des colonnes sur le site UCI avec la bibliothèque `ucimlrepo`.

---

## 5. Description des notebooks

### 5.1. Récupération des noms des variables

**Notebook :** `00_noms_variables.ipynb`

Le fichier `MI.data` ne contient pas de noms de colonnes.

Ce notebook récupère les noms et les types des 124 variables sur le site UCI et les enregistre dans `data/variables.csv`.

### 5.2. Audit et exploration des données

**Notebook :** `01_audit_exploration.ipynb`

Ce notebook réalise les opérations suivantes :

- Chargement des données.
- Vérification de la taille et de la structure du jeu de données.
- Identification des types de variables.
- Analyse des valeurs manquantes (15 974 au total).
- Recherche des doublons.
- Analyse de la répartition de la variable cible ZSN (76,8 % / 23,2 %).
- Analyse de l'âge et du ROE.
- Analyse des pressions artérielles égales à zéro.
- Étude du lien entre ZSN_A et ZSN.
- Analyse des corrélations.
- Analyse en composantes principales (ACP).

**Aucune donnée n'est modifiée dans ce notebook.**

### 5.3. Préparation des données

**Notebook :** `02_preparation.ipynb`

#### Sélection des variables

Suppression des variables suivantes :

- L'identifiant du patient.
- Les 12 variables de complications.
- Les 9 variables mesurées après l'admission.

Il reste 102 variables explicatives.

#### Séparation des données

La séparation stratifiée est réalisée avant tout calcul lié au prétraitement.

| Ensemble | Proportion | Nombre de patients |
|---|---:|---:|
| Entraînement | 80 % | 1 360 |
| Test | 20 % | 340 |
| Total | 100 % | 1 700 |

#### Traitement des valeurs manquantes

Suppression des deux variables présentant plus de 90 % de valeurs manquantes :

- `KFK_BLOOD`
- `IBS_NASL`

Il reste 100 variables explicatives.

#### Construction du prétraitement

Le prétraitement est construit à l'aide de `ColumnTransformer`.

| Type de variable | Traitement |
|---|---|
| Numérique (11 variables) | Imputation par la médiane et standardisation |
| Binaire | Imputation par la valeur la plus fréquente |
| Ordinale | Imputation par la valeur la plus fréquente |
| Nominale (7 variables) | Imputation par la valeur la plus fréquente et encodage One-Hot |

Après transformation, les données comportent 128 colonnes.

Le prétraitement est enregistré mais n'est pas appliqué directement. Il est réappris dans chaque pli de validation croisée afin d'éviter les fuites de données.

### 5.4. Modélisation

**Notebook :** `03_modelisation.ipynb`

Ce notebook compare les trois modèles de classification à travers les étapes suivantes :

- Validation croisée stratifiée à 5 plis.
- Pondération des classes avec `class_weight="balanced"`.
- Optimisation des hyperparamètres avec `GridSearchCV`, selon le F1-score.
- Validation croisée imbriquée (5 plis externes et 5 plis internes).
- Mesure des temps d'entraînement et de prédiction.
- Présentation des caractéristiques de la machine utilisée.
- Analyse de la taille des modèles en mémoire.
- Analyse de la complexité théorique.
- Enregistrement des modèles optimisés.

### 5.5. Évaluation finale

**Notebook :** `04_evaluation.ipynb`

L'évaluation finale est réalisée une seule fois sur les 340 patients de l'ensemble de test.

Les analyses réalisées sont :

- Matrice de confusion.
- Précision, rappel, F1-score et exactitude (accuracy).
- Courbe précision-rappel.
- Comparaison avec des modèles naïfs.
- Étude de l'effet du seuil de décision.
- Analyse de l'importance des variables.
- Analyse des patients malades non détectés.

---

## 6. Principaux résultats

### 6.1. Validation croisée imbriquée

| Modèle | F1-score moyen |
|---|---:|
| **Régression logistique** | **0,469** |
| SVM | 0,459 |
| Random Forest | 0,452 |

Le modèle retenu est la **régression logistique**, avec les paramètres suivants :

- `C = 0.1`
- `class_weight = "balanced"`

### 6.2. Résultats sur l'ensemble de test

| Métrique | Valeur |
|---|---:|
| Précision | 0,384 |
| Rappel | 0,544 |
| F1-score | 0,450 |
| Exactitude (accuracy) | 0,691 |

### 6.3. Matrice de confusion

| | Prédit non malade | Prédit malade |
|---|---:|---:|
| Patient non malade | 192 | 69 |
| Patient malade | 36 | 43 |

Le modèle permet de détecter 43 patients malades sur 79.

Cependant, 36 patients malades ne sont pas détectés et 69 patients non malades sont identifiés à tort comme malades.

![Matrice de confusion finale](results/matrice_confusion_finale.png)

### 6.4. Comparaison des modèles optimisés

![Comparaison des modèles optimisés](results/comparaison_modeles_optimises.png)

L'analyse détaillée des résultats se trouve dans le rapport du projet.

---

## DataOps : pipeline, rejeu et automatisation

### Le pipeline de données

```
Données brutes (MI.data) → Ingestion (ingest.py) → Validation (pandera, validate.py)
→ Transformation (transform.py) → Enregistrement (Parquet)
```

- Une seule commande : `uv run python -m cardiac_pipeline.pipeline`.
- Idempotent : relancer le pipeline donne le même résultat, sans doublon.
- Exécution journalisée (logs) ; si la validation échoue, le pipeline
  s'arrête sans rien enregistrer.
- Aucun paramètre en dur : chemins, variables et règles de validation
  sont dans `config/` (`paths.toml`, `data.toml`, `validation.toml`,
  `variables.toml`).

### Le rejeu : des données qui arrivent chaque jour

Le jeu de données est fixe (1 700 patients). Pour simuler l'arrivée de
nouveaux patients, sans dupliquer ni inventer de données :

- les 70 % premiers patients (par identifiant) forment l'historique (lot 0,
  1 190 patients) : c'est sur eux que le modèle est entraîné ;
- les 510 autres arrivent par lots de 50 (11 lots), un lot à chaque rejeu ;
- l'avancement est enregistré dans `data/replay_state.json` (commité) ;
- la table des patients arrivés est `data/processed/patients_arrives.parquet`,
  avec les colonnes `lot` et `date_arrivee`.

Paramètres dans `config/replay.toml`.

```bash
uv run python -m cardiac_pipeline.pipeline --replay   # faire arriver le lot suivant
uv run python -m cardiac_pipeline.pipeline --reset    # revenir à l'historique seul
```

### Les workflows GitHub Actions

| Workflow | Quand | Ce qu'il fait |
|---|---|---|
| `tests.yml` | à chaque push et pull request | `uv sync --locked`, ruff, pytest |
| `refresh-data.yml` | chaque jour à 8 h 15 (UTC) et à la main | fait arriver le lot suivant et commite `replay_state.json` |

Pour le lancer à la main : onglet **Actions** → **Refresh data** →
**Run workflow**.

---

## Application

```bash
uv run streamlit run app/streamlit_app.py
```

L'application s'ouvre sur http://localhost:8501. Elle démarre depuis un
clone neuf : les patients arrivés sont recalculés à partir de
`data/replay_state.json`. Après chaque rafraîchissement automatique,
faire `git pull` puis relancer l'application.

- **Bandeau de fraîcheur** : date du dernier lot arrivé, en rouge s'il a
  plus de 2 jours.
- **Indicateurs** : nombre de patients, taux d'insuffisance cardiaque,
  âge moyen, part d'hypertendus (une définition sous chaque chiffre),
  et taux d'insuffisance cardiaque par lot.
- **Prédiction** : prédiction pour un patient avec le modèle exporté
  (`models/best_model.joblib`).
- **Monitoring** : fraîcheur, valeurs manquantes du dernier lot et dérive.

Chaque onglet est dans son propre fichier (`app/tab_*.py`). Le thème est
défini dans `.streamlit/config.toml`.

---

## Monitoring

Le monitoring compare le dernier lot arrivé à l'historique (lot 0).

```bash
uv run python -m cardiac_pipeline.monitoring           # écrit les rapports
uv run python -m cardiac_pipeline.monitoring --check   # code de sortie 1 si un contrôle échoue
```

| Contrôle | Seuil (`config/monitoring.toml`) | Bloque le workflow ? |
|---|---|---|
| Fraîcheur : âge du dernier lot | 2 jours | oui |
| Complétude : valeurs manquantes du dernier lot | 30 % | oui |
| Dérive (Evidently, distance de Wasserstein) sur 9 variables | 0,35 | non, signalée seulement |

Le seuil de dérive est de 0,35 et non 0,1 (valeur par défaut d'Evidently) :
en tirant 50 patients au hasard dans l'historique, le score dépasse 0,33
moins de 5 fois sur 100. Avec 0,1, toutes les variables seraient
signalées à cause de la petite taille des lots.

Rapports : `reports/monitoring.json` (commité) et `reports/monitoring.html`
(page Evidently, ignorée par Git).

### Que faire quand le run est rouge ?

1. Ouvrir le run dans l'onglet **Actions** et lire le message
   `CONTRÔLE ÉCHOUÉ`.
2. **Données périmées** : vérifier que le workflow `refresh-data` a bien
   tourné (ou qu'il reste des lots à faire arriver), puis le relancer à
   la main.
3. **Trop de valeurs manquantes** : ouvrir `reports/monitoring.html` pour
   voir les colonnes concernées ; ne pas utiliser ce lot pour réentraîner
   tant que la source n'est pas corrigée.
4. **Dérive signalée** (run vert) : comparer le lot à l'historique dans
   l'onglet Monitoring ; si la dérive dure, réentraîner le modèle.

---

## 7. Source des données et licence

**Jeu de données :** Myocardial Infarction Complications

**Source :** UCI Machine Learning Repository

**Lien :** [Accéder au jeu de données](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications)

**Licence des données :** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

---

## Exécution du pipeline de données

Pour construire automatiquement la table principale, exécuter
la commande suivante depuis la racine du projet :

```bash
uv run python -m cardiac_pipeline.pipeline
```

Le pipeline réalise les opérations suivantes :

1. Chargement des données brutes et des noms des variables.
2. Identification des valeurs manquantes.
3. Sélection des variables disponibles à l'admission.
4. Suppression de l'identifiant et des variables exclues.
5. Conservation de la variable cible ZSN.
6. Enregistrement de la table principale au format Parquet.

### Table principale générée

- Fichier : `data/processed/patients.parquet`
- Nombre de patients : 1 700
- Nombre de variables explicatives : 102
- Variable cible : ZSN
- Nombre total de colonnes : 103

Les valeurs manquantes sont conservées à cette étape afin
d'éviter les fuites de données lors du prétraitement.
---

## Configuration du projet

Les paramètres du projet sont externalisés dans le dossier
`config/`, indépendamment du code métier.

Le fichier `config/paths.toml` centralise les chemins des
données sources et des fichiers générés.

Le module `src/cardiac_pipeline/config.py` charge les fichiers
TOML sous forme de dictionnaires Python et résout les chemins
relativement à la racine du projet.

Le fichier config/data.toml centralise les paramètres de lecture des données brutes 

Le module ingest.py utilise ces paramètres sous forme de dictionnaire, chargé par la fonction load_config().

Cette externalisation permet de modifier les paramètres d'ingestion sans intervenir directement dans le code Python.

Des tests automatisés vérifient la présence, les types et la conformité des paramètres de configuration.

### Tests de configuration

```bash
uv run pytest tests/test_config.py -v
```

Les six tests vérifient le chargement de la configuration,
les clés obligatoires, la résolution des chemins,
l'existence des fichiers sources et la gestion des fichiers
de configuration inexistants.

## Configuration de la sélection des variables
Le module transform.py sélectionne désormais les variables par leur nom plutôt que par leur position dans les données sources.

Cette approche permet de garantir une sélection indépendante de l'ordre des colonnes et de limiter les risques de fuite de données.

Les tests automatisés vérifient :

La présence des paramètres obligatoires.

Le nombre de variables dans chaque catégorie.

L'absence de doublons et de variables exclues parmi les variables explicatives.

L'indépendance vis-à-vis de l'ordre des colonnes sources.

L'équivalence avec la méthode de sélection initiale.

## Configuration des contraintes de validation
Le module validate.py charge ces contraintes sous forme de dictionnaire et réutilise les paramètres de sélection définis dans config/data.toml, afin d'éviter la duplication des règles métier.

Les tests automatisés vérifient la conformité des paramètres, le rejet des valeurs invalides, l'unicité des identifiants et l'acceptation des données conformes.

Les contraintes de validation initiales sont conservées.
## Configuration des dictionnaires métier
Le fichier config/variables.toml centralise les catégories et les groupes de variables médicales.

La classification s'appuie sur les métadonnées du jeu de données UCI Myocardial Infarction Complications et sur les choix de prétraitement du projet.


### Préparation des données pour la modélisation

Le module features.py centralise la préparation des données.

- load_historical_table() sélectionne les patients historiques
  à partir du mécanisme de rejeu.
- split_data() réalise une séparation train/test stratifiée.
- select_columns() sélectionne les variables suffisamment renseignées.
- build_preprocessor() construit le prétraitement scikit-learn.

Les paramètres sont définis dans config/model.toml et les types
des variables dans config/variables.toml.

La sélection des variables, l'imputation, la standardisation
et l'encodage sont appris uniquement sur les données
d'entraînement, y compris pendant la validation croisée.

Les patients réservés au rejeu sont exclus de l'entraînement
et de l'évaluation initiale.

### Interface en ligne de commande (CLI)

Le pipeline utilise argparse pour gérer les options d'exécution.

Construction et validation de la table principale :

```bash
uv run python -m cardiac_pipeline.pipeline
```

Construction de la table principale et arrivée du prochain lot :

```bash
uv run python -m cardiac_pipeline.pipeline --replay
```

Réinitialisation du rejeu à l'historique initial :

```bash
uv run python -m cardiac_pipeline.pipeline --reset
```

Affichage des options disponibles :

```bash
uv run python -m cardiac_pipeline.pipeline --help
```

Les options --replay et --reset sont mutuellement exclusives.
Le paramétrage du rejeu est défini dans config/replay.toml.
Les tests utilisent des fichiers temporaires afin de préserver
l'état réel du rejeu.


### Réutilisation des modules dans les notebooks

Les cinq notebooks réutilisent les modules Python
et les fichiers de configuration du projet.

- `ingest.py` : chargement des données brutes.
- `transform.py` : sélection des variables explicatives.
- `validate.py` : validation des données.
- `kpis.py` : calcul des indicateurs.
- `config.py` : résolution des chemins du projet.
- `variables.toml` : types et groupes métier des variables.

Les notebooks conservent leur rôle d'exploration,
de visualisation et de présentation des expérimentations.

La préparation et la modélisation historiques seront
progressivement externalisées dans les modules MLOps.

Les paramètres de production seront configurés
indépendamment des notebooks.

## Entraînement des modèles et suivi avec MLflow

Le module `train.py` permet d'entraîner et de comparer les modèles
de classification à partir des données historiques.

L'entraînement utilise le module `features.py` et les paramètres
définis dans `config/model.toml`.

### Lancer l'entraînement

```bash
uv run python -m cardiac_pipeline.train
```

Neuf variantes sont comparées : régression logistique, Random Forest
et SVM, avec et sans équilibrage, puis avec optimisation des
hyperparamètres.

La sélection du meilleur modèle repose sur le F1-score moyen
en validation croisée, indépendamment du jeu de test.

### Consulter les résultats

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

L'interface MLflow est accessible sur http://127.0.0.1:5000.

L'expérience `Myocarde_PD` contient les hyperparamètres, les métriques,
les matrices de confusion et les pipelines entraînés.

Le meilleur modèle est enregistré dans le Model Registry sous
le nom `cardiac_classifier`.

La base MLflow et les artefacts sont stockés localement.

### Export du modèle

```bash
uv run python -m cardiac_pipeline.export_models --version 1
```

Le modèle et sa Model Card sont enregistrés dans le dossier `models/`.

- `best_model.joblib` : pipeline complet utilisé par l'application.
- `model_card.json` : version, métriques, hyperparamètres et limites.

L'application peut utiliser le modèle exporté sans démarrer MLflow.


