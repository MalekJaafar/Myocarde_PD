# Myocarde_PD : prédire l'insuffisance cardiaque après un infarctus

![tests](https://github.com/MalekJaafar/Myocarde_PD/actions/workflows/tests.yml/badge.svg)
![refresh data](https://github.com/MalekJaafar/Myocarde_PD/actions/workflows/refresh-data.yml/badge.svg)

**Formation :** Master 2 Sciences et ingénierie des données — Aix-Marseille Université — 2026-2027
**Cours :** Processus Data (DataOps, MLOps, LLMOps) — Groupe 6

**Membres :** JAAFAR Malek · ZAYNOUNE Fatima Zahrae

---

## 1. Objectif

Le projet prédit si un patient hospitalisé pour un infarctus du myocarde va développer une
**insuffisance cardiaque chronique** (variable cible **ZSN** : `0` = non, `1` = oui), à partir des
informations connues dès son admission. C'est une **classification supervisée binaire**.

Au départ, le projet était un ensemble de notebooks. Il a été transformé en **système reproductible,
automatisé et surveillé** : pipeline de données, rejeu de l'arrivée des patients, entraînement suivi
avec MLflow, application Streamlit et monitoring, le tout testé et lancé par GitHub Actions.

### Jeu de données

[Myocardial Infarction Complications](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications)
(UCI Machine Learning Repository) : 1 700 patients, 124 colonnes, 394 patients avec ZSN (23,2 %).

---

## 2. Architecture

```
                    ┌──────────────── GitHub Actions ─────────────────┐
                    │ tests.yml : ruff + pytest à chaque push         │
                    │ refresh-data.yml : chaque jour, rejeu + monitoring │
                    └─────────────────────────────────────────────────┘

MI.data ─► Ingestion ─► Validation ─► Transformation ─► Table (Parquet)
           ingest.py    pandera       transform.py          │
                        validate.py                         ▼
                                              Rejeu par lots (replay.py)
                                              historique (lot 0) + 11 lots
                                                 │                │
                                  entraînement ◄─┘                └─► patients arrivés
                           features.py + train.py (MLflow)              │
                                       │                                ▼
                              export_models.py ──► models/       monitoring.py
                                       │              (Evidently : fraîcheur,
                                       ▼               complétude, dérive)
                              Application Streamlit ◄───────────────┘
                        Indicateurs · Prédiction · Monitoring
```

**Aucune valeur en dur :** chemins, variables, règles de validation, paramètres du rejeu, des
modèles et du monitoring sont dans `config/` (fichiers TOML).

---

## 3. Structure du projet

```text
Myocarde_PD/
├── .github/workflows/    # tests.yml et refresh-data.yml
├── .streamlit/           # thème de l'application
├── app/                  # application Streamlit (un fichier par onglet)
├── config/               # tous les paramètres (TOML)
├── data/                 # MI.data, variables.csv, replay_state.json, processed/ (non versionné)
├── models/               # modèle exporté et sa Model Card
├── notebooks/            # exploration, préparation, modélisation, évaluation
├── reports/              # captures MLflow, rapport de monitoring
├── results/              # graphiques des notebooks
├── src/cardiac_pipeline/ # le package Python
├── tests/                # tests automatiques (pytest)
├── pyproject.toml        # dépendances et version du projet
└── uv.lock               # versions exactes des dépendances
```

| Module (`src/cardiac_pipeline/`) | Rôle |
|---|---|
| `config.py` | chargement des fichiers TOML et des chemins |
| `ingest.py`, `validate.py`, `transform.py`, `pipeline.py` | pipeline de données et ligne de commande |
| `replay.py` | rejeu : arrivée des patients par lots |
| `kpis.py` | indicateurs clés |
| `features.py`, `train.py`, `export_models.py` | prétraitement, entraînement MLflow, export du modèle |
| `monitoring.py`, `performance.py` | fraîcheur, complétude, dérive ; performance sur les nouveaux patients |

| Fichier de configuration | Contenu |
|---|---|
| `paths.toml` | chemins des données, rapports et modèles |
| `data.toml` | lecture des données, identifiant, cible, variables exclues |
| `validation.toml` | règles de validation (pandera) |
| `variables.toml` | types et groupes de variables |
| `replay.toml` | part de l'historique, taille des lots |
| `model.toml` | découpage, prétraitement, grilles, validation croisée, MLflow |
| `kpis.toml` | colonnes et seuil des indicateurs |
| `monitoring.toml` | seuils de fraîcheur, de complétude et de dérive |

---

## 4. Installation

**Prérequis :** Git et [uv](https://docs.astral.sh/uv/). Python 3.12 est installé par uv
(version fixée dans `.python-version`).

```bash
git clone https://github.com/MalekJaafar/Myocarde_PD.git
cd Myocarde_PD
uv sync --locked
```

`--locked` installe exactement les versions de `uv.lock` : l'environnement est identique sur tous
les ordinateurs (testé depuis un clone neuf sur un autre PC, sous Linux / WSL). Les outils de
développement (pytest, ruff, ipykernel) sont séparés dans le groupe `dev` de `pyproject.toml`.

### Vérifier l'installation

```bash
uv run ruff check
uv run ruff format --check
uv run pytest
```

Les mêmes vérifications sont lancées par le workflow `tests` à chaque push et pull request.

---

## 5. Utilisation

| Commande | Ce qu'elle fait |
|---|---|
| `uv run python -m cardiac_pipeline.pipeline` | construit et valide la table principale |
| `uv run python -m cardiac_pipeline.pipeline --replay` | fait arriver le lot de patients suivant |
| `uv run python -m cardiac_pipeline.pipeline --reset` | revient à l'historique seul |
| `uv run python -m cardiac_pipeline.train` | entraîne et compare les 9 modèles (MLflow) |
| `uv run python -m cardiac_pipeline.export_models --version 1` | exporte le modèle vers `models/` |
| `uv run python -m cardiac_pipeline.monitoring --check` | contrôles du dernier lot (code 1 si échec) |
| `uv run streamlit run app/streamlit_app.py` | lance l'application (http://localhost:8501) |
| `uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000` | interface MLflow |

---

## 6. DataOps : pipeline, rejeu et automatisation

### Le pipeline de données

1. **Ingestion** : lecture de `MI.data` et des noms de variables, valeurs manquantes identifiées.
2. **Validation** (pandera) : types, plages plausibles, identifiants uniques, cible valide.
   Si la validation échoue, le pipeline s'arrête sans rien enregistrer.
3. **Transformation** : sélection des variables connues à l'admission (par leur nom, jamais par
   leur position), suppression de l'identifiant et des variables mesurées après l'admission.
4. **Enregistrement** : `data/processed/patients.parquet` (1 700 patients, 102 variables + ZSN).

Le pipeline se lance en **une seule commande**, il est **idempotent** (le relancer donne le même
résultat) et son exécution est **journalisée**. Les valeurs manquantes sont conservées à cette
étape : elles sont traitées plus tard, dans le pipeline scikit-learn, pour éviter les fuites.

### Le rejeu : des données qui arrivent chaque jour

Le jeu de données est fixe. Pour simuler l'arrivée de nouveaux patients, **sans dupliquer ni
inventer de données** :

- les 70 % premiers patients (par identifiant) forment l'**historique** (lot 0, 1 190 patients),
  sur lequel le modèle est entraîné ;
- les 510 autres arrivent par **lots de 50** (11 lots), un lot à chaque rejeu ;
- l'avancement est enregistré dans `data/replay_state.json` (commité).

Dupliquer des patients aurait fait bouger les indicateurs, mais les mêmes patients auraient compté
deux fois et le modèle aurait été évalué sur des patients déjà vus.

### Les workflows GitHub Actions

| Workflow | Quand | Ce qu'il fait |
|---|---|---|
| `tests.yml` | à chaque push et pull request | `uv sync --locked`, ruff, pytest |
| `refresh-data.yml` | chaque jour à 8 h 15 UTC, et à la main | rejeu du lot suivant, monitoring `--check`, commit de `replay_state.json` et `monitoring.json`, page Evidently en artefact |

Lancement manuel : onglet **Actions** → **Refresh data** → **Run workflow**. GitHub peut retarder
les workflows programmés : le déclenchement manuel permet de ne pas attendre.

---

## 7. MLOps : prétraitement, entraînement et modèle

### Prétraitement (`features.py`)

- entraînement uniquement sur l'**historique** (les patients du rejeu restent inconnus du modèle) ;
- séparation train / test **stratifiée** (952 / 238 patients) ;
- suppression des variables à plus de 90 % de valeurs manquantes ;
- imputation, standardisation et encodage One-Hot dans un `ColumnTransformer`, **intégré au
  pipeline du modèle** : il est réappris dans chaque pli de validation croisée (pas de fuite).

### Entraînement suivi avec MLflow (`train.py`)

9 modèles comparés : régression logistique, Random Forest et SVM, chacun en version standard,
équilibrée (`class_weight`) et optimisée (`GridSearchCV`). Sélection par **validation croisée
imbriquée** (5 plis externes, 5 internes) sur le **F1-score**, indépendamment du jeu de test.
Chaque run enregistre paramètres, métriques, matrice de confusion et pipeline. Le meilleur
modèle est enregistré dans le Model Registry (`cardiac_classifier`). Captures : `reports/mlflow.md`.

### Modèle retenu (`models/`)

**Random Forest optimisé**, exporté avec sa **Model Card** (`model_card.json` : version, variables,
métriques, seuil, limites). L'application l'utilise sans démarrer MLflow.

| Métrique | Validation croisée | Test (238 patients) |
|---|---:|---:|
| F1-score | 0,517 (± 0,060) | 0,514 |
| Précision | 0,560 | 0,600 |
| Rappel | 0,489 | 0,450 |
| ROC AUC | 0,760 | 0,756 |

**Limites :** jeu de données de taille limitée, classes déséquilibrées, faux négatifs (des patients
malades non détectés), aucune validation clinique : **le modèle n'est pas destiné à un usage médical réel**.

---

## 8. Application

```bash
uv run streamlit run app/streamlit_app.py
```

L'application démarre depuis un clone neuf : les patients arrivés sont recalculés à partir de
`data/replay_state.json`. Après un rafraîchissement automatique, faire `git pull` et relancer.

- **Bandeau de fraîcheur** : dernier lot arrivé, en rouge s'il a plus de 2 jours.
- **Indicateurs** : nombre de patients, taux d'insuffisance cardiaque, âge moyen, part
  d'hypertendus (une définition sous chaque chiffre), taux par lot.
- **Prédiction** : formulaire pour un patient, import d'un fichier CSV (modèle de fichier et
  résultats téléchargeables),
  seuil de décision réglable.
- **Monitoring** : fraîcheur, valeurs manquantes du dernier lot, dérive des variables, et
  performance du modèle sur chaque nouveau lot comparée à la Model Card.

Chaque onglet est dans son propre fichier (`app/tab_*.py`). Thème : `.streamlit/config.toml`.

---

## 9. Monitoring

Le monitoring compare le **dernier lot arrivé** à l'**historique** (lot 0).

| Contrôle | Seuil (`config/monitoring.toml`) | Bloque le workflow ? |
|---|---|---|
| Fraîcheur : âge du dernier lot | 2 jours | oui |
| Complétude : valeurs manquantes du dernier lot | 30 % | oui |
| Dérive (Evidently, distance de Wasserstein) sur 9 variables | 0,35 | non, signalée |
| Performance du modèle sur les nouveaux lots | comparée à la Model Card | non, indicative |

**Pourquoi 0,35 et pas 0,1 (valeur par défaut d'Evidently) ?** En tirant 50 patients au hasard dans
l'historique, le score dépasse 0,33 moins de 5 fois sur 100. Avec 0,1, toutes les variables
seraient signalées à cause de la petite taille des lots.

Rapports : `reports/monitoring.json` (commité par le workflow) et `reports/monitoring.html`
(page Evidently, en artefact du workflow, ignorée par Git).

### Que faire quand le run est rouge ?

1. Ouvrir le run dans l'onglet **Actions** et lire le message `CONTRÔLE ÉCHOUÉ`.
2. **Données périmées** : vérifier que le workflow `refresh-data` a tourné (ou qu'il reste des
   lots à faire arriver), puis le relancer à la main.
3. **Trop de valeurs manquantes** : ouvrir la page Evidently (artefact) pour voir les colonnes
   concernées ; ne pas utiliser ce lot pour réentraîner tant que la source n'est pas corrigée.
4. **Dérive signalée ou performance en baisse** (run vert) : comparer le lot à l'historique dans
   l'onglet Monitoring ; si cela dure sur plusieurs lots, réentraîner le modèle.

---

## 10. Tests

Près de 100 tests automatiques (`uv run pytest`), lancés à chaque push :

| Fichier | Ce qui est vérifié |
|---|---|
| `test_config.py` | présence et cohérence des paramètres de configuration |
| `test_validate.py` | règles de validation pilotées par la configuration |
| `test_ingest_transform.py`, `test_pipeline.py`, `test_cli.py` | pipeline, idempotence, ligne de commande |
| `test_replay.py` | un lot n'arrive qu'une fois, rien ne se passe quand tout est arrivé |
| `test_kpis.py` | valeurs des indicateurs sur des tableaux inventés |
| `test_features.py`, `test_train.py` | stratification, absence de fuite de données, 9 modèles |
| `test_monitoring.py`, `test_performance.py` | contrôles, alerte simulée (code de sortie 1) |
| `test_app.py` | l'application démarre avec ses 3 onglets |

Les tests n'écrivent jamais dans `data/` : ils utilisent des tableaux inventés et des dossiers
temporaires.

---

## 11. Organisation du travail

- **Milestones** (dans l'ordre demandé : construction, dépendances et environnements,
  automatisation) : M1 Architecture et configuration · M2 DataOps · M3 Dépendances et
  environnements · M4 Automatisation · M5 MLOps · M6 Application · M7 Monitoring · M8 Finalisation.
- Une **issue détaillée** par tâche (but, ce qu'on fait, comment on vérifie), avec une assignee.
- Une **branche** et une **pull request** par issue (`Closes #N`) ; chaque PR est relue et
  fusionnée par l'autre membre.
- La **version** monte dans `pyproject.toml` à la fin des milestones, avec un **tag Git**
  (`v0.2.0`, `v0.7.0`, `v1.0.0`).

---

## 12. Notebooks d'exploration

Les notebooks (`notebooks/`, à lancer dans l'ordre 00 à 04) gardent la démarche d'exploration :
noms des variables, audit des données (valeurs manquantes, doublons, corrélations, ACP),
préparation, modélisation et évaluation détaillée (seuil de décision, importance des variables,
patients non détectés). Ils réutilisent les fonctions du package et la configuration, au lieu de
recopier le code. Le notebook `00_noms_variables.ipynb` a besoin d'Internet (`ucimlrepo`).

---

## 13. Source des données et licence

**Jeu de données :** Myocardial Infarction Complications — UCI Machine Learning Repository
([lien](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications)) —
licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

*Projet universitaire réalisé dans le cadre du Master 2 Sciences et ingénierie des données à
Aix-Marseille Université — 2026-2027.*
