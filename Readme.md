================================================================
PROJET DE FOUILLE DE DONNÉES - GROUPE 6
Prédiction de l'apparition d'une insuffisance cardiaque chronique
après un infarctus du myocarde
================================================================

Master 2 Sciences et ingénierie des données - Aix-Marseille Université
Année 2026-2027

Membres du groupe :
- JAAFAR Malek
- ZAYNOUNE Fatima Zahrae


----------------------------------------------------------------
1. OBJECTIF DU PROJET
----------------------------------------------------------------

Le projet prédit si un patient hospitalisé pour un infarctus du
myocarde va développer une insuffisance cardiaque chronique
(variable ZSN : 0 = non, 1 = oui), à partir des informations
connues dès son admission.

C'est un problème de classification supervisée binaire. Nous
comparons trois méthodes de types différents :
- la régression logistique (méthode linéaire) ;
- la forêt aléatoire / Random Forest  ;
- le SVM .

Données : jeu « Myocardial Infarction Complications » du UCI
Machine Learning Repository (1700 patients, 124 colonnes).
https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications


----------------------------------------------------------------
2. STRUCTURE DU DOSSIER
----------------------------------------------------------------

Projet_FODO_Groupe6/
|
|-- readme.txt              
|-- requirements.txt        liste des bibliothèques Python à installer
|
|-- data/
|   |-- raw/
|   |   |-- MI.data         fichier de données brut (UCI)
|   |-- variables.csv       noms et types des 124 colonnes (créé par le notebook 00)
|   |-- processed/          fichiers créés par le notebook 02
|                           (données d'entraînement et de test, prétraitement)
|
|-- notebooks/
|   |-- 00_noms_variables.ipynb
|   |-- 01_audit_exploration.ipynb
|   |-- 02_preparation.ipynb
|   |-- 03_modelisation.ipynb
|   |-- 04_evaluation.ipynb
|
|-- results/                graphiques produits par les notebooks (.png)


----------------------------------------------------------------
3. INSTALLATION
----------------------------------------------------------------

1. Installer Python .

2. Ouvrir un terminal dans le dossier du projet, puis installer
   les bibliothèques :

       pip install -r requirements.txt

   Bibliothèques utilisées : pandas, numpy, scikit-learn,
   matplotlib, joblib, ucimlrepo, jupyter.

3. Vérifier que le fichier MI.data se trouve bien dans data/raw/.


----------------------------------------------------------------
4. EXÉCUTION
----------------------------------------------------------------

Les notebooks doivent être exécutés DANS L'ORDRE (00, 01, 02, 03,
puis 04), car chacun utilise des fichiers créés par le précédent.
Chaque notebook se lance depuis le dossier notebooks/.

Le notebook 00 a besoin d'une connexion internet (il récupère les
noms des colonnes sur le site UCI avec ucimlrepo).


----------------------------------------------------------------
5. CE QUE FAIT CHAQUE NOTEBOOK
----------------------------------------------------------------

00_noms_variables
    Le fichier MI.data ne contient pas de noms de colonnes.
    Ce notebook récupère les noms et les types des 124 variables
    sur le site UCI et les enregistre dans data/variables.csv.

01_audit_exploration
    Chargement des données et vérification de leur structure :
    taille, types, valeurs manquantes (15974 au total), doublons.
    Répartition de la variable cible ZSN (76,8 % / 23,2 %),
    analyse de l'âge, du ROE, des pressions égales à zéro,
    lien entre ZSN_A et ZSN, corrélations et ACP.
    Aucune donnée n'est modifiée dans ce notebook.

02_preparation
    - Choix des variables : on retire l'identifiant, les 12
      complications et les 9 variables mesurées après
      l'admission. Il reste 102 variables.
    - Séparation stratifiée train (80 %, 1360 patients) /
      test (20 %, 340 patients), AVANT tout calcul.
    - Suppression des 2 variables avec plus de 90 % de valeurs
      manquantes (KFK_BLOOD, IBS_NASL). Il reste 100 variables.
    - Construction du prétraitement (ColumnTransformer) :
      médiane + standardisation pour les 11 variables numériques,
      valeur la plus fréquente pour les binaires et ordinales,
      valeur la plus fréquente + one-hot pour les 7 nominales.
      Résultat : 128 colonnes.
    Le prétraitement est enregistré mais pas appliqué : il est
    réappris dans chaque pli de validation croisée pour éviter
    la fuite de données.

03_modelisation
    - Validation croisée stratifiée à 5 plis des trois modèles.
    - Pondération des classes (class_weight="balanced").
    - Réglage des hyperparamètres avec GridSearchCV (critère F1).
    - Validation croisée imbriquée (5 plis externes, 5 internes).
    - Temps d'entraînement et de prédiction, avec les
      spécifications de la machine, taille des modèles en
      mémoire et complexité théorique.
    - Enregistrement des modèles optimisés.

04_evaluation
    Évaluation finale, une seule fois, sur les 340 patients du
    test : matrice de confusion, précision, rappel, F1-score,
    accuracy, courbe précision-rappel, comparaison avec des
    modèles naïfs, effet du seuil de décision, importance des
    variables et analyse des malades manqués.


----------------------------------------------------------------
6. PRINCIPAUX RÉSULTATS
----------------------------------------------------------------

Modèle retenu : régression logistique (C = 0,1, classes équilibrées).

Validation croisée imbriquée (F1 moyen) :
    Régression logistique : 0,469
    SVM                   : 0,459
    Random Forest         : 0,452

Test final (régression logistique) :
    Précision 0,384 - Rappel 0,544 - F1 0,450 - Accuracy 0,691
    43 malades détectés sur 79, 36 manqués, 69 fausses alertes.

L'analyse détaillée des résultats se trouve dans le rapport.

Source des données :
Myocardial Infarction Complications - UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications
Licence : CC BY 4.0
https://creativecommons.org/licenses/by/4.0/