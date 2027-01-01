# Suivi des expérimentations avec MLflow

## Comparaison des modèles

Neuf variantes de modèles ont été entraînées sur les données historiques.
La comparaison repose sur le F1-score moyen obtenu par validation croisée.

![Comparaison des modèles](mlflow_comparaison_modeles.png)

## Modèle retenu

Le Random Forest optimisé obtient le meilleur F1-score moyen
en validation croisée (0,517).

Hyperparamètres retenus :

- n_estimators : 200
- max_depth : 5
- class_weight : balanced
- random_state : 42

## Performances sur le jeu de test

| Métrique | Valeur |
|---|---:|
| F1-score | 0,514 |
| Précision | 0,600 |
| Rappel | 0,450 |
| AUC-ROC | 0,756 |

![Métriques du modèle](mlflow_metriques.png)

## Matrice de confusion

![Matrice de confusion](mlflow_matrice_confusion.png)

Sur les 238 patients du jeu de test, le modèle classe correctement
187 patients. Il ne détecte cependant que 27 des 60 cas positifs,
ce qui constitue une limite importante.

## Model Registry

Le modèle retenu est enregistré sous le nom cardiac_classifier,
version 1, avec son pipeline de prétraitement.

![Model Registry](mlflow_model_registry.png)

Le rechargement du modèle a été testé et produit les mêmes
performances que celles enregistrées lors de l'entraînement.