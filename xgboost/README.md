# Prédiction de la consommation énergétique du campus à 10 minutes

Ce projet prédit la **consommation énergétique totale du campus (en Wh) sur les 10 prochaines minutes**
à partir de mesures de capteurs, de variables de calendrier et de l'historique de consommation.
Le modèle utilisé est **XGBoost** (`XGBRegressor`), un modèle de la famille des arbres de décision
entraîné par gradient boosting. L'entraînement s'exécute sur **CPU**.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `DSC.py` | Nettoie le dataset et ajoute des colonnes |
| `train_xgboost_v2.py` | Entraîne, évalue et sauvegarde le modèle XGBoost |
| `README.md` | Ce fichier |

> **Le dataset n'est pas fourni** : il est privé et ne doit pas être publié sur GitHub.

## Prérequis

- Python 3.10 ou plus récent
- Windows (les commandes ci-dessous sont pour PowerShell ou l'invite de commandes)

## Données

1. Placez votre fichier de données à la racine du projet.
2. **Nommez-le exactement `DATASET.csv`.**
3. Lancez `DSC.py` pour nettoyer le dataset et ajouter les colonnes nécessaires à l'entraînement
   (voir « Utilisation »).

Le script d'entraînement attend un fichier CSV trié chronologiquement, avec un pas de **10 minutes**, qui contient :

- une colonne `time` ;
- une colonne cible `Target` : la consommation énergétique à t + 10 min ;
- la colonne `total_all_channels_energy_wh` : la consommation actuelle ;
- les variables d'entrée : calendrier (sinus et cosinus de l'heure, du jour de la semaine, du jour du mois et
  du mois, indicateur de week-end), mesures de capteurs (`sXX_temperature`, `_co2`, `_humidity`,
  `_illumination`, `_pressure`, `_voc`) et historique d'énergie (`energy_lag_*`, `energy_rolling_*`).

## Installation

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter ipykernel joblib
```

Sous Linux ou macOS, remplacez la deuxième ligne par `source venv/bin/activate`.

## Utilisation

```bash
# 1. Nettoyer le dataset et ajouter les colonnes
python DSC.py

# 2. Entraîner et évaluer le modèle
python train_xgboost_v2.py
```

Les graphiques s'ouvrent dans des fenêtres : fermez chacune pour que le script continue jusqu'à la sauvegarde.
Pour n'enregistrer que les images sans les afficher, mettez `SHOW_PLOTS = False` au début de
`train_xgboost_v2.py`.

## Ce que fait `train_xgboost_v2.py`

1. **Chargement** de `DATASET.csv`, tri par date et vérification du pas de 10 minutes.
2. **Nouvelles variables** : consommation à la même heure la veille et la semaine précédente, variations de la
   consommation sur 1 et 3 pas (les 1 008 premières lignes sont retirées à cause du lag d'une semaine).
3. **Découpage chronologique** 70 % / 15 % / 15 % (entraînement, validation, test), avec un décalage d'un pas
   entre les blocs pour éviter tout chevauchement de la cible.
4. **Baseline de persistance** : la consommation à t + 10 min est supposée égale à la consommation actuelle.
5. **Comparaison de 6 configurations** sur la validation (cible directe ou variation, nouvelles variables,
   différences de capteurs, sans capteurs bruts, objectif quadratique).
6. **Recherche aléatoire** de 60 essais sur la meilleure configuration, avec early stopping sur la validation.
7. **Modèle final** réentraîné sur entraînement + validation, puis évalué une seule fois sur le test.
8. **Évaluation** : MAE, RMSE, R², MAPE, WAPE, biais, erreur par tranche de consommation, graphiques.

## Fichiers générés

| Fichier | Contenu |
|---|---|
| `experiments_v2.csv` | Comparaison des 6 configurations (validation) |
| `search_results_v2.csv` | Les 60 essais de la recherche aléatoire |
| `best_xgboost_model_v2.json` | Modèle XGBoost sauvegardé |
| `model_metadata_v2.json` | Variables d'entrée, hyperparamètres et métriques |
| `evaluation_plots_v2.png` | Prédictions vs réel, résidus, erreurs |
| `feature_importance_v2.png` | Les 20 variables les plus importantes |

Pour utiliser le modèle sauvegardé, le fichier `model_metadata_v2.json` indique la liste ordonnée des
colonnes d'entrée. Quand la cible est apprise en variation (clé `predicts_delta`), la prédiction finale est :

```
prédiction = modèle.predict(X) + total_all_channels_energy_wh
```

## Résultats (jeu de test, 10 185 lignes)

| Modèle | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) |
|---|---|---|---|---|
| Baseline (persistance) | 18,90 | 26,07 | 0,867 | 7,35 |
| XGBoost V1 (cible directe) | 14,31 | 22,28 | 0,903 | 5,33 |
| **XGBoost V2 (variation + lags jour/semaine)** | **13,94** | **22,00** | **0,905** | **5,19** |

Le modèle final réduit le MAE de 26,2 % par rapport à la baseline. L'erreur se concentre sur les fortes
consommations : les pics sont sous-estimés d'environ 8 Wh en moyenne.

Ces résultats ont été obtenus sur le dataset privé du projet ; ils peuvent varier avec d'autres données.

## Limites

- Les écarts entre les 6 configurations (≈ 0,2 Wh de MAE en validation) sont faibles, du même ordre que la
  variabilité de la recherche aléatoire.
- Les démarrages brusques d'activité sont anticipés avec un léger retard.
- Le projet repose sur un seul découpage chronologique (pas de validation croisée).
