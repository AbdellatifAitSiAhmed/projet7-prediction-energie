# Projet 7 : Système intelligent de prédiction de consommation d'énergie

Encadrant : Mr. Elkabtane Hamada
Équipe : Abdellatif AIT SI AHMED, Mohamed SIRAGE-EDDINE, Yahya MBIRKAT, Saad HEROUCH, Mohamed BAYMIK

## Objectif
Prédire la consommation énergétique totale du campus (Wh) sur les 10 prochaines minutes.

## Contenu
| Dossier | Contenu |
|---|---|
| `preparation_donnees/` | nettoyage, fusion, découpage train/validation/test |
| `xgboost/` | modèle XGBoost |
| `lstm/` | modèle LSTM |
| `mlp/` | modèle MLP (notebook, modèle, scaler, prédictions) |
| `dashboard/` | tableau de bord Streamlit |
| `rapport/` | sources LaTeX et PDF du rapport |

## Résultats sur le jeu de test
| Modèle | MAE (Wh) | RMSE (Wh) | R² |
|---|---|---|---|
| XGBoost V2 | 13,94 | 22,00 | 0,905 |
| LSTM V2 | 15,88 | 24,43 | 0,9087 |
| MLP V2 | 18,53 | 26,12 | 0,8960 |

Chaque modèle est comparé à la persistance (prochaine valeur = valeur actuelle).
Les ensembles de test diffèrent légèrement selon le modèle (voir le rapport).

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation
1. Télécharger le CSV (voir `data/README.md`) et le placer dans `data/`.
2. Ouvrir le notebook du modèle voulu (Google Colab ou Jupyter).
3. Lancer le tableau de bord : `streamlit run dashboard/app.py`.
