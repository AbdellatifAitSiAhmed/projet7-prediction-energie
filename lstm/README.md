# Prévision énergétique — LSTM V1 et V2

## Exécution
Depuis le dossier `lstm/`, créer un environnement Python compatible avec `requirements.txt`, installer les dépendances, placer le CSV privé original (83 colonnes) dans `data/dataset.csv` ou définir `ENERGY_DATA_PATH`. Exécuter `notebooks/lstm_energy_forecasting.ipynb` puis `notebooks/lstm_v2_residual.ipynb` dans cet ordre. Les sorties V1 sont nécessaires à V2. Les notebooks sont livrés sans sorties de cellules.

## Inférence sans réentraînement
Le checkpoint V2 et les deux scalers se trouvent dans `artifacts/lstm_v2/final_model/` dans le paquet local. `input_columns.txt` contient les 68 entrées ordonnées. Les scalers sont au format joblib (ne charger que des fichiers de confiance).

```python
from notebooks.lstm_v2_inference import load_bundle, predict_next
model, xs, ys, meta = load_bundle('artifacts/lstm_v2/final_model')
# history_df : DataFrame des observations nettoyées, avec time et les 68 variables.
result = predict_next(history_df, model, xs, ys, meta)
print(result['predicted_Wh'])
```

Fenêtre : 12 observations consécutives espacées de 10 minutes, 68 variables par observation. Horizon : prochain pas (10 minutes). V2 inclut déjà la connexion résiduelle : la sortie brute Keras est standardisée, et `predict_next()` applique le scaler inverse et retourne directement des Wh. Ne pas ajouter de nouveau la dernière consommation.

## Résultats
`artifacts/lstm_v2/test_metrics.csv` : baseline, V1 et V2 sur 13 951 cibles communes. `test_predictions_two_columns.csv` : y_true, y_pred en Wh. Le CSV complet contient également les horodatages pour les comparaisons. Le test a été réutilisé pour V2 ; la provenance de l'imputation reste non vérifiée.

## Confidentialité
Le dataset original est absent. Les artefacts dérivés, notamment prédictions réelles, scalers et checkpoint, sont ignorés par Git par défaut. Ne les publier qu'après autorisation du propriétaire des données. Les notebooks contiennent des statistiques agrégées historiques : vérifier également leur autorisation de diffusion. Voir `docs/lstm_v2_handover.md`.
