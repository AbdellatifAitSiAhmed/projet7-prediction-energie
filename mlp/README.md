# MLP : prédiction à 10 minutes

- Notebook : `MLP_Energy_Consumption_Prediction_v5.ipynb`
- `artifacts/mlp_best_v2_10min.keras` : modèle
- `artifacts/mlp_scaler_v2_10min.pkl` : StandardScaler (ajusté sur le train)
- `artifacts/mlp_features_v2_10min.pkl` : 66 colonnes d'entrée, dans l'ordre
- `mlp_test_metrics.csv` : MAE, RMSE, R² sur le test
- `mlp_v2_test_predictions_simple.csv` : y_true, y_pred en Wh

Le modèle prédit la variation E(t+10) - E(t).
Prédiction finale = consommation actuelle + sortie du modèle.
