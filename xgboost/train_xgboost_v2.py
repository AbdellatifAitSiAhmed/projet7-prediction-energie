import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# =====================================
# 0. Configuration
# =====================================

CSV_PATH = "NEDS.csv"
TARGET = "Target"
CURRENT = "total_all_channels_energy_wh"   

SEED = 42
STEP_MIN = 10          # pas d'echantillonnage des donnees (minutes)
HORIZON_STEPS = 1      # Target = t+10 min = 1 pas de 10 min
GAP = HORIZON_STEPS    # lignes retirees a la frontiere entre deux blocs
N_ITER = 60            # essais de la recherche aleatoire finale
EARLY_STOP = 50        # patience de l'early stopping
SHOW_PLOTS = True      # False : sauvegarde les images sans ouvrir de fenetres

# Hyperparametres trouves lors de l'entrainement v1 (servent a comparer
# rapidement les configurations avant la recherche finale)
FIXED_PARAMS = {
    "colsample_bytree": 0.9211,
    "gamma": 0.2249,
    "learning_rate": 0.03267,
    "max_depth": 6,
    "min_child_weight": 8,
    "reg_alpha": 0.1913,
    "reg_lambda": 3.4149,
    "subsample": 0.9845,
}
INT_PARAMS = {"max_depth", "min_child_weight"}


# =====================================
# 1. Chargement + verification du pas de temps
# =====================================

df = pd.read_csv(CSV_PATH)
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

steps = df["time"].diff().dropna()
common_step = steps.mode()[0]
share = (steps == common_step).mean() * 100
print(f"Pas d'echantillonnage le plus frequent : {common_step} ({share:.1f} % des lignes)")
if common_step != pd.Timedelta(minutes=STEP_MIN):
    print(f"ATTENTION : le pas n'est pas de {STEP_MIN} min. Ajustez STEP_MIN et HORIZON_STEPS.")
if share < 99:
    print("ATTENTION : donnees irregulieres (trous). Les lags par decalage de lignes "
          "ne correspondent pas exactement a 24 h / 7 jours.")


# =====================================
# 2. Nouvelles variables
# =====================================

DAY = 1440 // STEP_MIN      # nb de pas dans 24 h
WEEK = 7 * DAY              # nb de pas dans 7 jours

new = {}

# Lags saisonniers : "meme heure que la cible" la veille et la semaine precedente
new["lag_day_target"] = df[CURRENT].shift(DAY - HORIZON_STEPS)
new["lag_day"] = df[CURRENT].shift(DAY)
new["lag_week_target"] = df[CURRENT].shift(WEEK - HORIZON_STEPS)
new["lag_week"] = df[CURRENT].shift(WEEK)

# Dynamique recente de la consommation
new["energy_diff_1"] = df[CURRENT].diff(1)
new["energy_diff_3"] = df[CURRENT].diff(3)

ENERGY_NEW = list(new.keys())

# Differences des capteurs CO2 / illumination / VOC
pattern_diff = re.compile(r"^s\d+_(co2|illumination|voc)$")
pattern_raw = re.compile(r"^s\d+_")

sensor_diff_src = [c for c in df.columns if pattern_diff.match(c)]
for c in sensor_diff_src:
    new[f"{c}_diff1"] = df[c].diff(1)
    new[f"{c}_diff3"] = df[c].diff(3)
SENSOR_DIFF = [k for k in new if k.endswith(("_diff1", "_diff3")) and k.startswith("s")]

df = pd.concat([df, pd.DataFrame(new)], axis=1)

n_before = len(df)
df = df.dropna().reset_index(drop=True)
print(f"Lignes supprimees par dropna : {n_before - len(df)} / {n_before} "
      f"(les premieres lignes, a cause des lags longs)")

# Jeux de variables
exclude = {TARGET, "time"} | set(new.keys())
BASE = [c for c in df.columns if c not in exclude]
RAW_SENSORS = [c for c in BASE if pattern_raw.match(c)]
NO_RAW = [c for c in BASE if c not in RAW_SENSORS]


# =====================================
# 3. Decoupage chronologique 70 / 15 / 15 (avec gap)
# =====================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

tr = df.iloc[:train_end - GAP]
va = df.iloc[train_end:val_end - GAP]
te = df.iloc[val_end:]
trva = pd.concat([tr, va])

print(f"\nTrain : {len(tr)} | Val : {len(va)} | Test : {len(te)}")


# =====================================
# 4. Outils
# =====================================

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAPE (%)": np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100,
        "WAPE (%)": np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100,
        "Biais": np.mean(y_pred - y_true),
    }


def make_model(params, objective, n_estimators, early_stopping=False):
    kwargs = dict(
        **params,
        objective=objective,
        eval_metric="mae",
        tree_method="hist",
        n_estimators=n_estimators,
        random_state=SEED,
        n_jobs=-1,
    )
    if early_stopping:
        kwargs["early_stopping_rounds"] = EARLY_STOP
    return XGBRegressor(**kwargs)


def fit_eval_val(features, delta, objective, params):
    """Entraine sur train, early stopping + score sur validation."""
    y_tr = tr[TARGET] - tr[CURRENT] if delta else tr[TARGET]
    y_va = va[TARGET] - va[CURRENT] if delta else va[TARGET]

    model = make_model(params, objective, 3000, early_stopping=True)
    model.fit(tr[features], y_tr, eval_set=[(va[features], y_va)], verbose=False)

    best_iter = int(model.best_iteration) + 1
    pred = model.predict(va[features], iteration_range=(0, best_iter))
    if delta:
        pred = pred + va[CURRENT].values
    return evaluate(va[TARGET], pred), best_iter


def fit_final(features, delta, objective, params, best_iter):
    """Entraine sur train + validation avec le nombre d'arbres trouve."""
    y = trva[TARGET] - trva[CURRENT] if delta else trva[TARGET]
    model = make_model(params, objective, int(best_iter * 1.15))
    model.fit(trva[features], y, verbose=False)
    return model


def predict_test(model, features, delta):
    pred = model.predict(te[features])
    if delta:
        pred = pred + te[CURRENT].values
    return pred


# =====================================
# 5. Baseline de persistance
# =====================================

baseline_val = evaluate(va[TARGET], va[CURRENT])
baseline_test = evaluate(te[TARGET], te[CURRENT])
print(f"\nBaseline persistance - MAE validation : {baseline_val['MAE']:.4f} | "
      f"MAE test : {baseline_test['MAE']:.4f}")


# =====================================
# 6. Comparaison des configurations (sur la VALIDATION)
# =====================================

ABS = "reg:absoluteerror"
EXPERIMENTS = [
    ("1. V1 : cible directe, variables d'origine", BASE, False, ABS),
    ("2. Delta, variables d'origine", BASE, True, ABS),
    ("3. Delta + lags jour/semaine", BASE + ENERGY_NEW, True, ABS),
    ("4. Delta + lags + diff capteurs", BASE + ENERGY_NEW + SENSOR_DIFF, True, ABS),
    ("5. Idem 4, sans capteurs bruts", NO_RAW + ENERGY_NEW + SENSOR_DIFF, True, ABS),
    ("6. Idem 4, objectif squarederror", BASE + ENERGY_NEW + SENSOR_DIFF, True, "reg:squarederror"),
]

print("\n=== Comparaison des configurations (parametres v1 fixes) ===")
rows = []
for name, feats, delta, obj in EXPERIMENTS:
    met, best_iter = fit_eval_val(feats, delta, obj, FIXED_PARAMS)
    rows.append({"Configuration": name, "Nb variables": len(feats),
                 "Val MAE": met["MAE"], "Val RMSE": met["RMSE"],
                 "Val WAPE (%)": met["WAPE (%)"], "Arbres": best_iter})
    print(f"{name:<48} val MAE = {met['MAE']:.4f} | RMSE = {met['RMSE']:.4f} | arbres = {best_iter}")

exp_df = pd.DataFrame(rows)
exp_df.to_csv("experiments_v2.csv", index=False)

best_idx = int(exp_df["Val MAE"].idxmin())
best_name, best_feats, best_delta, best_obj = EXPERIMENTS[best_idx]
print(f"\nMeilleure configuration (MAE validation) : {best_name}")
print(f"Baseline MAE validation : {baseline_val['MAE']:.4f}")


# =====================================
# 7. Recherche aleatoire sur la meilleure configuration
# =====================================

param_distributions = {
    "learning_rate": loguniform(0.01, 0.2),
    "max_depth": randint(3, 10),
    "min_child_weight": randint(1, 10),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.5, 0.5),
    "gamma": uniform(0, 0.5),
    "reg_alpha": loguniform(1e-3, 10),
    "reg_lambda": loguniform(0.5, 20),
}

best = {
    "val_mae": float(exp_df.loc[best_idx, "Val MAE"]),
    "params": dict(FIXED_PARAMS),
    "best_iter": int(exp_df.loc[best_idx, "Arbres"]),
}
results = []

print(f"\nRecherche aleatoire : {N_ITER} essais")
for i, params in enumerate(ParameterSampler(param_distributions, n_iter=N_ITER,
                                            random_state=SEED), start=1):
    params = {k: (int(v) if k in INT_PARAMS else float(v)) for k, v in params.items()}
    met, best_iter = fit_eval_val(best_feats, best_delta, best_obj, params)
    results.append({**params, "val_mae": met["MAE"], "best_iter": best_iter})

    if met["MAE"] < best["val_mae"]:
        best = {"val_mae": met["MAE"], "params": params, "best_iter": best_iter}

    print(f"[{i:>3}/{N_ITER}] val MAE = {met['MAE']:.4f} (arbres = {best_iter}) "
          f"| meilleur = {best['val_mae']:.4f}")

pd.DataFrame(results).sort_values("val_mae").to_csv("search_results_v2.csv", index=False)

print("\nMeilleurs hyperparametres :")
for k, v in best["params"].items():
    print(f"  {k}: {v}")
print(f"  n_estimators (early stopping) : {best['best_iter']}")
print(f"Meilleur MAE validation : {best['val_mae']:.4f}")


# =====================================
# 8. Modeles finaux (train + validation) et evaluation sur le TEST
# =====================================

# V1 (reference) : cible directe, variables d'origine, parametres v1
name_v1, feats_v1, delta_v1, obj_v1 = EXPERIMENTS[0]
model_v1 = fit_final(feats_v1, delta_v1, obj_v1, FIXED_PARAMS, int(exp_df.loc[0, "Arbres"]))
pred_v1 = predict_test(model_v1, feats_v1, delta_v1)

# V2 : meilleure configuration
model_v2 = fit_final(best_feats, best_delta, best_obj, best["params"], best["best_iter"])
pred_v2 = predict_test(model_v2, best_feats, best_delta)

metrics_v1 = evaluate(te[TARGET], pred_v1)
metrics_v2 = evaluate(te[TARGET], pred_v2)

print("\n=== Resultats sur le TEST ===")
comparison = pd.DataFrame({
    "Baseline": baseline_test,
    "V1 (direct)": metrics_v1,
    "V2 (meilleure)": metrics_v2,
})
print(comparison.round(4))

gain_base = (1 - metrics_v2["MAE"] / baseline_test["MAE"]) * 100
gain_v1 = (1 - metrics_v2["MAE"] / metrics_v1["MAE"]) * 100
print(f"\nGain MAE V2 vs baseline : {gain_base:.1f} %")
print(f"Gain MAE V2 vs V1       : {gain_v1:.1f} %")
if gain_v1 <= 0:
    print("Note : la V2 n'ameliore pas la V1 sur le test.")


# =====================================
# 9. Erreur par niveau de consommation (pics)
# =====================================

y_te = te[TARGET].values
d = pd.DataFrame({
    "niveau": pd.qcut(y_te, 5, duplicates="drop"),
    "e1": pred_v1 - y_te,
    "e2": pred_v2 - y_te,
})
g = d.groupby("niveau", observed=True)
level_table = pd.DataFrame({
    "MAE V1": g["e1"].apply(lambda s: s.abs().mean()),
    "Biais V1": g["e1"].mean(),
    "MAE V2": g["e2"].apply(lambda s: s.abs().mean()),
    "Biais V2": g["e2"].mean(),
})
print("\nErreur par quintile de consommation reelle (biais < 0 = sous-estimation) :")
print(level_table.round(2))


# =====================================
# 10. Graphiques
# =====================================

time_te = te["time"].values
residuals = pred_v2 - y_te
n_zoom = min(500, len(y_te))

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
ax.plot(time_te[:n_zoom], y_te[:n_zoom], label="Reel", lw=1.6)
ax.plot(time_te[:n_zoom], pred_v2[:n_zoom], label="XGBoost V2", lw=1.2)
ax.plot(time_te[:n_zoom], pred_v1[:n_zoom], label="XGBoost V1", lw=1.0, alpha=0.7)
ax.plot(time_te[:n_zoom], te[CURRENT].values[:n_zoom], label="Baseline", lw=1, alpha=0.5, ls="--")
ax.set_title(f"Predictions vs reel ({n_zoom} premiers points du test)")
ax.set_ylabel("Energie (Wh)")
ax.legend()
ax.tick_params(axis="x", rotation=30)

ax = axes[0, 1]
ax.scatter(y_te, pred_v2, s=6, alpha=0.4)
lims = [min(y_te.min(), pred_v2.min()), max(y_te.max(), pred_v2.max())]
ax.plot(lims, lims, "r--", label="Prediction parfaite")
ax.set_xlabel("Reel")
ax.set_ylabel("Predit")
ax.set_title("Reel vs predit (V2)")
ax.legend()

ax = axes[1, 0]
ax.hist(residuals, bins=60, edgecolor="black", alpha=0.8)
ax.axvline(0, color="r", ls="--")
ax.axvline(residuals.mean(), color="orange", label=f"Biais moyen = {residuals.mean():.3f}")
ax.set_title("Distribution des residus V2 (predit - reel)")
ax.legend()

ax = axes[1, 1]
ax.plot(time_te, residuals, lw=0.5)
ax.axhline(0, color="r", ls="--")
ax.set_title("Residus V2 au cours du temps")
ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("evaluation_plots_v2.png", dpi=150)
if SHOW_PLOTS:
    plt.show()
plt.close()

importances = pd.Series(model_v2.feature_importances_, index=best_feats)
plt.figure(figsize=(8, 7))
importances.sort_values().tail(20).plot(kind="barh")
plt.title("Top 20 des variables importantes (V2)")
plt.tight_layout()
plt.savefig("feature_importance_v2.png", dpi=150)
if SHOW_PLOTS:
    plt.show()
plt.close()


# =====================================
# 11. Sauvegarde
# =====================================

model_v2.save_model("best_xgboost_model_v2.json")

with open("model_metadata_v2.json", "w") as f:
    json.dump({
        "configuration": best_name,
        "features": best_feats,
        "predicts_delta": best_delta,
        "how_to_predict": (
            "prediction = model.predict(X) + total_all_channels_energy_wh"
            if best_delta else "prediction = model.predict(X)"
        ),
        "objective": best_obj,
        "params": best["params"],
        "n_estimators": int(best["best_iter"] * 1.15),
        "step_minutes": STEP_MIN,
        "test_metrics": {k: float(v) for k, v in metrics_v2.items()},
        "baseline_test_metrics": {k: float(v) for k, v in baseline_test.items()},
        "v1_test_metrics": {k: float(v) for k, v in metrics_v1.items()},
    }, f, indent=2)

print("\nModele, metadonnees et graphiques sauvegardes.")
