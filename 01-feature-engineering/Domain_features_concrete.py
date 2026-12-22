# feature engineering with domain knowledge: predicting concrete strength
# real case: a civil engineer wants to know how strong a concrete mix will be
# before pouring it, because testing a real block takes 28 days.
# the data has the amount of each ingredient and the age of the concrete.
# engineers already know two things about concrete:
# 1. strength depends on the water to cement ratio (Abrams' law, less water per cement is stronger)
# 2. strength grows quickly in the first days and then slowly, so it follows the log of the age
# we turn this knowledge into new columns and check if the models get better.
# required file: concrete_data.csv (last column is the strength)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate

CSV_PATH = "concrete_data.csv"

df = pd.read_csv(CSV_PATH)
needed = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Age", "Strength"]
missing_cols = [c for c in needed if c not in df.columns]
if missing_cols:
    raise SystemExit(f"Columns not found in {CSV_PATH}: {missing_cols}")

y = df["Strength"]
raw = df.drop(columns="Strength")
print("Mixes:", len(df), " Raw features:", list(raw.columns))
print()

# new columns made from domain knowledge
new = pd.DataFrame(index=df.index)
new["water_cement_ratio"] = df["Water"] / df["Cement"]
# cement, slag and fly ash all work as glue, so we add them together
binder = df["Cement"] + df["Blast Furnace Slag"] + df["Fly Ash"]
new["water_binder_ratio"] = df["Water"] / binder
new["log_age"] = np.log(df["Age"])

# how strongly each column is related to the strength
print("Correlation with strength")
corr = pd.concat([raw, new], axis=1).corrwith(y).sort_values(key=abs, ascending=False)
for name, value in corr.items():
    tag = "  (new)" if name in new.columns else ""
    print(f"{name:22s} {value:6.2f}{tag}")

# the data is not in random order, so the folds must be shuffled
cv = KFold(n_splits=5, shuffle=True, random_state=42)

feature_sets = {
    "Raw features only": raw,
    "Raw + log age": pd.concat([raw, new[["log_age"]]], axis=1),
    "Raw + water ratios": pd.concat([raw, new[["water_cement_ratio", "water_binder_ratio"]]], axis=1),
    "Raw + all new features": pd.concat([raw, new], axis=1),
}
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

print()
print(f"{'Features':26s} {'Linear R2':>10s} {'Linear RMSE':>12s} {'Forest R2':>10s} {'Forest RMSE':>12s}")
scores = {}
for set_name, features in feature_sets.items():
    row = []
    for model in models.values():
        result = cross_validate(model, features, y, cv=cv, scoring=("r2", "neg_root_mean_squared_error"))
        row += [result["test_r2"].mean(), -result["test_neg_root_mean_squared_error"].mean()]
    scores[set_name] = row
    print(f"{set_name:26s} {row[0]:10.3f} {row[1]:12.2f} {row[2]:10.3f} {row[3]:12.2f}")

base, best = scores["Raw features only"], scores["Raw + all new features"]
gain_age = scores["Raw + log age"][0] - base[0]
gain_ratio = scores["Raw + water ratios"][0] - base[0]
print()
print("Summary:")
print(f"For Linear Regression, the new features raised R2 from {base[0]:.3f} to {best[0]:.3f}, and the error")
print(f"(RMSE, in MPa) fell from {base[1]:.1f} to {best[1]:.1f}.")
print(f"Almost all of this came from log age ({gain_age:+.3f} R2). The water ratios added only {gain_ratio:+.3f} on their own,")
print("even though water_binder_ratio has the strongest correlation of all columns.")
print("A linear model can already use Water and Cement as separate columns, but it cannot bend a line,")
print("and strength grows with the log of the age, not in a straight line.")
print(f"For Random Forest, R2 went from {base[2]:.3f} to {best[2]:.3f}. A forest can find curves and")
print("interactions by itself, so it gains very little from hand made features.")
print("Feature engineering helps most when the model is simple and the knowledge about the data is strong.")
