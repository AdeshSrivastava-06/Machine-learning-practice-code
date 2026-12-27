# forcing a model to follow common sense rules (monotonic constraints)
# real case: a bank scoring model must never give a better score to a person with lower income.
# an insurance model must never make a safer driver pay more. regulators and customers ask for this.
# a normal model learns from noisy data and can break such rules in small places:
# more income can give a slightly worse score just because of a few unlucky rows.
# a monotonic constraint tells the model "this column may only push the answer in one direction".
# here we use concrete strength. an engineer knows three rules for sure:
# 1. more cement gives stronger concrete
# 2. more water gives weaker concrete
# 3. older concrete is stronger
# we add these rules to a gradient boosting model and compare it with a normal one.
# required file: concrete_data.csv (last column is the strength)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate, train_test_split

CSV_PATH = "concrete_data.csv"

df = pd.read_csv(CSV_PATH)
needed = ["Cement", "Water", "Age", "Strength"]
missing_cols = [c for c in needed if c not in df.columns]
if missing_cols:
    raise SystemExit(f"Columns not found in {CSV_PATH}: {missing_cols}")

y = df["Strength"]
X = df.drop(columns="Strength")
print("Mixes:", len(df), " Features:", list(X.columns))

# +1 means the answer can only go up with this column, -1 only down, 0 means no rule
# we only add the rules we are sure about
rules = {"Cement": 1, "Water": -1, "Age": 1}
constraint_list = [rules.get(col, 0) for col in X.columns]
print("Rules:", rules)
print()

def make_model(constrained):
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, random_state=0,
        monotonic_cst=constraint_list if constrained else None)

# step 1: do the rules make the model worse on all the data?
cv = KFold(n_splits=5, shuffle=True, random_state=42)
print(f"{'Model':26s} {'R2':>7s} {'RMSE (MPa)':>11s}")
for name, constrained in [("Normal model", False), ("Model with rules", True)]:
    result = cross_validate(make_model(constrained), X, y, cv=cv, scoring=("r2", "neg_root_mean_squared_error"))
    print(f"{name:26s} {result['test_r2'].mean():7.3f} {-result['test_neg_root_mean_squared_error'].mean():11.2f}")

# step 2: how often does the model break a rule?
# we take some mixes, change one column step by step, keep the rest the same,
# and check if the prediction ever moves in the wrong direction
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
models = {"Normal model": make_model(False).fit(X_train, y_train),
          "Model with rules": make_model(True).fit(X_train, y_train)}
rows = X_test.sample(150, random_state=0)

def sweep(model, row, column, steps=25):
    # prediction for one mix while the column goes from its low to its high value
    low, high = X[column].quantile(0.05), X[column].quantile(0.95)
    grid = np.linspace(low, high, steps)
    copies = pd.DataFrame([row] * steps)
    copies[column] = grid
    return grid, model.predict(copies)

print()
print("How often the rule is broken (150 mixes, a drop of more than 0.5 MPa in the wrong direction)")
print(f"{'Model':20s}" + "".join(f"{col:>10s}" for col in rules))
broken_share = {}
typical_drop = {}
for name, model in models.items():
    shares, drops = [], []
    for column, direction in rules.items():
        worst_list = []
        for _, row in rows.iterrows():
            _, pred = sweep(model, row, column)
            worst_list.append((np.diff(pred) * -direction).max())   # biggest move in the wrong direction
        worst_list = np.array(worst_list)
        shares.append(np.mean(worst_list > 0.5))
        broken = worst_list[worst_list > 0.5]
        drops.append(np.median(broken) if len(broken) else 0.0)
    broken_share[name] = shares
    typical_drop[name] = drops
    print(f"{name:20s}" + "".join(f"{s * 100:9.0f}%" for s in shares))
print(f"{'Typical size of drop':20s}" + "".join(f"{d:6.1f} MPa" for d in typical_drop["Normal model"]) + "   (normal model)")

# step 3: small data. rules help most when there are few rows and a lot of noise
# train on only 80 random mixes, many times, and test on all the other mixes
scores = {"Normal model": [], "Model with rules": []}
for seed in range(20):
    train = X.sample(80, random_state=seed).index
    test = X.index.difference(train)
    for name, constrained in [("Normal model", False), ("Model with rules", True)]:
        model = make_model(constrained).fit(X.loc[train], y.loc[train])
        scores[name].append(model.score(X.loc[test], y.loc[test]))

print()
print("Only 80 training mixes, average R2 over 20 tries")
for name, values in scores.items():
    print(f"{name:26s} {np.mean(values):.3f}")

# draw one mix: prediction while water goes up, for both models
example = rows.iloc[0]
plt.figure(figsize=(6, 4))
for name, model in models.items():
    grid, pred = sweep(model, example, "Water")
    plt.plot(grid, pred, label=name)
plt.xlabel("Water")
plt.ylabel("Predicted strength")
plt.title("One concrete mix, only the water amount is changed")
plt.legend()
plt.tight_layout()
plt.show()

# summary
normal_broken = np.mean(broken_share["Normal model"]) * 100
print()
print("Summary:")
print(f"The normal model broke a rule for {normal_broken:.0f} percent of the checks on average. The model with rules broke none.")
print("The drops are small steps of about 1 MPa, not huge mistakes, but they are exactly the kind of")
print("odd behaviour that makes people lose trust in a model.")
print(f"On all the data the scores are close, and with only 80 mixes the model with rules scored "
      f"{np.mean(scores['Model with rules']):.3f} against {np.mean(scores['Normal model']):.3f}.")
print("The rules do not need to make the model more accurate. Their main job is to make it follow logic")
print("that people can trust and explain, and sometimes they also help when the data is small or noisy.")
print("A rule should be added only when it is really true. A wrong rule will force the model to make mistakes.")
