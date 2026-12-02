# Cramer's V: correlation between categorical columns.
# Pearson correlation only works for numbers. For two categorical columns,
# Cramer's V measures the strength of their association on a scale from 0
# (no association) to 1 (perfect association).
# It is based on the chi-square statistic of the contingency table, but it is
# scaled by the sample size and table shape, so it can be compared across pairs.
# Unlike a chi-square test, which only says whether an association exists, V
# says how strong it is. A bias correction is used, because plain V is too
# high for small samples and for tables with many categories.
# Required file: titanic.csv with the standard Kaggle columns.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

CSV_PATH = "titanic.csv"

df = pd.read_csv(CSV_PATH)
needed = ["Survived", "Pclass", "Sex", "Age", "Fare", "Embarked", "SibSp"]
missing_cols = [c for c in needed if c not in df.columns]
if missing_cols:
    raise SystemExit(f"Columns not found in {CSV_PATH}: {missing_cols}")

# Turn every column into categories. Numeric columns are grouped first.
data = pd.DataFrame({
    "Survived": df["Survived"].map({0: "no", 1: "yes"}),
    "Pclass": df["Pclass"].astype(str),
    "Sex": df["Sex"],
    "Embarked": df["Embarked"],
    "AgeGroup": pd.cut(df["Age"], [0, 12, 25, 40, 60, 120],
                       labels=["0-12", "13-25", "26-40", "41-60", "60+"]).astype(object),
    "FareGroup": pd.qcut(df["Fare"], 4, labels=["low", "mid_low", "mid_high", "high"]).astype(object),
    "SibSp": pd.cut(df["SibSp"], [-1, 0, 1, 10], labels=["0", "1", "2+"]).astype(object),
})
print("Columns:", list(data.columns))
print("Rows:", len(data), "(rows with a missing value are skipped for each pair)")
print()

def cramers_v(a, b):
    pair = pd.concat([a, b], axis=1).dropna()
    table = pd.crosstab(pair.iloc[:, 0], pair.iloc[:, 1])
    n = table.to_numpy().sum()
    chi2 = chi2_contingency(table, correction=False)[0]
    rows, cols = table.shape
    # Bias corrected version (Bergsma)
    phi2 = max(0, chi2 / n - (cols - 1) * (rows - 1) / (n - 1))
    rows_corrected = rows - (rows - 1) ** 2 / (n - 1)
    cols_corrected = cols - (cols - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / min(rows_corrected - 1, cols_corrected - 1))

columns = list(data.columns)
matrix = pd.DataFrame(1.0, index=columns, columns=columns)
for i, a in enumerate(columns):
    for b in columns[i + 1:]:
        matrix.loc[a, b] = matrix.loc[b, a] = cramers_v(data[a], data[b])

print("Cramer's V matrix")
print(matrix.round(2).to_string())

def strength(v):
    # Rough rule of thumb, which is meant for tables where one column has two
    # categories. For bigger tables the same value of V means a stronger link.
    if v < 0.1:
        return "negligible"
    if v < 0.3:
        return "weak"
    if v < 0.5:
        return "moderate"
    return "strong"

pairs = [(a, b, matrix.loc[a, b]) for i, a in enumerate(columns) for b in columns[i + 1:]]
pairs.sort(key=lambda item: -item[2])

print()
print("Strongest pairs")
for a, b, v in pairs[:5]:
    print(f"{a} and {b}: {v:.2f} ({strength(v)})")

print()
print("Association of each column with Survived")
with_survived = matrix["Survived"].drop("Survived").sort_values(ascending=False)
for col, v in with_survived.items():
    print(f"{col:10s} {v:.2f} ({strength(v)})")

# Heatmap of the matrix
fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(matrix.to_numpy(), cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(columns)))
ax.set_yticks(range(len(columns)))
ax.set_xticklabels(columns, rotation=45, ha="right")
ax.set_yticklabels(columns)
for i in range(len(columns)):
    for j in range(len(columns)):
        ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if matrix.iloc[i, j] > 0.6 else "black", fontsize=8)
fig.colorbar(image)
ax.set_title("Cramer's V between categorical columns")
plt.tight_layout()
plt.show()

# Summary
top = with_survived.index[0]
feature_pairs = [p for p in pairs if "Survived" not in p[:2]]
print()
print("Summary:")
print(f"{top} has the strongest association with Survived (V = {with_survived.iloc[0]:.2f}).")
print(f"Among the other columns, the strongest pair is {feature_pairs[0][0]} and {feature_pairs[0][1]} "
      f"(V = {feature_pairs[0][2]:.2f}).")
print("Two columns that are strongly linked to each other carry overlapping information,")
print("which matters when choosing features for a model.")
print("V is symmetric, so it shows how strong a link is but not which column influences the other.")
