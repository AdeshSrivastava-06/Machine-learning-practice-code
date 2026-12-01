# Quantile transformation on the Breast Cancer dataset.
# Goal: reshape a skewed feature so that its values follow a uniform or a normal
# distribution, using only the ranks of the values.
# The transformer learns the quantiles of each feature in the training data and
# maps every value to its position among those quantiles.
# Compared with standard scaling, which only shifts and rescales and keeps the
# shape of the distribution, a quantile transform changes the shape itself.

# Part 1: skewness of some features before and after the transform
# Part 2: what happens to values outside the range seen in training
# Part 3: effect on three models, scored with 5-fold cross validation

import warnings
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
print("Dataset:", X.shape[0], "rows,", X.shape[1], "features")
print()

def quantile(output):
    return QuantileTransformer(n_quantiles=200, output_distribution=output, random_state=42)

# Part 1: skewness before and after 
features = ["mean area", "area error", "concavity error", "mean radius", "mean texture"]
uniform = pd.DataFrame(quantile("uniform").fit_transform(X[features]), columns=features)
normal = pd.DataFrame(quantile("normal").fit_transform(X[features]), columns=features)

print("Part 1: skewness (0 means symmetric)")
print(f"{'Feature':18s} {'Original':>9s} {'Uniform':>9s} {'Normal':>9s}")
for col in features:
    print(f"{col:18s} {skew(X[col]):9.2f} {skew(uniform[col]):9.2f} {skew(normal[col]):9.2f}")
print()
print("Value range of 'area error' before and after the normal transform")
print(f"Before: {X['area error'].min():.1f} to {X['area error'].max():.1f}")
print(f"After:  {normal['area error'].min():.2f} to {normal['area error'].max():.2f}")

#  Part 2: values outside the training range
print()
print("Part 2: new values outside the training range ('mean area')")
transformer = quantile("normal").fit(X[["mean area"]])
low, high = X["mean area"].min(), X["mean area"].max()
new_values = pd.DataFrame({"mean area": [low - 200, X["mean area"].median(), high + 5000]})
result = transformer.transform(new_values)
print(f"{'Input':>10s} {'Output':>8s}")
for value, out in zip(new_values["mean area"], result.ravel()):
    print(f"{value:10.1f} {out:8.2f}")
print("Values beyond the smallest and largest training value are clipped.")

# Part 3: effect on models 
warnings.filterwarnings("ignore")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "KNN": KNeighborsClassifier(),
    "SVM (RBF)": SVC(),
}
scalers = {
    "StandardScaler": StandardScaler(),
    "Quantile (uniform)": quantile("uniform"),
    "Quantile (normal)": quantile("normal"),
}

print()
print("Part 3: cross validation accuracy")
print(f"{'Model':22s}" + "".join(f"{name:>20s}" for name in scalers))
table = {}
for model_name, model in models.items():
    row = []
    for scaler in scalers.values():
        row.append(cross_val_score(make_pipeline(scaler, model), X, y, cv=cv).mean())
    table[model_name] = row
    print(f"{model_name:22s}" + "".join(f"{v:20.4f}" for v in row))

# Summary
gains = {m: max(r[1:]) - r[0] for m, r in table.items()}
best_model = max(gains, key=gains.get)
print()
print("Summary:")
still_skewed = [c for c in features if abs(skew(normal[c])) > 0.5]
print("The quantile transform removed most of the skew, even for features with long tails.")
for col in still_skewed:
    ties = int((X[col] == X[col].min()).sum())
    print(f"{col} is still skewed ({skew(normal[col]):.2f}). {ties} values are equal to its minimum,")
    print("and repeated values cannot be spread apart by a rank based transform.")
print(f"The largest change in accuracy compared with StandardScaler was for {best_model} "
      f"({gains[best_model]:+.3f}).")
if max(abs(g) for g in gains.values()) < 0.01:
    print("The differences are small, so on this dataset the choice of scaler matters little.")
print("The transform ignores the exact distances between values, so it reduces the")
print("effect of outliers, but it also removes information about how far apart values are.")
