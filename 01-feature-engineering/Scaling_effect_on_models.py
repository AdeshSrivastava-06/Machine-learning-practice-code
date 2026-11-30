# Effect of feature scaling on different machine learning models.
# Goal: show which models need scaled features and which do not.
# Data: Wine dataset. Its features have very different ranges, for example
# proline is in the hundreds while hue is around 1.
# Models that use distances or gradients (KNN, SVM, Logistic Regression) are
# expected to be sensitive to the scale. Tree based models and Naive Bayes
# are expected to be almost unaffected.
# Every combination is scored with 5-fold cross validation, and the scaler is
# fitted only on the training part of each fold.

import warnings
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

X, y = load_wine(return_X_y=True, as_frame=True)
print("Dataset:", X.shape[0], "rows,", X.shape[1], "features, 3 classes")
print()

# The range of the features shows why scaling matters
ranges = pd.DataFrame({"min": X.min(), "max": X.max(), "std": X.std()}).round(2)
ranges = ranges.sort_values("std", ascending=False)
print("Features with the largest and smallest spread")
print(pd.concat([ranges.head(3), ranges.tail(3)]).to_string())
print()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "KNN": KNeighborsClassifier(),
    "SVM (RBF)": SVC(),
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gaussian Naive Bayes": GaussianNB(),
}
scalers = {
    "No scaling": "passthrough",
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
}

print(f"{'Model':22s}" + "".join(f"{name:>16s}" for name in scalers) + f"{'Gain':>10s}")
gains = {}
for model_name, model in models.items():
    scores = [cross_val_score(make_pipeline(scaler, model), X, y, cv=cv).mean()
              for scaler in scalers.values()]
    gains[model_name] = max(scores[1:]) - scores[0]
    print(f"{model_name:22s}" + "".join(f"{s:16.4f}" for s in scores) + f"{gains[model_name]:+10.3f}")

# Summary
sensitive = [m for m, g in gains.items() if g > 0.05]
unaffected = [m for m, g in gains.items() if abs(g) <= 0.02]
print()
print("Summary:")
print("Models helped a lot by scaling:", ", ".join(sensitive) if sensitive else "none")
print("Models almost unaffected by scaling:", ", ".join(unaffected) if unaffected else "none")
print("Distance based models treat a large range as more important, so a feature like")
print("proline dominates the others when the data is not scaled.")
print("Tree models only compare values within one feature, so the scale does not matter.")
print("Scaling should be done inside a pipeline, so that it is fitted on training data only.")
