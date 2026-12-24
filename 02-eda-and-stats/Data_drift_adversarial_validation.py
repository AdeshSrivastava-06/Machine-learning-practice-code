# data drift detection with adversarial validation
# real case: a bank trains a fraud model on last year's transactions.
# after launch the model gets worse, because the new transactions look different from the old ones.
# this is called data drift, and it is one of the most common reasons why models fail in real life.
# trick: mix the old rows and the new rows, and train a classifier to guess "old or new".
# if both parts come from the same data, the classifier can only guess, so its score is about 0.5.
# if the data drifted, the classifier can tell them apart, so its score goes near 1.0,
# and its feature importance shows which columns changed.
# data: wine dataset (178 wines, 13 chemical features).
# this file is sorted by wine type, so the last rows are mostly a different type of wine.
# splitting it by order is an extreme example of new data that looks different from old data.

import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

X, y = load_wine(return_X_y=True, as_frame=True)
n = len(X)
cut = int(0.7 * n)
print("Wines:", n, " Features:", X.shape[1])

def drift_check(old, new):
    # label every old row 0 and every new row 1, and see if a model can tell them apart
    both = pd.concat([old, new])
    which = np.r_[np.zeros(len(old)), np.ones(len(new))]
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0)
    # cross validation is used, so the model is scored on rows it has not seen
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    chance = cross_val_predict(forest, both, which, cv=cv, method="predict_proba")[:, 1]
    score = roc_auc_score(which, chance)
    # which columns helped the model to separate old from new
    importance = pd.Series(forest.fit(both, which).feature_importances_, index=both.columns)
    return score, importance.sort_values(ascending=False)

# split 1: rows are shuffled first, so old and new come from the same data
shuffled = X.sample(frac=1, random_state=0)
old_random, new_random = shuffled.iloc[:cut], shuffled.iloc[cut:]
score_random, _ = drift_check(old_random, new_random)

# split 2: rows are kept in the file order, so the new part is a different group
old_ordered, new_ordered = X.iloc[:cut], X.iloc[cut:]
score_ordered, importance = drift_check(old_ordered, new_ordered)

print()
print(f"{'Split':30s} {'Drift score (AUC)':>18s}  Meaning")
print(f"{'Shuffled rows':30s} {score_random:18.3f}  about 0.5, no drift")
print(f"{'Rows in file order':30s} {score_ordered:18.3f}  near 1.0, big drift")

print()
print("Columns that changed the most (file order split)")
for name, value in importance.head(4).items():
    print(f"{name:22s} importance {value:.3f}")

# what does the drift do to a real model?
# we train a wine type classifier on the old rows and test it on the new rows
def wine_type_accuracy(old, new, old_y, new_y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return model.fit(old, old_y).score(new, new_y)

acc_random = wine_type_accuracy(old_random, new_random, y.loc[old_random.index], y.loc[new_random.index])
acc_ordered = wine_type_accuracy(old_ordered, new_ordered, y.iloc[:cut], y.iloc[cut:])

print()
print("Wine types in the old part:", y.iloc[:cut].value_counts().sort_index().to_dict())
print("Wine types in the new part:", y.iloc[cut:].value_counts().sort_index().to_dict())
print()
print(f"{'Split':30s} {'Accuracy on the new part':>25s}")
print(f"{'Shuffled rows':30s} {acc_random:25.3f}")
print(f"{'Rows in file order':30s} {acc_ordered:25.3f}")

print()
print("Summary:")
print(f"With shuffled rows the drift score is {score_random:.2f}, so the old and new parts look the same.")
print(f"In file order the score is {score_ordered:.2f}, so a model can easily tell old from new.")
print(f"The same wine classifier gets {acc_random * 100:.0f} percent on the shuffled new part,")
print(f"but only {acc_ordered * 100:.0f} percent on the new part in file order, because it never saw wine type 2.")
print("This is an extreme case made on purpose. Real drift is usually smaller,")
print("but the check works in the same way: a score far above 0.5 is a warning.")
print("Teams can run this check on fresh data from time to time, and the top columns show where to look.")
