# Nested cross validation: an honest score when tuning hyperparameters.
# Problem: if the same cross validation is used to pick the best settings and
# to report the score, the reported score is too optimistic, because the
# settings were chosen to look good on exactly those folds.
# Nested cross validation fixes this with two loops:
#   Inner loop: GridSearchCV picks the best settings using only the training folds
#   Outer loop: the chosen model is scored on a fold that the search never saw
# Data: Breast Cancer dataset. Only 100 patients are used for tuning and
# scoring, because the optimism is largest on small data. The remaining
# patients are never touched, and give the real accuracy of the tuned model.
# The experiment is repeated 10 times with different random subsets.

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
print("Dataset:", X.shape[0], "rows. Each repeat uses 100 rows for tuning and the rest as a true test.")
print()

pipe = make_pipeline(StandardScaler(), SVC())
param_grid = {
    "svc__C": [0.01, 0.1, 1, 10, 100, 1000],
    "svc__gamma": [0.0001, 0.001, 0.01, 0.1, 1, 10],
}

print(f"{'Repeat':>6s} {'Non-nested CV':>14s} {'Nested CV':>10s} {'True accuracy':>14s}")
non_nested, nested, true_scores = [], [], []
for repeat in range(10):
    X_small, X_rest, y_small, y_rest = train_test_split(
        X, y, train_size=100, stratify=y, random_state=repeat)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat + 100)

    # Non-nested: the best score of the search is reported directly
    search = GridSearchCV(pipe, param_grid, cv=inner).fit(X_small, y_small)
    non_nested.append(search.best_score_)

    # Nested: the whole search is repeated inside every outer fold
    nested.append(cross_val_score(GridSearchCV(pipe, param_grid, cv=inner), X_small, y_small, cv=outer).mean())

    # True accuracy of the tuned model on rows it never saw
    true_scores.append(search.score(X_rest, y_rest))
    print(f"{repeat + 1:6d} {non_nested[-1]:14.4f} {nested[-1]:10.4f} {true_scores[-1]:14.4f}")

print()
print(f"{'Average':>6s} {np.mean(non_nested):14.4f} {np.mean(nested):10.4f} {np.mean(true_scores):14.4f}")

# Summary
optimism_plain = np.mean(non_nested) - np.mean(true_scores)
optimism_nested = np.mean(nested) - np.mean(true_scores)
print()
print("Summary:")
print(f"The non-nested score was {optimism_plain:+.3f} away from the true accuracy, and the nested score {optimism_nested:+.3f}.")
if abs(optimism_nested) < abs(optimism_plain):
    print("The nested score is closer to the truth, so it is the more honest estimate.")
else:
    print("On this data the nested score was not closer to the truth, so the effect is small here.")
print("The gap is only a few points on this easy dataset. It grows when the data is small,")
print("the search space is large, or the problem is hard.")
print("Nested cross validation costs much more time, because the whole search is repeated")
print("in every outer fold. It is used to estimate performance, and then a final search")
print("on all the data gives the model that is actually used.")
