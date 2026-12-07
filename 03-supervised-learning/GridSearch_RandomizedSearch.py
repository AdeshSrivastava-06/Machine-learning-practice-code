# Hyperparameter search: GridSearchCV versus RandomizedSearchCV.
# Goal: find good settings for a Random Forest on the Breast Cancer dataset and
# compare the two search methods on cost and quality.
#   GridSearchCV      : tries every combination of the listed values
#   RandomizedSearchCV: tries a fixed number of random combinations
# The number of grid combinations grows fast with every new parameter, while
# the random search always costs the same number of tries.
# The search runs only on the training data. The test set is used once at the
# end, to check the chosen settings.

import time
import numpy as np
from scipy.stats import randint
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print("Training rows:", len(X_train), " Test rows:", len(X_test))
print()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
forest = RandomForestClassifier(random_state=42)

# Grid: every combination of these values is tried
param_grid = {
    "n_estimators": [20, 50, 100],
    "max_depth": [2, 3, 5, None],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2", None],
}
n_grid = int(np.prod([len(v) for v in param_grid.values()]))

# Random search: numbers are drawn from a range, lists are sampled
param_random = {
    "n_estimators": randint(20, 150),
    "max_depth": [2, 3, 5, None],
    "min_samples_leaf": randint(1, 8),
    "max_features": ["sqrt", "log2", None],
}
N_ITER = 15

searches = {
    "GridSearchCV": GridSearchCV(forest, param_grid, cv=cv),
    "RandomizedSearchCV": RandomizedSearchCV(forest, param_random, n_iter=N_ITER, cv=cv, random_state=42),
}
candidates = {"GridSearchCV": n_grid, "RandomizedSearchCV": N_ITER}

print(f"{'Method':20s} {'Combinations':>13s} {'Fits':>6s} {'Time (s)':>9s} {'Best CV':>8s} {'Test acc.':>10s}")
summary = {}
for name, search in searches.items():
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start
    test_score = search.score(X_test, y_test)
    summary[name] = (elapsed, search.best_score_, test_score, search)
    print(f"{name:20s} {candidates[name]:13d} {candidates[name] * 5:6d} {elapsed:9.1f} "
          f"{search.best_score_:8.4f} {test_score:10.4f}")

print()
for name, (_, _, _, search) in summary.items():
    print(f"Best settings from {name}:")
    print(" ", search.best_params_)

# How much the best candidates differ from each other
print()
print("Spread of the best candidates (mean CV score and its standard deviation across folds)")
for name, (_, _, _, search) in summary.items():
    best = search.best_index_
    print(f"{name:20s} {search.cv_results_['mean_test_score'][best]:.4f} "
          f"+/- {search.cv_results_['std_test_score'][best]:.4f}")

# Summary
grid_time, grid_cv, grid_test, _ = summary["GridSearchCV"]
rand_time, rand_cv, rand_test, rand_search = summary["RandomizedSearchCV"]
print()
print("Summary:")
print(f"The grid search tried {n_grid} combinations and the random search tried {N_ITER}, "
      f"so the random search took {rand_time:.1f} s instead of {grid_time:.1f} s.")
print(f"Best CV score: grid {grid_cv:.3f}, random {rand_cv:.3f}. Test accuracy: grid {grid_test:.3f}, random {rand_test:.3f}.")
if abs(grid_cv - rand_cv) <= rand_search.cv_results_["std_test_score"][rand_search.best_index_]:
    print("The difference is smaller than the fold to fold variation, so the two methods are")
    print("equally good here, and the random search reached this with far fewer tries.")
print("Random search is the better choice when there are many parameters or continuous")
print("ranges, because the cost does not grow with the size of the search space.")
print("The best CV score is slightly optimistic, because it was used to pick the settings.")
