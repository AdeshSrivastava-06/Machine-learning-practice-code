# data leakage demo
# leakage means information from the test data sneaks into the training step.
# because of this the score looks better than it really is.
# here the leak is feature selection (and scaling) done BEFORE cross validation.
# data: digits dataset, only digit 3 and digit 8 (357 images, 64 pixel features)

import warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# selectkbest gives warnings for pixels that never change, we do not need them
warnings.filterwarnings("ignore")

# load the data and keep only digit 3 and digit 8
X, y = load_digits(return_X_y=True)
keep = (y == 3) | (y == 8)
X, y = X[keep], y[keep]
print("Images:", X.shape[0], " Pixel features:", X.shape[1])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def leaky_score(X, y):
    # wrong way: scale and pick the best 10 pixels using ALL the rows
    # the test rows already helped to choose the pixels
    X_new = SelectKBest(f_classif, k=10).fit_transform(StandardScaler().fit_transform(X), y)
    return cross_val_score(LogisticRegression(max_iter=2000), X_new, y, cv=cv).mean()

def clean_score(X, y):
    # right way: everything is inside a pipeline
    # so scaling and pixel selection only see the training part of each fold
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression(max_iter=2000))
    return cross_val_score(pipe, X, y, cv=cv).mean()

# experiment 1: real labels, all rows
real_leaky, real_clean = leaky_score(X, y), clean_score(X, y)

# experiment 2: labels are shuffled, so there is NOTHING real to learn
# the honest accuracy should be about 0.5 (just guessing)
# we use only 60 rows because leakage is bigger when data is small
# repeat 20 times with different rows and take the average
leaky_list, clean_list = [], []
for seed in range(20):
    rng = np.random.RandomState(seed)
    rows = rng.choice(len(y), 60, replace=False)
    shuffled_y = rng.permutation(y[rows])
    leaky_list.append(leaky_score(X[rows], shuffled_y))
    clean_list.append(clean_score(X[rows], shuffled_y))

print()
print(f"{'Experiment':36s} {'Leaky way':>10s} {'Clean way':>10s}")
print(f"{'1. real labels, all rows':36s} {real_leaky:10.3f} {real_clean:10.3f}")
print(f"{'2. shuffled labels, 60 rows':36s} {np.mean(leaky_list):10.3f} {np.mean(clean_list):10.3f}")

print()
print("Summary:")
print(f"With real labels the leak changes the score only a little ({real_leaky:.3f} against {real_clean:.3f}),")
print("because this problem is easy and the data is not small.")
print(f"With shuffled labels the leaky score is {np.mean(leaky_list):.3f}, but there is nothing to learn,")
print(f"so the honest score should be about 0.5, and the clean way gives {np.mean(clean_list):.3f}.")
print("The leaky way found a fake pattern by choosing pixels that happen to fit the test rows.")
print("Rule: anything that learns from the data (scaler, imputer, encoder, feature selection)")
print("must be fitted only on the training part, so keep it inside a pipeline.")
