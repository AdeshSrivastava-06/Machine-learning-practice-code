# stability selection
# feature selection can change a lot when the data changes a little
# for example in gene studies one lab finds some genes and another lab finds different genes
# so we should not trust the list from just one run
# the idea is to run the selection many times on random halves of the data
# then count how many times each feature was chosen
# features that are chosen almost every time are stable
# we use the breast cancer data and many of its features are almost the same
# the selection is done by logistic regression with l1 penalty
# l1 penalty makes the weight of useless features exactly zero

import warnings
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# this just hides some extra warnings
warnings.filterwarnings("ignore")

# load the data
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
names = list(X.columns)

# keep some data aside and use it only at the end for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
print("Tumours for selection:", len(X_train), " Features:", len(names))

RUNS = 100

def pick_features(seed):
    # take a random half of the training rows
    rows, _ = train_test_split(X_train.index, train_size=0.5, stratify=y_train, random_state=seed)
    scaled = StandardScaler().fit_transform(X_train.loc[rows])
    # the features with non zero weight are the chosen ones
    model = LogisticRegression(penalty="l1", solver="liblinear", C=0.1).fit(scaled, y_train.loc[rows])
    return set(np.where(model.coef_[0] != 0)[0])

# step 1 repeat the selection 100 times
all_runs = [pick_features(seed) for seed in range(RUNS)]

# count how many times each feature was chosen
counts = np.zeros(len(names))
for chosen in all_runs:
    for i in chosen:
        counts[i] += 1
frequency = pd.Series(counts / RUNS, index=names).sort_values(ascending=False)
print(f"Average number of features chosen in one run: {np.mean([len(s) for s in all_runs]):.1f}")

# step 2 see how often each feature was chosen
print()
print("How often each feature was chosen (out of 100 runs)")
for name, value in frequency.head(14).items():
    label = "stable" if value >= 0.8 else ("sometimes" if value >= 0.3 else "rare")
    print(f"{name:24s} {value * 100:5.0f}%  {label}")

# step 3 these three features all measure the size of the tumour
# so they are almost copies of each other
group = ["worst radius", "worst perimeter", "worst area"]
print()
print("Three features that measure almost the same thing (tumour size)")
print("Correlation between them:", X[group].corr().values[np.triu_indices(3, 1)].round(3))
for name in group:
    print(f"{name:20s} chosen in {frequency[name] * 100:3.0f}% of runs")

# check how many runs chose at least one of the three
at_least_one = np.mean([any(names.index(n) in chosen for n in group) for chosen in all_runs])
print(f"At least one of the three was chosen in {at_least_one * 100:.0f}% of runs, but which one changes from run to run.")

# step 4 see how much two runs agree with each other
# overlap is the common features divided by all features of both runs
overlap = [len(a & b) / len(a | b) for a, b in combinations(all_runs, 2) if len(a | b) > 0]
print()
print(f"Average overlap between two runs: {np.mean(overlap) * 100:.0f}% (100% would mean the same list every time)")

# step 5 check if the stable list works well on the test data
def test_accuracy(feature_ids):
    cols = [names[i] for i in feature_ids]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(X_train[cols], y_train).score(X_test[cols], y_test)

# stable means chosen in at least 80 percent of the runs
stable_ids = [names.index(n) for n in frequency.index if frequency[n] >= 0.8]
single_scores = [test_accuracy(sorted(chosen)) for chosen in all_runs if len(chosen) > 0]
print()
print(f"{'Feature list':40s} {'Features':>8s} {'Test accuracy':>14s}")
print(f"{'All 30 features':40s} {len(names):8d} {test_accuracy(range(len(names))):14.3f}")
print(f"{'Stable features (chosen in 80%+ runs)':40s} {len(stable_ids):8d} {test_accuracy(stable_ids):14.3f}")
print(f"{'One single run (average of 100 runs)':40s} {np.mean([len(s) for s in all_runs]):8.1f} {np.mean(single_scores):14.3f}")
print(f"{'One single run (worst and best run)':40s} {'':>8s} {np.min(single_scores):7.3f} to {np.max(single_scores):.3f}")

# summary of what we found
print()
print("Summary:")
print(f"{len(stable_ids)} features were chosen in at least 80 percent of the runs: "
      f"{', '.join(frequency.index[:len(stable_ids)])}.")
print(f"Two single runs agree only {np.mean(overlap) * 100:.0f}% on average, so a list from one run is partly luck.")
print("The size features (radius, perimeter, area) are almost copies of each other. The picker chose worst radius")
print("most of the time, sometimes switched to worst perimeter, and almost never took worst area.")
print("They carry the same information, so it is the group that matters, not one name.")
print(f"On new tumours the stable list reached {test_accuracy(stable_ids):.3f}, "
      f"and all {len(names)} features reached {test_accuracy(range(len(names))):.3f}, a small loss for 4 features instead of 30.")
print("The gain is not a higher score, but a list that can be repeated and explained to someone else.")
print("In real studies, a feature that is chosen only once in a while should not be reported as a discovery.")
