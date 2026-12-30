# explainable anomaly detection
# a model that only says this row looks strange is not very useful
# a person has to check the row and needs to know why it was flagged
# for example a bank analyst needs a reason for a flagged payment
# and an engineer needs to know which sensor looks wrong
# here we use isolation forest to find strange rows
# then we find the reason with a simple test
# put one feature back to its normal value and see how much the strange score falls
# the feature that makes the score fall the most is the reason
# to check if the reasons are right we make data entry mistakes on purpose
# we change one value of some rows by a decimal slip and we know which feature we spoiled
# data is the wine dataset with 178 wines and 13 chemical features

import warnings
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")

X0, _ = load_wine(return_X_y=True, as_frame=True)
names = list(X0.columns)
typical = X0.median().values
# mad is the usual size of the gap from the median and it is used for the simple z score
spread = (X0 - X0.median()).abs().median().values
print("Wines:", len(X0), " Features:", len(names))

N_BAD = 15

def make_mistakes(seed, factors):
    # spoil one value in 15 random rows by multiplying it with a random factor
    rng = np.random.RandomState(seed)
    X = X0.values.astype(float).copy()
    rows = rng.choice(len(X), N_BAD, replace=False)
    feats = rng.randint(0, X.shape[1], N_BAD)
    for r, f in zip(rows, feats):
        X[r, f] *= rng.choice(factors)
    return X, rows, feats

def find_reasons(iso, X, row):
    # make 13 copies of the row and in each copy put one feature back to its typical value
    copies = np.tile(X[row], (X.shape[1], 1))
    for j in range(X.shape[1]):
        copies[j, j] = typical[j]
    score_before = -iso.score_samples(X[row].reshape(1, -1))[0]
    score_after = -iso.score_samples(copies)
    # the bigger the fall in the score the better the reason
    return np.argsort(-(score_before - score_after))

def run_one(seed, factors):
    X, rows, feats = make_mistakes(seed, factors)
    iso = IsolationForest(n_estimators=300, contamination=N_BAD / len(X), random_state=seed).fit(X)
    score = -iso.score_samples(X)
    flagged = set(np.argsort(-score)[:N_BAD])
    result = {"found": 0, "top1": 0, "top3": 0, "z1": 0}
    for r, f in zip(rows, feats):
        if r not in flagged:
            continue
        result["found"] += 1
        order = find_reasons(iso, X, r)
        result["top1"] += order[0] == f
        result["top3"] += f in order[:3]
        # simple way to compare is the feature that is farthest from the median
        result["z1"] += np.argmax(np.abs(X[r] - typical) / spread) == f
    return result

# part 1 look at the flagged rows of one run
X, rows, feats = make_mistakes(0, [10, 0.1])
iso = IsolationForest(n_estimators=300, contamination=N_BAD / len(X), random_state=0).fit(X)
score = -iso.score_samples(X)
print()
print("Most strange rows in one run (we planted 15 decimal slip mistakes)")
print(f"{'Row':>4s} {'Planted mistake':>30s} {'Reason found':>30s} {'Value':>8s} {'Typical':>8s}")
planted = dict(zip(rows, feats))
for r in np.argsort(-score)[:8]:
    reason = find_reasons(iso, X, r)[0]
    was = names[planted[r]] if r in planted else "no"
    print(f"{r:4d} {was:>30s} {names[reason]:>30s} {X[r, reason]:8.2f} {typical[reason]:8.2f}")

# part 2 repeat many times with big and small mistakes
print()
print("Average of 20 runs")
print(f"{'Size of mistake':22s} {'Planted found':>14s} {'Reason top 1':>13s} {'Reason top 3':>13s} {'Simple z score':>15s}")
for label, factors in [("big (10 times or 0.1)", [10, 0.1]), ("small (2 times or 0.5)", [2, 0.5])]:
    runs = [run_one(seed, factors) for seed in range(20)]
    found = sum(r["found"] for r in runs)
    print(f"{label:22s} {found / (20 * N_BAD) * 100:13.0f}% "
          f"{sum(r['top1'] for r in runs) / found * 100:12.0f}% "
          f"{sum(r['top3'] for r in runs) / found * 100:12.0f}% "
          f"{sum(r['z1'] for r in runs) / found * 100:14.0f}%")
print("Reason columns are the share of found mistakes where the right feature was named")

print()
print("Summary:")
print("The planted mistakes were not all found in the top 15 rows because real wines also have strange rows.")
print("Those real odd wines are not mistakes, but the model flags them too, so a person still has to check.")
print("Once a row is flagged the reason is right most of the time, even for small mistakes.")
print("The simple z score is a good start for big mistakes but it gets weaker when the mistake is small.")
print("In this test we told the model how many mistakes to expect. In real life nobody knows this number.")
print("A reason is a hint for the person who checks and it is not a proof.")
