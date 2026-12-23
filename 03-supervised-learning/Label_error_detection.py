# finding wrong labels in a dataset
# real case: a company collects medical images or customer messages and humans label them.
# humans make mistakes, and real datasets often have 3 to 10 percent wrong labels.
# a model trained on wrong labels learns wrong things, but nobody notices because the data looks fine.
# trick (called confident learning):
# 1. for every row, get a prediction from a model that has NOT seen that row (cross validation)
# 2. if the model is quite sure the row belongs to another class than its label, the label is suspicious
# 3. remove the suspicious rows and train again
# to test this, we take the digits dataset, flip some labels ourselves,
# and check how many of the flipped labels the method finds.
# data: digits dataset (1797 images of handwritten digits, 10 classes)

import warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

X, y = load_digits(return_X_y=True)
X = X / 16.0
print("Images:", len(y), " Classes: 10")

def one_run(noise, seed):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    rng = np.random.RandomState(seed)

    # make wrong labels on purpose: change some training labels to a different digit
    # the test labels stay correct, so the test score is honest
    wrong = rng.choice(len(y_train), int(noise * len(y_train)), replace=False)
    y_noisy = y_train.copy()
    for i in wrong:
        y_noisy[i] = rng.choice([c for c in range(10) if c != y_train[i]])
    is_wrong = np.zeros(len(y_train), dtype=bool)
    is_wrong[wrong] = True

    # step 1: probabilities from a model that did not see the row
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(LogisticRegression(max_iter=2000), X_train, y_noisy, cv=cv, method="predict_proba")

    # step 2: each class gets its own limit = average confidence of the rows with that label
    limit = np.array([prob[y_noisy == c, c].mean() for c in range(10)])
    sure = prob >= limit
    best_class = np.where(sure, prob, -1).argmax(axis=1)
    suspicious = sure.any(axis=1) & (best_class != y_noisy)

    found = (suspicious & is_wrong).sum()
    precision = found / max(suspicious.sum(), 1)
    recall = found / is_wrong.sum()

    # step 3: train with and without the suspicious rows, and test on correct labels
    scores = {}
    for name, make in [("KNN", lambda: KNeighborsClassifier(n_neighbors=3)),
                       ("Forest", lambda: RandomForestClassifier(n_estimators=100, random_state=0))]:
        scores[name] = (
            make().fit(X_train, y_noisy).score(X_test, y_test),
            make().fit(X_train[~suspicious], y_noisy[~suspicious]).score(X_test, y_test),
            make().fit(X_train, y_train).score(X_test, y_test),
        )
    return suspicious.sum(), precision, recall, scores, (X_train, y_train, y_noisy, best_class, prob, suspicious, is_wrong)

SEEDS = 5
print()
print(f"{'Wrong labels':>12s} {'Flagged':>8s} {'Found right':>12s} {'Found of all':>13s}   "
      f"{'KNN noisy':>9s} {'KNN cleaned':>12s} {'KNN perfect':>12s}   {'Forest noisy':>12s} {'Forest cleaned':>14s}")
table = {}
for noise in [0.05, 0.10, 0.20, 0.30]:
    runs = [one_run(noise, seed) for seed in range(SEEDS)]
    flagged = np.mean([r[0] for r in runs])
    precision = np.mean([r[1] for r in runs])
    recall = np.mean([r[2] for r in runs])
    knn = np.mean([r[3]["KNN"] for r in runs], axis=0)
    forest = np.mean([r[3]["Forest"] for r in runs], axis=0)
    table[noise] = (precision, recall, knn, forest)
    print(f"{noise * 100:11.0f}% {flagged:8.0f} {precision * 100:11.0f}% {recall * 100:12.0f}%   "
          f"{knn[0]:9.3f} {knn[1]:12.3f} {knn[2]:12.3f}   {forest[0]:12.3f} {forest[1]:14.3f}")

print()
print("Found right = share of the flagged rows that really had a wrong label")
print("Found of all = share of all wrong labels that were flagged")
print("Perfect = the model trained on the original correct labels")

# a few flagged rows from the 10 percent case
_, _, _, _, details = one_run(0.10, 0)
X_train, y_true, y_noisy, best_class, prob, suspicious, is_wrong = details
print()
print("A few flagged rows (10 percent wrong labels)")
print(f"{'Row':>5s} {'Given label':>12s} {'Model thinks':>13s} {'Real label':>11s} {'Confidence in given label':>26s}")
for i in np.where(suspicious)[0][:6]:
    print(f"{i:5d} {y_noisy[i]:12d} {best_class[i]:13d} {y_true[i]:11d} {prob[i, y_noisy[i]]:26.2f}")

precision, recall, knn, forest = table[0.30]
print()
print("Summary:")
print(f"The method found {recall * 100:.0f} percent of the wrong labels at 30 percent noise, and {precision * 100:.0f} percent of its flags were right.")
print(f"KNN is very sensitive to wrong labels: its score fell to {knn[0]:.3f}, and went back to {knn[1]:.3f} after removing the flagged rows.")
print(f"Random Forest barely cared ({forest[0]:.3f} noisy, {forest[1]:.3f} cleaned), so cleaning does not help every model.")
low = table[0.05][3]
if low[1] < low[0]:
    print(f"At 5 percent noise, cleaning even lowered the forest score a little ({low[0]:.3f} to {low[1]:.3f}),")
    print("because some correct rows were removed together with the wrong ones.")
print("The flagged rows are only suspects. In a real project a person should look at them,")
print("because a rare but correct example can also look suspicious.")
print("Used on real data, this is how teams clean image and text datasets before training.")
