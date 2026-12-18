# conformal prediction: giving a prediction range with a promise
# real case: a model predicts how much a patient's diabetes will progress in one year.
# one number like 152 is risky, because the real value can be far away.
# a doctor wants a range like "between 80 and 230" and wants to trust it,
# for example the real value should fall inside the range 90 out of 100 times.
# split conformal prediction does this with any model.
#
# steps:
# 1. train the model on one part of the data
# 2. measure the errors of the model on a second part (calibration part) it never saw
# 3. use the size of those errors as the half width of the range
# data: diabetes dataset (442 patients, 10 features)

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)
ALPHA = 0.10
print("Patients:", len(y), " Target coverage:", int((1 - ALPHA) * 100), "percent")
print()

def make_model():
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.1, random_state=0)

# we repeat the experiment on many random splits, so the result is not just luck
RUNS = 100
cover_conformal, width_conformal = [], []
cover_naive, width_naive = [], []
low_pred_hits, mid_pred_hits, high_pred_hits = [], [], []

for run in range(RUNS):
    # split: 50 percent train, 25 percent calibration, 25 percent test
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.5, random_state=run)
    X_cal, X_test, y_cal, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=run)

    model = make_model().fit(X_train, y_train)
    pred_test = model.predict(X_test)

    # conformal way: errors on the calibration part, which the model never saw
    cal_errors = np.sort(np.abs(y_cal - model.predict(X_cal)))
    n = len(cal_errors)
    # we need the error value that is bigger than about 90 percent of the errors
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    half_width = cal_errors[min(k, n) - 1]
    inside = np.abs(y_test - pred_test) <= half_width
    cover_conformal.append(inside.mean())
    width_conformal.append(2 * half_width)

    # naive way: use the errors on the training data, plus the usual 1.645 standard deviations
    # the model has already seen these rows, so its errors there are too small
    train_std = np.std(y_train - model.predict(X_train))
    naive_half = 1.645 * train_std
    cover_naive.append((np.abs(y_test - pred_test) <= naive_half).mean())
    width_naive.append(2 * naive_half)

    # check coverage for low, middle and high predictions
    order = np.argsort(pred_test)
    third = len(order) // 3
    low_pred_hits.extend(inside[order[:third]])
    mid_pred_hits.extend(inside[order[third:2 * third]])
    high_pred_hits.extend(inside[order[2 * third:]])

print(f"{'Method':34s} {'Real coverage':>14s} {'Range width':>12s}")
print(f"{'Naive (training errors)':34s} {np.mean(cover_naive) * 100:13.1f}% {np.mean(width_naive):12.1f}")
print(f"{'Conformal (calibration errors)':34s} {np.mean(cover_conformal) * 100:13.1f}% {np.mean(width_conformal):12.1f}")

print()
print("Conformal coverage for low, middle and high predictions")
print(f"Low predictions:    {np.mean(low_pred_hits) * 100:.1f}%")
print(f"Middle predictions: {np.mean(mid_pred_hits) * 100:.1f}%")
print(f"High predictions:   {np.mean(high_pred_hits) * 100:.1f}%")

# one example patient, so we can see how a range looks
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.5, random_state=0)
X_cal, X_test, y_cal, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0)
model = make_model().fit(X_train, y_train)
errors = np.sort(np.abs(y_cal - model.predict(X_cal)))
half = errors[min(int(np.ceil((len(errors) + 1) * (1 - ALPHA))), len(errors)) - 1]
guess = model.predict(X_test[:1])[0]
print()
print(f"Example patient: predicted {guess:.0f}, range {guess - half:.0f} to {guess + half:.0f}, real value {y_test[0]:.0f}")

print()
print("Summary:")
print(f"The naive range covered only {np.mean(cover_naive) * 100:.0f} percent of the real values, not the promised 90 percent.")
print("The model fits its own training data too well, so the errors there look small.")
print(f"The conformal range covered {np.mean(cover_conformal) * 100:.0f} percent, close to the promise, because the errors come from unseen rows.")
print("The price is a wider range, which is the honest size of the uncertainty.")
print("The width is the same for every patient. If the error is larger for some patients,")
print("their coverage will be lower, so the coverage for low and high predictions should be checked.")
