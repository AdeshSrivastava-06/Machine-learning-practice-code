# Multiclass strategies: One-vs-Rest, One-vs-One and Output Code.
# Some models, such as LinearSVC, can only separate two classes. To handle more
# classes, a multiclass problem is split into several binary problems:
#   One-vs-Rest (OvR): one model per class, that class against all the others
#   One-vs-One (OvO) : one model per pair of classes
#   Output Code      : every class gets a binary code, and one model is trained
#                      for every bit of the code
# Data: Digits dataset (1797 images, 10 classes).


import time
import warnings
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

X, y = load_digits(return_X_y=True)
X = X / 16.0
n_classes = len(set(y))
print("Dataset:", X.shape[0], "images,", n_classes, "classes")
print()

def base():
    return LinearSVC(max_iter=5000, random_state=0)

models = {
    "OvR + LinearSVC": (OneVsRestClassifier(base()), n_classes),
    "OvO + LinearSVC": (OneVsOneClassifier(base()), n_classes * (n_classes - 1) // 2),
    "OutputCode + LinearSVC": (OutputCodeClassifier(base(), code_size=2, random_state=0), 2 * n_classes),
    "LogisticRegression": (LogisticRegression(max_iter=3000), None),
    "SVC (RBF)": (SVC(), None),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"{'Strategy':26s} {'Binary models':>14s} {'Accuracy':>9s} {'Time (s)':>9s}")
results = {}
for name, (model, n_models) in models.items():
    start = time.time()
    accuracy = cross_val_score(model, X, y, cv=cv).mean()
    elapsed = time.time() - start
    results[name] = (accuracy, elapsed)
    shown = str(n_models) if n_models else "built in"
    print(f"{name:26s} {shown:>14s} {accuracy:9.4f} {elapsed:9.1f}")

# Summary
linear = {k: v for k, v in results.items() if "LinearSVC" in k}
best = max(linear, key=lambda k: linear[k][0])
worst = min(linear, key=lambda k: linear[k][0])
ovr_time, ovo_time = results["OvR + LinearSVC"][1], results["OvO + LinearSVC"][1]
print()
print("Summary:")
print(f"Among the LinearSVC strategies, {best} had the best accuracy ({linear[best][0]:.3f}) "
      f"and {worst} the lowest ({linear[worst][0]:.3f}).")
print(f"OvO trains {n_classes * (n_classes - 1) // 2} models against {n_classes} for OvR, but each one sees only two classes.")
if ovo_time < ovr_time:
    print("In this run OvO was also faster, because each of its models uses less data.")
else:
    print(f"In this run OvO took {ovo_time:.1f} s and OvR {ovr_time:.1f} s, so the larger number of models cost more time.")
    print("OvO becomes useful with models that are slow on large data, such as SVC with a kernel.")
print("OvR is the simplest and the most common default.")
print("Output Code depends on a random code, and it is rarely used in practice.")
print("Models like Logistic Regression and SVC already handle many classes, so a wrapper")
print("is only needed for models that can separate just two classes.")
