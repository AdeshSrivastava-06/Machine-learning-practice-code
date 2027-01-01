# is model b really better than model a or was it just luck
# in every project we train two models and one has a higher score
# but the score changes a little with every split of the data
# so a small gap can easily be luck
# we can run a t test on the fold scores but there is a problem
# the folds share most of their training data so the scores are not independent
# the normal paired t test ignores this and becomes too sure of itself
# the corrected test of nadeau and bengio fixes this by making the variance bigger
# the bigger part depends on test size divided by train size
# to check both tests we compare two models that are really the same
# a good test should say there is a difference only about 5 percent of the time
# data is the breast cancer dataset

import warnings
import numpy as np
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

X, y = load_breast_cancer(return_X_y=True)
FOLDS = 5
REPEATS = 4
# test size divided by train size, for 5 folds it is 1 divided by 4
RATIO = 1 / (FOLDS - 1)

def p_values(scores_a, scores_b):
    # compare two models using the scores of the same folds
    diff = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(diff)
    naive_t = diff.mean() / (diff.std(ddof=1) / np.sqrt(k))
    corrected_t = diff.mean() / np.sqrt((1 / k + RATIO) * diff.var(ddof=1))
    return diff.mean(), 2 * stats.t.sf(abs(naive_t), k - 1), 2 * stats.t.sf(abs(corrected_t), k - 1)

def scaled(model):
    return make_pipeline(StandardScaler(), model)

models = {
    "Logistic Regression": scaled(LogisticRegression(max_iter=2000)),
    "SVC": scaled(SVC()),
    "KNN": scaled(KNeighborsClassifier()),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
}

# step 1 score every model on the same 20 folds made by repeating 5 folds four times
cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=0)
scores = {name: cross_val_score(model, X, y, cv=cv) for name, model in models.items()}
print("Tumours:", len(y), " Scores per model:", FOLDS * REPEATS)
print()
print(f"{'Model':22s} {'Mean accuracy':>14s} {'Std':>7s}")
for name, s in scores.items():
    print(f"{name:22s} {s.mean():14.4f} {s.std():7.4f}")

# step 2 compare some pairs with both tests
pairs = [("Logistic Regression", "Random Forest"),
         ("Logistic Regression", "Gradient Boosting"),
         ("Logistic Regression", "SVC"),
         ("KNN", "SVC"),
         ("Logistic Regression", "Decision Tree")]
print()
print(f"{'Comparison':40s} {'Gap':>7s} {'Normal p':>9s} {'Corrected p':>12s}  Verdict of the corrected test")
for a, b in pairs:
    gap, p_naive, p_corrected = p_values(scores[a], scores[b])
    verdict = "really different" if p_corrected < 0.05 else "not proven"
    print(f"{a + ' vs ' + b:40s} {gap:7.4f} {p_naive:9.4f} {p_corrected:12.4f}  {verdict}")

# step 3 two models that are really the same
# decision trees with a different random seed are the same algorithm with no real difference
# we repeat the comparison many times and count how often each test says there is a difference
EXPERIMENTS = 100
naive_alarms = corrected_alarms = 0
for i in range(EXPERIMENTS):
    cv_i = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=i)
    a = cross_val_score(DecisionTreeClassifier(random_state=i), X, y, cv=cv_i)
    b = cross_val_score(DecisionTreeClassifier(random_state=i + 1000), X, y, cv=cv_i)
    _, p_naive, p_corrected = p_values(a, b)
    naive_alarms += p_naive < 0.05
    corrected_alarms += p_corrected < 0.05

print()
print(f"Step 3 same algorithm twice, {EXPERIMENTS} experiments, no real difference exists")
print(f"Normal paired t test said there is a difference in {naive_alarms / EXPERIMENTS * 100:.0f}% of them")
print(f"Corrected test said there is a difference in {corrected_alarms / EXPERIMENTS * 100:.0f}% of them")
print("A test with a 5 percent level should say this about 5 percent of the time")

gap, p_naive, p_corrected = p_values(scores["Logistic Regression"], scores["Random Forest"])
print()
print("Summary:")
print(f"Logistic Regression beat Random Forest by {gap * 100:.1f} points. The normal test gave p = {p_naive:.4f}, which looks very sure,")
print(f"but the corrected test gave p = {p_corrected:.3f}, so this gap is not proven.")
print(f"When there was no real difference the normal test still said there was one {naive_alarms / EXPERIMENTS * 100:.0f}% of the time.")
print("The corrected test is careful and it can miss small real differences, so not proven does not mean equal.")
print("To prove a small gap you need more data or more repeated runs with different data.")
print("Before saying model b is better ask if the gap is bigger than the normal change between folds.")
