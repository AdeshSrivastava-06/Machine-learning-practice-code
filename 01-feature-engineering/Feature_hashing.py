# Feature hashing (the hashing trick) on the Titanic data.
# Goal: encode categorical columns with many categories into a fixed number of
# columns, without remembering the list of categories.
# Every category is turned into a text such as "Ticket=A/5 21171", a hash
# function converts that text into a number, and the number decides which
# column of a fixed size table the category goes to.
# Advantages: no fitting is needed, unseen categories work automatically, and
# memory use is fixed.
# Disadvantage: two different categories can land in the same column. This is
# called a collision.
# The script shows the effect of the table size on collisions and accuracy, and
# compares it with one-hot encoding.
# Required file: titanic.csv with the standard Kaggle columns.

from collections import Counter
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils import murmurhash3_32

CSV_PATH = "train.csv"
numeric_cols = ["Pclass", "SibSp", "Parch", "Fare"]
cat_cols = ["Sex", "Embarked", "Ticket", "Cabin"]

df = pd.read_csv(CSV_PATH)
needed = numeric_cols + cat_cols + ["Survived"]
missing_cols = [c for c in needed if c not in df.columns]
if missing_cols:
    raise SystemExit(f"Columns not found in {CSV_PATH}: {missing_cols}")

df[cat_cols] = df[cat_cols].fillna("Missing")
X, y = df[numeric_cols + cat_cols], df["Survived"]
tokens = sorted({f"{c}={v}" for c in cat_cols for v in X[c].unique()})
print("Dataset:", len(X), "rows")
print("Unique categories over all categorical columns:", len(tokens))
print()

def to_tokens(frame):
    # Each row becomes a list of texts, one per categorical column
    frame = pd.DataFrame(frame)
    return [[f"{c}={v}" for c, v in zip(frame.columns, row)] for row in frame.to_numpy()]

def hashed_columns(n_features):
    return make_pipeline(
        FunctionTransformer(to_tokens),
        FeatureHasher(n_features=n_features, input_type="string", alternate_sign=False),
    )

def collision_share(n_features):
    # Share of categories that have to share a column with another category.
    # This uses the same hash function family as FeatureHasher, so it is a close estimate.
    columns = Counter(murmurhash3_32(t, positive=True) % n_features for t in tokens)
    shared = sum(count for count in columns.values() if count > 1)
    return len(columns), shared / len(tokens)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def accuracy(cat_transformer):
    pipe = make_pipeline(
        ColumnTransformer([("num", StandardScaler(), numeric_cols),
                           ("cat", cat_transformer, cat_cols)]),
        LogisticRegression(max_iter=3000))
    return cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean()

print(f"{'Setup':22s} {'Columns used':>13s} {'Categories sharing':>19s} {'Accuracy':>9s}")
results = {}
for n in [8, 32, 128, 512, 2048]:
    used, shared = collision_share(n)
    results[n] = accuracy(hashed_columns(n))
    print(f"{f'Hashing, {n} columns':22s} {used:13d} {shared * 100:18.1f}% {results[n]:9.4f}")

onehot = accuracy(OneHotEncoder(handle_unknown="ignore"))
print(f"{'One-hot encoding':22s} {len(tokens):13d} {'0.0':>18s}% {onehot:9.4f}")

# Summary
best_n = max(results, key=results.get)
_, shared_small = collision_share(8)
_, shared_large = collision_share(2048)
print()
print("Summary:")
print(f"With 8 columns {shared_small * 100:.0f} percent of categories share a column with another one, "
      f"and accuracy is {results[8]:.3f}.")
print(f"With 2048 columns this falls to {shared_large * 100:.0f} percent, and accuracy is {results[2048]:.3f}.")
print(f"The best hashing size here was {best_n} columns ({results[best_n]:.3f}), "
      f"and one-hot encoding gave {onehot:.3f}.")
print("Accuracy changes by only a few points between sizes, so the differences between")
print("the larger sizes may be just noise from this small dataset.")
print("Hashing is useful when the number of categories is huge or keeps growing,")
print("for example words in text or user ids, because the table size stays fixed.")
print("The hashed columns cannot be traced back to a category, so the model is hard to explain.")
