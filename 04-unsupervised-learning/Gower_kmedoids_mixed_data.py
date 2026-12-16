# Clustering mixed data (numbers and categories) with Gower distance and K-Medoids.
# Problem: KMeans needs numbers and uses the average of the points as a centre.
# For categories such as Sex or Embarked, one-hot encoding and averaging is a
# poor fit, because the average of "male" and "female" has no meaning.
# Gower distance handles both kinds of columns:
#   numeric column     : absolute difference divided by the range of the column (0 to 1)
#   categorical column : 0 if the categories are equal, 1 if they differ
#   Gower distance     : the average of these values over all columns
# K-Medoids then clusters using any distance matrix. Its centre (the medoid)
# is a real passenger from the data, so every cluster has a typical example.
# Part 1 builds Gower distances and chooses k with the silhouette score.
# Part 2 compares K-Medoids, hierarchical clustering and KMeans with one-hot encoding.
# Part 3 describes the clusters. Survival is not used for clustering, only to check.
# Required file: titanic.csv with the standard Kaggle columns.

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_PATH = "titanic.csv"
numeric_cols = ["Age", "LogFare", "SibSp", "Parch"]
cat_cols = ["Sex", "Pclass", "Embarked"]

df = pd.read_csv(CSV_PATH)
needed = ["Age", "Fare", "SibSp", "Parch", "Sex", "Pclass", "Embarked", "Survived"]
missing_cols = [c for c in needed if c not in df.columns]
if missing_cols:
    raise SystemExit(f"Columns not found in {CSV_PATH}: {missing_cols}")

# Rows with a missing age or port are dropped to keep the example simple
df = df.dropna(subset=["Age", "Embarked"]).reset_index(drop=True)
df["Pclass"] = df["Pclass"].astype(str)
# Fare is very skewed. The log keeps a few huge fares from squeezing all other differences.
df["LogFare"] = np.log1p(df["Fare"])
n = len(df)
print("Passengers used:", n)
print("Numeric columns:", numeric_cols)
print("Categorical columns:", cat_cols)
print()

# ---------- Gower distance matrix ----------
def gower_distance(frame):
    parts = []
    for col in numeric_cols:
        values = frame[col].to_numpy(dtype=float)
        parts.append(np.abs(values[:, None] - values[None, :]) / (values.max() - values.min()))
    for col in cat_cols:
        values = frame[col].to_numpy()
        parts.append((values[:, None] != values[None, :]).astype(float))
    return np.mean(parts, axis=0)

D = gower_distance(df)
print("Gower distance between passenger 0 and passenger 1:", round(D[0, 1], 3))
print("Average distance between two passengers:", round(D.mean(), 3))
print()

# ---------- K-Medoids from scratch ----------
def k_medoids(distances, k, restarts=10, seed=0):
    rng = np.random.RandomState(seed)
    best_cost, best_medoids, best_labels = np.inf, None, None
    for _ in range(restarts):
        medoids = rng.choice(len(distances), k, replace=False)
        for _ in range(100):
            labels = distances[:, medoids].argmin(axis=1)
            updated = medoids.copy()
            for c in range(k):
                members = np.where(labels == c)[0]
                if len(members) == 0:
                    continue
                # The new medoid is the member with the smallest total distance to the others
                updated[c] = members[distances[np.ix_(members, members)].sum(axis=1).argmin()]
            if np.array_equal(updated, medoids):
                break
            medoids = updated
        labels = distances[:, medoids].argmin(axis=1)
        cost = distances[np.arange(len(distances)), medoids[labels]].sum()
        if cost < best_cost:
            best_cost, best_medoids, best_labels = cost, medoids, labels
    return best_medoids, best_labels

# ---------- Part 1: choose k ----------
print("Part 1: K-Medoids with Gower distance")
print(f"{'k':>2s} {'Silhouette':>11s}")
scores = {}
for k in range(2, 7):
    _, labels = k_medoids(D, k)
    scores[k] = silhouette_score(D, labels, metric="precomputed")
    print(f"{k:2d} {scores[k]:11.4f}")
best_k = max(scores, key=scores.get)
print("Best k by silhouette:", best_k)

# ---------- Part 2: compare methods at the chosen k ----------
medoids, labels_medoids = k_medoids(D, best_k)

try:
    hierarchical = AgglomerativeClustering(n_clusters=best_k, metric="precomputed", linkage="average")
except TypeError:
    # Older scikit-learn versions call this argument affinity
    hierarchical = AgglomerativeClustering(n_clusters=best_k, affinity="precomputed", linkage="average")
labels_hier = hierarchical.fit_predict(D)

# KMeans needs numbers only: scale the numeric columns and one-hot encode the rest
features = np.hstack([
    StandardScaler().fit_transform(df[numeric_cols]),
    OneHotEncoder().fit_transform(df[cat_cols]).toarray(),
])
labels_kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit_predict(features)

print()
print(f"Part 2: methods compared with k = {best_k}")
print("All methods are scored with the Gower silhouette, so they are judged on the same ruler.")
print(f"{'Method':32s} {'Silhouette':>11s} {'Cluster sizes'}")
results = {}
smallest = {}
for name, labels in [("K-Medoids (Gower)", labels_medoids),
                     ("Hierarchical average (Gower)", labels_hier),
                     ("KMeans (one-hot encoded)", labels_kmeans)]:
    results[name] = silhouette_score(D, labels, metric="precomputed")
    sizes = sorted((int(c) for c in np.bincount(labels)), reverse=True)
    smallest[name] = sizes[-1]
    print(f"{name:32s} {results[name]:11.4f} {sizes}")

# ---------- Part 3: describe the K-Medoids clusters ----------
df["Cluster"] = labels_medoids
profile = df.groupby("Cluster").agg(
    Passengers=("Age", "size"),
    MeanAge=("Age", "mean"),
    MedianFare=("Fare", "median"),
    Female=("Sex", lambda s: (s == "female").mean()),
    ThirdClass=("Pclass", lambda s: (s == "3").mean()),
    Survived=("Survived", "mean"),
).round(2)

print()
print("Part 3: cluster profiles (Female, ThirdClass and Survived are shares)")
print(profile.to_string())
print()
print("Medoid of each cluster (a real passenger who is typical for the cluster)")
print(df.loc[medoids, ["Cluster", "Sex", "Age", "Pclass", "Fare", "Embarked", "SibSp", "Parch"]]
      .sort_values("Cluster").to_string(index=False))

# Summary
best_method = max(results, key=results.get)
print()
print("Summary:")
print(f"Silhouette scores for k = 2 to 6 are listed above, and k = {best_k} was chosen.")
print(f"On the Gower silhouette, {best_method} scored highest ({results[best_method]:.3f}).")
if smallest[best_method] < 0.02 * n:
    print(f"However, its smallest cluster has only {smallest[best_method]} passengers, so a high score here")
    print("does not mean the clusters are useful. A tiny cluster of outliers can raise the silhouette.")
    print(f"K-Medoids gave a score of {results['K-Medoids (Gower)']:.3f} with a smallest cluster of "
          f"{smallest['K-Medoids (Gower)']} passengers.")
print("The comparison favours methods that use Gower distance, because the ruler is Gower,")
print("so it shows how well each method fits mixed data and not which one is better in general.")
spread = profile["Survived"].max() - profile["Survived"].min()
print(f"Survival was never used for clustering, yet the survival rate differs by {spread:.2f} between clusters,")
print("so the clusters separate groups of passengers with very different outcomes.")
print("Gower distance gives every column the same weight. Columns can be given different")
print("weights if some matter more. It needs an n by n matrix, so it is slow for very large data.")
